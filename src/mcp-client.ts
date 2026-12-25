/**
 * mcp-client.ts — MCP client (stdio by default) with secret stripping, Gemini schema normalization,
 * batched+bisected countTokens declaration validation, and bounded timeouts/cancellation.
 */

import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js';
import type { Transport } from '@modelcontextprotocol/sdk/shared/transport.js';
import { ErrorCode, McpError } from '@modelcontextprotocol/sdk/types.js';
import { resolveToolTimeoutMs } from './config.js';
import { PACKAGE_VERSION } from './package-info.js';
import type { CountTokensResult, GeminiFunctionDeclaration } from './types.js';

export interface McpToolResult {
  text: string;
  isError: boolean;
  json?: unknown;
}

export interface McpToolInput {
  name: string;
  description?: string;
  inputSchema?: unknown;
}

export interface ValidateDeclarationsResult {
  kept: GeminiFunctionDeclaration[];
  dropped: Array<{ name: string; message: string }>;
  authError?: string;
  transientError?: string;
}

/** The tools one turn can use: what the turn loop needs from MCP. */
export interface McpTools {
  /** Number of tool declarations dropped by schema validation on the current tools/list snapshot. */
  readonly droppedCount: number;
  getDeclarations(signal?: AbortSignal): Promise<GeminiFunctionDeclaration[]>;
  callTool(name: string, args?: Record<string, unknown>, signal?: AbortSignal): Promise<McpToolResult>;
}

export type CheckDeclarationsFn = (batch: readonly GeminiFunctionDeclaration[]) => Promise<CountTokensResult>;

export interface McpClientOptions {
  /** Maximum duration for one tool invocation in milliseconds. */
  toolTimeoutMs?: number;
  /** Optional batch declaration validator (wired to Gemini countTokens in the binary). */
  checkDeclarations?: CheckDeclarationsFn;
  /** Optional hook notified once per dropped declaration from the latest tools/list answer. */
  onDropped?: (name: string, message: string) => void;
}

const PRESERVED_MCP_ENV = new Set([
  'BUZZ_PRIVATE_KEY',
  'BUZZ_AUTH_TAG',
  'GITLAB_TOKEN',
  'USER_TOKEN',
  'AUTH_TAG',
  'CLIENT_AUTH_KEY'
]);

const REQUEST_TIMEOUT_CODE: number = ErrorCode.RequestTimeout;

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    return false;
  }
  const proto = Object.getPrototypeOf(value) as unknown;
  return proto === Object.prototype || proto === null;
}

function cloneUnknown(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(cloneUnknown);
  }
  if (isPlainObject(value)) {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) {
      out[k] = cloneUnknown(v);
    }
    return out;
  }
  return value;
}

const SCHEMA_MAP_KEYS = new Set(['properties', 'patternProperties', '$defs', 'definitions']);
const SINGLE_SUBSCHEMA_KEYS = new Set([
  'additionalProperties',
  'items',
  'contains',
  'not',
  'if',
  'then',
  'else',
  'propertyNames',
  'unevaluatedProperties',
  'unevaluatedItems'
]);
const SUBSCHEMA_ARRAY_KEYS = new Set(['anyOf', 'oneOf', 'allOf', 'prefixItems']);

function normalizeSchemaNode(node: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};

  for (const [key, value] of Object.entries(node)) {
    if (SCHEMA_MAP_KEYS.has(key) && isPlainObject(value)) {
      const mapped: Record<string, unknown> = {};
      for (const [propName, propSchema] of Object.entries(value)) {
        mapped[propName] = isPlainObject(propSchema) ? normalizeSchemaNode(propSchema) : cloneUnknown(propSchema);
      }
      out[key] = mapped;
    } else if (key === 'items' && Array.isArray(value)) {
      out[key] = value.map((entry) => (isPlainObject(entry) ? normalizeSchemaNode(entry) : cloneUnknown(entry)));
    } else if (SINGLE_SUBSCHEMA_KEYS.has(key) && isPlainObject(value)) {
      out[key] = normalizeSchemaNode(value);
    } else if (SUBSCHEMA_ARRAY_KEYS.has(key) && Array.isArray(value)) {
      out[key] = value.map((entry) => (isPlainObject(entry) ? normalizeSchemaNode(entry) : cloneUnknown(entry)));
    } else {
      out[key] = cloneUnknown(value);
    }
  }

  // Gemini parametersJsonSchema rejects Draft-04 boolean exclusiveMinimum/exclusiveMaximum.
  if (typeof out.exclusiveMinimum === 'boolean') {
    const isExclusive = out.exclusiveMinimum;
    delete out.exclusiveMinimum;
    if (isExclusive && typeof out.minimum === 'number') {
      out.exclusiveMinimum = out.minimum;
      delete out.minimum;
    }
  }
  if (typeof out.exclusiveMaximum === 'boolean') {
    const isExclusive = out.exclusiveMaximum;
    delete out.exclusiveMaximum;
    if (isExclusive && typeof out.maximum === 'number') {
      out.exclusiveMaximum = out.maximum;
      delete out.maximum;
    }
  }

  // Gemini rejects `required` names absent from `properties`.
  if (Array.isArray(out.required)) {
    const props = isPlainObject(out.properties) ? out.properties : undefined;
    if (props !== undefined) {
      const filtered = out.required.filter(
        (name): name is string => typeof name === 'string' && Object.hasOwn(props, name)
      );
      if (filtered.length > 0 || out.required.length === 0) {
        out.required = filtered;
      } else {
        delete out.required;
      }
    } else if (
      out.required.length > 0 &&
      out.allOf === undefined &&
      out.anyOf === undefined &&
      out.oneOf === undefined &&
      out.$ref === undefined
    ) {
      delete out.required;
    }
  }

  return out;
}

/**
 * Strips model API keys and administrative credentials from MCP child process env while keeping
 * Nostr and GitLab credentials needed by Buzz/agent tool subprocesses.
 */
export function sanitizeSubprocessEnv(sourceEnv: NodeJS.ProcessEnv = process.env): Record<string, string> {
  const cleanEnv: Record<string, string> = {};
  for (const [key, value] of Object.entries(sourceEnv)) {
    if (value === undefined) {
      continue;
    }
    const upper = key.toUpperCase();

    if (PRESERVED_MCP_ENV.has(upper)) {
      cleanEnv[key] = value;
      continue;
    }

    if (
      upper.startsWith('DEEPSEEK_') ||
      upper.startsWith('OPENAI_') ||
      upper.startsWith('ANTHROPIC_') ||
      upper.startsWith('GEMINI_') ||
      upper.startsWith('GOOGLE_') ||
      upper.includes('ADMIN') ||
      upper.includes('NSEC') ||
      upper.startsWith('IDENTITY__') ||
      upper.endsWith('_SECRET')
    ) {
      continue;
    }

    cleanEnv[key] = value;
  }
  return cleanEnv;
}

/** Normalizes a JSON Schema recursively for Gemini `parametersJsonSchema`. */
export function normalizeJsonSchemaForGemini(schema: unknown): Record<string, unknown> {
  if (!isPlainObject(schema)) {
    return { type: 'object', properties: {} };
  }
  return normalizeSchemaNode(schema);
}

/** Converts an MCP tool definition to a normalized Gemini function declaration. */
export function mcpToolToGeminiDeclaration(tool: McpToolInput): GeminiFunctionDeclaration {
  return {
    name: tool.name,
    description: tool.description ?? '',
    parametersJsonSchema: normalizeJsonSchemaForGemini(tool.inputSchema)
  };
}

/**
 * Validates normalized declarations in one batch call and bisects only on `invalid_schema`.
 * Transient failures keep all declarations (fail-open); auth errors abort cleanly without dropping tools.
 */
export async function validateDeclarations(
  decls: readonly GeminiFunctionDeclaration[],
  checkBatch: CheckDeclarationsFn
): Promise<ValidateDeclarationsResult> {
  if (decls.length === 0) {
    return { kept: [], dropped: [] };
  }

  const whole = await checkBatch(decls);
  if (whole.ok) {
    return { kept: [...decls], dropped: [] };
  }
  if (whole.kind === 'auth') {
    return { kept: [...decls], dropped: [], authError: whole.message };
  }
  if (whole.kind === 'transient') {
    return { kept: [...decls], dropped: [], transientError: whole.message };
  }

  const bisect = async (
    slice: readonly GeminiFunctionDeclaration[],
    knownInvalidMessage?: string
  ): Promise<ValidateDeclarationsResult> => {
    if (slice.length === 0) {
      return { kept: [], dropped: [] };
    }
    if (slice.length === 1) {
      const only = slice[0];
      if (!only) {
        return { kept: [], dropped: [] };
      }
      if (knownInvalidMessage !== undefined) {
        return { kept: [], dropped: [{ name: only.name, message: knownInvalidMessage }] };
      }
      const single = await checkBatch(slice);
      if (single.ok) {
        return { kept: [only], dropped: [] };
      }
      if (single.kind === 'transient') {
        return { kept: [only], dropped: [], transientError: single.message };
      }
      if (single.kind === 'auth') {
        return { kept: [...decls], dropped: [], authError: single.message };
      }
      return { kept: [], dropped: [{ name: only.name, message: single.message }] };
    }

    const mid = Math.floor(slice.length / 2);
    const left = slice.slice(0, mid);
    const right = slice.slice(mid);

    const evaluateHalf = async (
      half: readonly GeminiFunctionDeclaration[]
    ): Promise<ValidateDeclarationsResult> => {
      if (half.length === 0) {
        return { kept: [], dropped: [] };
      }
      const res = await checkBatch(half);
      if (res.ok) {
        return { kept: [...half], dropped: [] };
      }
      if (res.kind === 'transient') {
        return { kept: [...half], dropped: [], transientError: res.message };
      }
      if (res.kind === 'auth') {
        return { kept: [...decls], dropped: [], authError: res.message };
      }
      return bisect(half, res.message);
    };

    const leftRes = await evaluateHalf(left);
    if (leftRes.authError !== undefined) {
      return leftRes;
    }
    const rightRes = await evaluateHalf(right);
    if (rightRes.authError !== undefined) {
      return rightRes;
    }
    const transientError = leftRes.transientError ?? rightRes.transientError;
    return {
      kept: [...leftRes.kept, ...rightRes.kept],
      dropped: [...leftRes.dropped, ...rightRes.dropped],
      ...(transientError !== undefined ? { transientError } : {})
    };
  };

  return bisect(decls, whole.message);
}

/** Per-request child controller so the MCP SDK never accumulates listeners on the shared turn signal. */
function requestController(signal?: AbortSignal): { signal: AbortSignal; release: () => void } {
  const controller = new AbortController();
  const forward = (): void => {
    controller.abort(signal?.reason);
  };
  if (signal?.aborted) {
    controller.abort(signal.reason);
  } else {
    signal?.addEventListener('abort', forward, { once: true });
  }
  return {
    signal: controller.signal,
    release: () => {
      signal?.removeEventListener('abort', forward);
    }
  };
}

async function abortedFirst(work: Promise<unknown>, signal?: AbortSignal): Promise<boolean> {
  if (!signal) {
    await work;
    return false;
  }
  if (signal.aborted) {
    void work.catch(() => undefined);
    return true;
  }
  let onAbort: (() => void) | undefined;
  const aborted = new Promise<boolean>((resolve) => {
    onAbort = () => resolve(true);
    signal.addEventListener('abort', onAbort, { once: true });
  });
  try {
    return await Promise.race([work.then(() => false), aborted]);
  } finally {
    if (onAbort) {
      signal.removeEventListener('abort', onAbort);
    }
  }
}

function isRequestTimeout(err: unknown): boolean {
  return (
    err instanceof McpError &&
    err.code === REQUEST_TIMEOUT_CODE &&
    typeof (err.data as { timeout?: unknown } | undefined)?.timeout === 'number'
  );
}

function tryParseJson(text: string): unknown {
  if (text.trim() === '') {
    return undefined;
  }
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return undefined;
  }
}

interface RawMcpContentItem {
  type?: string;
  text?: string;
}

interface RawMcpCallResponse {
  isError?: boolean;
  content?: RawMcpContentItem[];
  structuredContent?: unknown;
}

/**
 * One MCP server connection: timeouts, abort propagation, and declaration caching. It runs a stdio
 * child process; a subclass overrides the protected methods to connect another way.
 */
export class McpClient implements McpTools {
  public readonly mcpCommand: string;
  public readonly args: string[];
  public readonly toolTimeoutMs: number;
  public client: Client | null = null;
  public transport: Transport | null = null;
  public cachedTools: GeminiFunctionDeclaration[] = [];
  public isConnected = false;
  /** Why the latest connection or tools/list failed; null once one succeeds. */
  public lastError: string | null = null;

  private readonly checkDeclarations?: CheckDeclarationsFn;
  private readonly onDropped?: (name: string, message: string) => void;
  private initPromise: Promise<void> | null = null;
  private lastValidatedKey: string | null = null;
  private validatedDeclarations: GeminiFunctionDeclaration[] | null = null;
  private lastDroppedCount = 0;

  /** Number of tool declarations dropped by schema validation on the current tools/list snapshot. */
  get droppedCount(): number {
    return this.lastDroppedCount;
  }

  constructor(
    mcpCommand: string = process.env.ACP_MCP_COMMAND ?? process.env.BUZZ_ACP_MCP_COMMAND ?? 'buzz-dev-mcp',
    args: string[] = [],
    opts: McpClientOptions = {}
  ) {
    this.mcpCommand = mcpCommand;
    this.args = args;
    this.toolTimeoutMs = opts.toolTimeoutMs ?? resolveToolTimeoutMs(process.env).timeoutMs;
    this.checkDeclarations = opts.checkDeclarations;
    this.onDropped = opts.onDropped;
  }

  /** How log lines name this server. */
  protected get label(): string {
    return this.mcpCommand;
  }

  /** Builds the transport of one new connection. */
  protected createTransport(): Transport {
    const transport = new StdioClientTransport({
      command: this.mcpCommand,
      args: this.args,
      env: sanitizeSubprocessEnv(process.env),
      stderr: 'pipe'
    });
    transport.stderr?.on('data', (chunk: Buffer | string) => {
      process.stderr.write(chunk);
    });
    return transport;
  }

  protected async connectClient(client: Client, transport: Transport): Promise<void> {
    await client.connect(transport);
  }

  protected async listTools(client: Client, signal: AbortSignal): Promise<McpToolInput[]> {
    const response = await client.listTools(undefined, { signal });
    return response.tools ?? [];
  }

  /** A failure as it may appear in a log line or an answer to the model. */
  protected describeError(err: unknown): string {
    return err instanceof Error ? err.message : String(err);
  }

  /** Lets a subclass react to a failed request on a connected client. */
  protected onRequestError(_err: unknown): void {}

  /** Connects the MCP server once; concurrent callers await the same handshake. */
  async init(): Promise<void> {
    if (this.isConnected && this.client) {
      return;
    }
    if (this.initPromise) {
      return this.initPromise;
    }

    this.initPromise = (async () => {
      const transport = this.createTransport();
      const client = new Client(
        {
          name: 'gemini-agent-acp-mcp',
          version: PACKAGE_VERSION
        },
        {
          capabilities: {}
        }
      );

      // Guard against an old transport's delayed onclose firing after close() or reconnect().
      transport.onclose = () => {
        if (this.transport === transport) {
          this.isConnected = false;
          this.client = null;
          this.transport = null;
        }
      };

      this.transport = transport;
      this.client = client;

      try {
        await this.connectClient(client, transport);
        if (this.transport === transport) {
          this.isConnected = true;
          this.lastError = null;
          process.stderr.write(`[gemini-acp:INFO] MCP client connected to ${this.label}\n`);
        }
      } catch (err: unknown) {
        const msg = this.describeError(err);
        this.lastError = msg;
        process.stderr.write(`[gemini-acp:WARN] MCP client connection to ${this.label} failed: ${msg}\n`);
        if (this.transport === transport) {
          this.isConnected = false;
          this.client = null;
          this.transport = null;
        }
        try {
          await transport.close();
        } catch {
          // Ignored during cleanup
        }
      } finally {
        this.initPromise = null;
      }
    })();

    return this.initPromise;
  }

  /** Lists MCP tools, normalizes schemas, and runs one batched+bisected check per distinct tools/list answer. */
  async getDeclarations(signal?: AbortSignal): Promise<GeminiFunctionDeclaration[]> {
    if (!this.isConnected || !this.client) {
      if (await abortedFirst(this.init(), signal)) {
        return this.cachedTools;
      }
    }

    if (!this.isConnected || !this.client || signal?.aborted) {
      return this.cachedTools;
    }

    const request = requestController(signal);
    try {
      const tools = await this.listTools(this.client, request.signal);
      this.lastError = null;
      const normalized = tools.map((t) => mcpToolToGeminiDeclaration(t));
      const toolsKey = JSON.stringify(normalized);

      if (toolsKey === this.lastValidatedKey && this.validatedDeclarations !== null) {
        this.cachedTools = this.validatedDeclarations;
        return this.cachedTools;
      }

      if (this.checkDeclarations && normalized.length > 0) {
        const result = await validateDeclarations(normalized, this.checkDeclarations);
        if (result.authError !== undefined) {
          process.stderr.write(`[gemini-acp:WARN] Tool schema check returned auth error: ${result.authError}\n`);
          this.cachedTools = result.kept;
          return this.cachedTools;
        }
        if (result.transientError !== undefined) {
          process.stderr.write(
            `[gemini-acp:WARN] Tool schema check encountered transient error (${result.transientError}); will retry validation next call.\n`
          );
        }
        for (const item of result.dropped) {
          process.stderr.write(`[gemini-acp:WARN] Dropping invalid MCP tool schema "${item.name}": ${item.message}\n`);
          this.onDropped?.(item.name, item.message);
        }
        this.cachedTools = result.kept;
        this.lastDroppedCount = result.dropped.length;
        if (result.transientError === undefined) {
          this.validatedDeclarations = result.kept;
          this.lastValidatedKey = toolsKey;
        }
        return this.cachedTools;
      }

      this.cachedTools = normalized;
      this.validatedDeclarations = normalized;
      this.lastValidatedKey = toolsKey;
      this.lastDroppedCount = 0;
      return this.cachedTools;
    } catch (err: unknown) {
      if (request.signal.aborted) {
        return this.cachedTools;
      }
      const msg = this.describeError(err);
      this.lastError = msg;
      this.onRequestError(err);
      process.stderr.write(`[gemini-acp:ERROR] Failed to list MCP tools from ${this.label}: ${msg}\n`);
      return this.cachedTools;
    } finally {
      request.release();
    }
  }

  /** Executes a tool, returning `{ text, isError, json? }` without throwing. */
  async callTool(name: string, args: Record<string, unknown> = {}, signal?: AbortSignal): Promise<McpToolResult> {
    if (signal?.aborted) {
      return { text: `Tool execution cancelled: ${name} was not run.`, isError: true };
    }
    if (!this.isConnected || !this.client) {
      if (await abortedFirst(this.init(), signal)) {
        return { text: `Tool execution cancelled: ${name} was not run.`, isError: true };
      }
    }

    if (!this.isConnected || !this.client) {
      return { text: `MCP tool ${name} unavailable: MCP client is not connected.`, isError: true };
    }
    if (signal?.aborted) {
      return { text: `Tool execution cancelled: ${name} was not run.`, isError: true };
    }

    const request = requestController(signal);
    try {
      const response = (await this.client.callTool(
        { name, arguments: args },
        undefined,
        { signal: request.signal, timeout: this.toolTimeoutMs }
      )) as RawMcpCallResponse;

      if (response.isError === true) {
        const errText = response.content?.map((c) => c.text ?? '').join('\n') || 'Unknown tool error';
        return { text: errText, isError: true };
      }

      let text: string;
      if (Array.isArray(response.content)) {
        text = response.content.map((c) => (c.text !== undefined ? c.text : JSON.stringify(c))).join('\n');
      } else if (response.structuredContent !== undefined) {
        text = JSON.stringify(response.structuredContent);
      } else {
        text = JSON.stringify(response);
      }

      const parsed = tryParseJson(text);
      if (parsed !== undefined) {
        return { text, isError: false, json: parsed };
      }
      if (response.structuredContent !== undefined) {
        return { text, isError: false, json: response.structuredContent };
      }
      return { text, isError: false };
    } catch (err: unknown) {
      if (request.signal.aborted) {
        return { text: `Tool execution cancelled: ${name} was stopped with its turn.`, isError: true };
      }
      const timeout = this.toolTimeoutMs.toString();
      if (isRequestTimeout(err)) {
        process.stderr.write(
          `[gemini-acp:WARN] MCP tool ${name} timed out after ${timeout}ms (MCP_TOOL_TIMEOUT_MS); ` +
            'the server was told to stop it.\n'
        );
        return { text: `Tool execution timed out after ${timeout}ms`, isError: true };
      }
      const msg = this.describeError(err);
      this.onRequestError(err);
      process.stderr.write(`[gemini-acp:ERROR] MCP tool ${name} call failed: ${msg}\n`);
      return { text: `Tool execution error: ${msg}`, isError: true };
    } finally {
      request.release();
    }
  }

  /** Disconnects the current transport if one is active. */
  async close(): Promise<void> {
    const transport = this.transport;
    this.isConnected = false;
    this.client = null;
    this.transport = null;
    if (transport) {
      try {
        await transport.close();
      } catch {
        // Ignored
      }
    }
  }
}
