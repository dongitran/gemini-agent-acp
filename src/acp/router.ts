/**
 * router.ts — ACP JSON-RPC 2.0 request/notification router, protocol v1/v2 negotiation,
 * system prompt resolution, session config options, and steering/cancel coordination.
 */

import crypto from 'node:crypto';
import { parseMcpServers, type McpServersRequest } from '../mcp-servers.js';
import { parseNostrContext } from '../nostr.js';
import type { SessionMcp } from '../session-mcp.js';
import type { ErrorClass, ThinkingLevel } from '../types.js';
import { SessionState } from './session.js';
import type { AcpUsageSummary } from './usage.js';

export type AcpStopReason = 'end_turn' | 'max_turn_requests' | 'max_tokens' | 'refusal' | 'cancelled';

/** How a turn ends: with a stop reason, or failed with the class of its error. */
export type TurnResult =
  | { stopReason: AcpStopReason; usage: AcpUsageSummary }
  | { error: string; errorClass: ErrorClass };

/** ACP reads -32000 as "sign in first": Buzz 1.x tells its owner to and restarts the adapter. Only for the API key. */
const AUTH_REQUIRED = -32000;
const INVALID_REQUEST = -32600;
const INTERNAL_ERROR = -32603;

export interface SessionConfigOptionChoice {
  value: string;
  name: string;
}

export interface SessionConfigOption {
  id: 'model' | 'thinking_level';
  name: string;
  category: 'model' | 'thought_level';
  type: 'select';
  currentValue: string;
  options: SessionConfigOptionChoice[];
}

export interface AcpDeps {
  send(frame: object): void;
  runTurn(session: SessionState, id: string | number, promptText: string): Promise<TurnResult>;
  readSystemPromptFile(): string | null;
  /** Opens the HTTP MCP servers a session asked for, without waiting for them to connect. */
  openMcp(request: McpServersRequest): SessionMcp;
  availableModels: string[];
  defaultModel: string;
  defaultThinkingLevel?: ThinkingLevel;
  version: string;
}

const VALID_THINKING_VALUES = new Set<ThinkingLevel>(['MINIMAL', 'LOW', 'MEDIUM', 'HIGH', 'XHIGH']);
const STEER_HEADER = '[New message — arrived while you were working]';

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    return false;
  }
  const proto = Object.getPrototypeOf(value) as unknown;
  return proto === Object.prototype || proto === null;
}

function extractTextContentBlocks(content: unknown): { ok: true; text: string } | { ok: false; error: string } {
  if (typeof content === 'string') {
    return { ok: true, text: content };
  }
  if (!Array.isArray(content)) {
    return { ok: false, error: 'systemPrompt.content must be an array of text blocks' };
  }
  const parts: string[] = [];
  for (const item of content) {
    if (!isPlainObject(item) || item.type !== 'text' || typeof item.text !== 'string') {
      return { ok: false, error: 'systemPrompt.content blocks must have { type: "text", text: string }' };
    }
    parts.push(item.text);
  }
  return { ok: true, text: parts.join('\n') };
}

function appendTexts(base: string | null, extra: string): string | null {
  if (base && extra) {
    return `${base}\n\n${extra}`;
  }
  if (extra) {
    return extra;
  }
  return base;
}

function needsSystemPromptFile(params: Record<string, unknown>): boolean {
  if (params.systemPrompt !== undefined && params.systemPrompt !== null) {
    if (typeof params.systemPrompt === 'string') {
      return false;
    }
    if (isPlainObject(params.systemPrompt)) {
      return params.systemPrompt.mode === 'append';
    }
    return false;
  }
  return true;
}

/** Resolves session `systemInstruction` from ACP `session/new` params without duplicating base persona. */
export function resolveSessionSystemPrompt(
  params: Record<string, unknown>,
  fileText: string | null
): { text: string | null } | { error: string } {
  if (params.systemPrompt !== undefined && params.systemPrompt !== null) {
    if (typeof params.systemPrompt === 'string') {
      return { text: params.systemPrompt };
    }
    if (!isPlainObject(params.systemPrompt)) {
      return { error: 'systemPrompt must be a string or { mode: "override" | "append", content }' };
    }
    const mode = params.systemPrompt.mode;
    if (mode !== 'override' && mode !== 'append') {
      return { error: `Unsupported systemPrompt.mode: ${String(mode)}` };
    }
    const extracted = extractTextContentBlocks(params.systemPrompt.content);
    if (!extracted.ok) {
      return { error: extracted.error };
    }
    if (mode === 'override') {
      return { text: extracted.text };
    }
    return { text: appendTexts(fileText, extracted.text) };
  }

  if (isPlainObject(params._meta) && params._meta.systemPrompt !== undefined) {
    const metaPrompt = params._meta.systemPrompt;
    if (!isPlainObject(metaPrompt) || typeof metaPrompt.append !== 'string') {
      return { error: '_meta.systemPrompt must be { append: string }' };
    }
    return { text: appendTexts(fileText, metaPrompt.append) };
  }

  return { text: fileText };
}

/** Builds ACP `configOptions` for model selection and thinking level override. */
export function buildConfigOptions(
  models: string[],
  current: string,
  level: ThinkingLevel | undefined
): SessionConfigOption[] {
  const uniqueModels = [...new Set(models.includes(current) ? models : [current, ...models])];
  return [
    {
      id: 'model',
      name: 'Model',
      category: 'model',
      type: 'select',
      currentValue: current,
      options: uniqueModels.map((m) => ({ value: m, name: m }))
    },
    {
      id: 'thinking_level',
      name: 'Thinking level',
      category: 'thought_level',
      type: 'select',
      currentValue: level ?? 'default',
      options: [
        { value: 'default', name: 'Model default' },
        { value: 'MINIMAL', name: 'MINIMAL' },
        { value: 'LOW', name: 'LOW' },
        { value: 'MEDIUM', name: 'MEDIUM' },
        { value: 'HIGH', name: 'HIGH' },
        { value: 'XHIGH', name: 'XHIGH' }
      ]
    }
  ];
}

function extractBlockText(block: unknown): string {
  if (typeof block === 'string') {
    return block;
  }
  if (!isPlainObject(block)) {
    return '';
  }
  if (typeof block.text === 'string') {
    return block.text;
  }
  if (typeof block.content === 'string') {
    return block.content;
  }
  if (isPlainObject(block.resource) && typeof block.resource.text === 'string') {
    return block.resource.text;
  }
  return '';
}

/** Extracts prompt text from ACP `session/prompt` or `_session/steering` params, joining blocks with `\n`. */
export function extractPromptText(params?: Record<string, unknown>): string {
  if (!params) {
    return '';
  }
  const prompt = params.prompt ?? params.message ?? params.text;
  if (typeof prompt === 'string') {
    return prompt;
  }
  if (Array.isArray(prompt)) {
    return prompt.map(extractBlockText).filter(Boolean).join('\n');
  }
  if (isPlainObject(prompt)) {
    return extractBlockText(prompt);
  }
  return '';
}

/** Routes incoming ACP JSON-RPC 2.0 frames across sessions. */
export class AcpRouter {
  public readonly sessions = new Map<string, SessionState>();
  private readonly deps: AcpDeps;
  private readonly activePrompts = new Set<Promise<void>>();

  constructor(deps: AcpDeps) {
    this.deps = deps;
  }

  /** Handles one parsed JSON-RPC frame (request or notification). */
  async handle(msg: unknown): Promise<void> {
    if (!isPlainObject(msg) || typeof msg.method !== 'string') {
      return;
    }
    const id = typeof msg.id === 'string' || typeof msg.id === 'number' ? msg.id : undefined;
    const params = isPlainObject(msg.params) ? msg.params : {};
    const method = msg.method;

    try {
      switch (method) {
        case 'initialize': {
          const isV2 = params.protocolVersion === 2 && isPlainObject(params.clientInfo);
          this.sendResult(id, {
            protocolVersion: isV2 ? 2 : 1,
            agentInfo: {
              name: 'gemini-agent-acp',
              version: this.deps.version
            },
            agentCapabilities: {
              loadSession: false,
              mcpCapabilities: {
                http: true
              },
              sessionCapabilities: {
                close: {},
                delete: {}
              }
            },
            _meta: {
              steering: {
                supported: true
              }
            }
          });
          break;
        }

        case 'session/new': {
          this.handleSessionNew(id, params);
          break;
        }

        case 'session/set_config_option': {
          this.handleSetConfigOption(id, params);
          break;
        }

        case 'session/set_model': {
          this.handleSetModel(id, params);
          break;
        }

        case 'session/prompt': {
          await this.handleSessionPrompt(id, params);
          break;
        }

        case 'session/cancel': {
          this.handleSessionCancel(id, params);
          break;
        }

        case '_session/steering': {
          this.handleSessionSteering(id, params);
          break;
        }

        case 'session/close':
        case 'session/delete': {
          this.handleSessionCloseOrDelete(id, params);
          break;
        }

        default: {
          if (id !== undefined) {
            this.sendError(id, -32601, `Method not found: ${method}`);
          }
          break;
        }
      }
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : String(err);
      if (id !== undefined) {
        this.sendError(id, INTERNAL_ERROR, message);
      }
    }
  }

  /** Resolves once all currently active `session/prompt` executions have settled. */
  async idle(): Promise<void> {
    while (this.activePrompts.size > 0) {
      await Promise.allSettled([...this.activePrompts]);
    }
  }

  /** Signals cancellation across all sessions with active prompts. */
  cancelAll(): void {
    for (const session of this.sessions.values()) {
      if (session.activePromptId !== null) {
        session.cancelRequested = true;
        session.abortController?.abort('shutdown');
      }
    }
  }

  /** Disconnects the HTTP MCP servers of every session. */
  async closeSessions(): Promise<void> {
    await Promise.allSettled([...this.sessions.values()].flatMap((session) => session.mcp?.close() ?? []));
  }

  private openSessionMcp(request: McpServersRequest): SessionMcp | undefined {
    for (const name of request.skipped) {
      process.stderr.write(
        `[gemini-acp:WARN] Skipping MCP server "${name}": not an HTTP server (stdio tools come from ACP_MCP_COMMAND).\n`
      );
    }
    for (const { name, reason } of request.invalid) {
      process.stderr.write(`[gemini-acp:WARN] Cannot use MCP server "${name}": ${reason}.\n`);
    }
    return request.http.length > 0 || request.invalid.length > 0 ? this.deps.openMcp(request) : undefined;
  }

  private handleSessionNew(id: string | number | undefined, params: Record<string, unknown>): void {
    if (params.mcpServers !== undefined && !Array.isArray(params.mcpServers)) {
      this.sendError(id, -32602, 'mcpServers must be an array');
      return;
    }

    const fileText = needsSystemPromptFile(params) ? this.deps.readSystemPromptFile() : null;
    const resolvedPrompt = resolveSessionSystemPrompt(params, fileText);
    if ('error' in resolvedPrompt) {
      this.sendError(id, -32602, resolvedPrompt.error);
      return;
    }

    const rawId = typeof params.sessionId === 'string' && params.sessionId.trim() !== '' ? params.sessionId : null;
    const sessionId = rawId ?? crypto.randomUUID();
    const session = new SessionState({
      id: sessionId,
      model: this.deps.defaultModel,
      thinkingLevel: this.deps.defaultThinkingLevel,
      systemInstruction: resolvedPrompt.text
    });
    session.mcp = this.openSessionMcp(parseMcpServers(params.mcpServers ?? []));
    void this.sessions.get(sessionId)?.mcp?.close();
    this.sessions.set(sessionId, session);

    this.sendResult(id, {
      sessionId,
      models: {
        currentModelId: session.model,
        availableModels: this.deps.availableModels.map((m) => ({ modelId: m, name: m }))
      },
      configOptions: buildConfigOptions(this.deps.availableModels, session.model, session.thinkingLevel)
    });
  }

  private handleSetConfigOption(id: string | number | undefined, params: Record<string, unknown>): void {
    const sessionId = typeof params.sessionId === 'string' ? params.sessionId : '';
    const session = this.sessions.get(sessionId);
    if (!session) {
      this.sendError(id, -32602, `Unknown session: ${sessionId}`);
      return;
    }
    if (session.activePromptId !== null) {
      this.sendError(id, INVALID_REQUEST, 'Cannot change session config while a prompt is active');
      return;
    }

    const configId = typeof params.configId === 'string' ? params.configId : params.id;
    const value = params.value;

    if (configId === 'model') {
      if (typeof value !== 'string' || !this.deps.availableModels.includes(value)) {
        this.sendError(id, -32602, `Unknown model value: ${String(value)}`);
        return;
      }
      session.model = value;
      this.sendResult(id, {
        configOptions: buildConfigOptions(this.deps.availableModels, session.model, session.thinkingLevel)
      });
      return;
    }

    if (configId === 'thinking_level') {
      if (value === 'default') {
        session.thinkingLevel = undefined;
        session.thinkingLevelOverridden = true;
      } else if (typeof value === 'string' && VALID_THINKING_VALUES.has(value as ThinkingLevel)) {
        session.thinkingLevel = value as ThinkingLevel;
        session.thinkingLevelOverridden = true;
      } else {
        this.sendError(id, -32602, `Unknown thinking_level value: ${String(value)}`);
        return;
      }
      this.sendResult(id, {
        configOptions: buildConfigOptions(this.deps.availableModels, session.model, session.thinkingLevel)
      });
      return;
    }

    this.sendError(id, -32602, `Unknown configId: ${String(configId)}`);
  }

  private handleSetModel(id: string | number | undefined, params: Record<string, unknown>): void {
    const sessionId = typeof params.sessionId === 'string' ? params.sessionId : '';
    const session = this.sessions.get(sessionId);
    if (!session) {
      this.sendError(id, -32602, `Unknown session: ${sessionId}`);
      return;
    }
    if (session.activePromptId !== null) {
      this.sendError(id, INVALID_REQUEST, 'Cannot change model while a prompt is active');
      return;
    }

    const modelId = params.modelId;
    if (typeof modelId !== 'string' || !this.deps.availableModels.includes(modelId)) {
      this.sendError(id, -32602, `Unknown modelId: ${String(modelId)}`);
      return;
    }
    session.model = modelId;
    this.sendResult(id, {});
  }

  private async handleSessionPrompt(id: string | number | undefined, params: Record<string, unknown>): Promise<void> {
    const sessionId = typeof params.sessionId === 'string' ? params.sessionId : '';
    const session = this.sessions.get(sessionId);
    if (!session) {
      this.sendError(id, -32602, `Unknown session: ${sessionId}`);
      return;
    }
    if (session.activePromptId !== null) {
      this.sendError(id, INVALID_REQUEST, `Session ${sessionId} already has an active prompt`);
      return;
    }

    const promptId = id ?? `prompt-${Date.now().toString()}`;
    const promptText = extractPromptText(params);

    session.activePromptId = promptId;
    session.cancelRequested = false;
    session.abortController = new AbortController();

    const task = (async () => {
      try {
        const result = await this.deps.runTurn(session, promptId, promptText);
        if ('error' in result) {
          const msg = result.error.startsWith('gemini:') ? result.error : `gemini: ${result.error}`;
          this.sendError(id, result.errorClass === 'auth' ? AUTH_REQUIRED : INTERNAL_ERROR, msg);
          return;
        }
        this.sendResult(id, {
          stopReason: result.stopReason,
          sessionId: session.id,
          usage: result.usage
        });
      } catch (err: unknown) {
        const reason = err instanceof Error ? err.message : String(err);
        const msg = reason.startsWith('gemini:') ? reason : `gemini: ${reason}`;
        this.sendError(id, INTERNAL_ERROR, msg);
      } finally {
        session.activePromptId = null;
        session.cancelRequested = false;
        session.abortController = null;
      }
    })();

    this.activePrompts.add(task);
    try {
      await task;
    } finally {
      this.activePrompts.delete(task);
    }
  }

  private handleSessionCancel(id: string | number | undefined, params: Record<string, unknown>): void {
    const sessionId = typeof params.sessionId === 'string' ? params.sessionId : '';
    const session = this.sessions.get(sessionId);
    if (!session || session.activePromptId === null) {
      if (id !== undefined) {
        this.sendResult(id, { cancelled: false });
      }
      return;
    }

    session.cancelRequested = true;
    session.abortController?.abort('cancelled');
    if (id !== undefined) {
      this.sendResult(id, { cancelled: true });
    }
  }

  private handleSessionSteering(id: string | number | undefined, params: Record<string, unknown>): void {
    const sessionId = typeof params.sessionId === 'string' ? params.sessionId : '';
    const session = this.sessions.get(sessionId);
    if (!session || session.activePromptId === null || session.cancelRequested) {
      const wasCancelled = session !== undefined && session.activePromptId !== null && session.cancelRequested;
      this.sendResult(id, {
        outcome: 'promptRequired',
        reason: wasCancelled ? 'turnCancelled' : 'noRunningTurn'
      });
      return;
    }

    const promptText = extractPromptText(params);
    const nostrMeta = parseNostrContext(promptText);
    session.queueSteer(promptText, `${STEER_HEADER}\n${promptText}`, nostrMeta.eventId);

    this.sendResult(id, { outcome: 'injected' });
  }

  private handleSessionCloseOrDelete(id: string | number | undefined, params: Record<string, unknown>): void {
    const sessionId = typeof params.sessionId === 'string' ? params.sessionId : '';
    if (!sessionId) {
      this.sendError(id, -32602, 'sessionId is required');
      return;
    }
    const session = this.sessions.get(sessionId);
    if (session) {
      if (session.activePromptId !== null) {
        session.cancelRequested = true;
        session.abortController?.abort('closed');
      }
      this.sessions.delete(sessionId);
      void session.mcp?.close();
    }
    this.sendResult(id, {});
  }

  private sendResult(id: string | number | undefined, result: Record<string, unknown>): void {
    if (id === undefined) {
      return;
    }
    this.deps.send({ jsonrpc: '2.0', id, result });
  }

  private sendError(id: string | number | undefined, code: number, message: string): void {
    if (id === undefined) {
      return;
    }
    this.deps.send({ jsonrpc: '2.0', id, error: { code, message } });
  }
}
