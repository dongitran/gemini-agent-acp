/**
 * http-mcp-client.ts — One MCP server over Streamable HTTP, taken from `session/new` `mcpServers`.
 * Its URL, header values and token never reach a log line or an error message. What the model reads
 * loses only the URL and credentials (`scrubReply`), so tool names, schemas and results stay usable.
 */

import { setTimeout as sleep } from 'node:timers/promises';
import type { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport, StreamableHTTPError } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import type { Transport } from '@modelcontextprotocol/sdk/shared/transport.js';
import { McpError } from '@modelcontextprotocol/sdk/types.js';
import { McpClient, type McpClientOptions, type McpToolInput, type McpToolResult } from './mcp-client.js';
import { oneLine, scrubReply, scrubText, scrubValue, type HttpMcpServer } from './mcp-servers.js';

/** Longest wait to connect or to list tools; a shorter `MCP_TOOL_TIMEOUT_MS` wins. */
const CONNECT_TIMEOUT_MS = 30_000;
const SESSION_END_TIMEOUT_MS = 1_000;
const MAX_TOOL_PAGES = 50;
const MAX_ERROR_CHARS = 200;

class ConnectTimeoutError extends Error {}

/** The system error code behind a failed `fetch` (`ECONNREFUSED`, `ENOTFOUND`, ...). */
function causeCode(err: TypeError): string | null {
  const cause = err.cause;
  return typeof cause === 'object' && cause !== null && 'code' in cause && typeof cause.code === 'string'
    ? cause.code
    : null;
}

export class HttpMcpClient extends McpClient {
  private readonly server: HttpMcpServer;
  private readonly connectTimeoutMs: number;
  private disposed = false;

  constructor(server: HttpMcpServer, opts: McpClientOptions = {}) {
    super('', [], opts);
    this.server = server;
    this.connectTimeoutMs = Math.min(this.toolTimeoutMs, CONNECT_TIMEOUT_MS);
  }

  override async init(): Promise<void> {
    if (!this.disposed) {
      await super.init();
    }
  }

  override async callTool(
    name: string,
    args: Record<string, unknown> = {},
    signal?: AbortSignal
  ): Promise<McpToolResult> {
    const result = await super.callTool(name, args, signal);
    return {
      ...result,
      text: this.redactReply(result.text),
      ...(result.json !== undefined ? { json: scrubValue(result.json, this.redactReply) } : {})
    };
  }

  /** Ends the MCP session and stays closed. */
  override async close(): Promise<void> {
    this.disposed = true;
    const transport = this.transport;
    if (transport instanceof StreamableHTTPClientTransport && transport.sessionId !== undefined) {
      await Promise.race([
        transport.terminateSession().catch(() => undefined),
        sleep(SESSION_END_TIMEOUT_MS, undefined, { ref: false })
      ]);
    }
    await super.close();
  }

  protected override get label(): string {
    return `HTTP server "${this.server.name}"`;
  }

  protected override createTransport(): Transport {
    return new StreamableHTTPClientTransport(this.server.url, {
      requestInit: { headers: this.server.headers }
    });
  }

  protected override async connectClient(client: Client, transport: Transport): Promise<void> {
    let timer: NodeJS.Timeout | undefined;
    // The SDK puts no timeout on the `notifications/initialized` request that ends the handshake.
    const deadline = new Promise<never>((_resolve, reject) => {
      timer = setTimeout(() => {
        reject(new ConnectTimeoutError(`timed out after ${this.connectTimeoutMs.toString()}ms`));
        void transport.close().catch(() => undefined);
      }, this.connectTimeoutMs);
    });
    try {
      await Promise.race([client.connect(transport), deadline]);
    } finally {
      clearTimeout(timer);
    }
  }

  protected override async listTools(client: Client, signal: AbortSignal): Promise<McpToolInput[]> {
    try {
      return await this.listAllTools(client, signal);
    } catch (err: unknown) {
      if (!this.isSessionExpired(err)) {
        throw err;
      }
      await super.close();
      await this.init();
      if (!this.client) {
        throw err;
      }
      return this.listAllTools(this.client, signal);
    }
  }

  /** Only a fixed phrase, a status or the server's scrubbed message: fetch errors quote headers and URLs. */
  protected override describeError(err: unknown): string {
    if (err instanceof ConnectTimeoutError) {
      return err.message;
    }
    if (err instanceof StreamableHTTPError && err.code !== undefined && err.code > 0) {
      return `HTTP ${err.code.toString()}`;
    }
    if (err instanceof McpError) {
      return oneLine(scrubText(err.message, this.server.secrets), MAX_ERROR_CHARS);
    }
    if (err instanceof TypeError) {
      const code = causeCode(err);
      return code === null ? 'connection failed' : `connection failed (${code})`;
    }
    return 'invalid response';
  }

  protected override onRequestError(err: unknown): void {
    if (this.isSessionExpired(err)) {
      // The next use starts a new MCP session.
      void super.close();
    }
  }

  /** MCP: a 404 for a request with a session id means that session is gone. */
  private isSessionExpired(err: unknown): boolean {
    return err instanceof StreamableHTTPError && err.code === 404 && this.transport?.sessionId !== undefined;
  }

  private async listAllTools(client: Client, signal: AbortSignal): Promise<McpToolInput[]> {
    const tools: McpToolInput[] = [];
    let cursor: string | undefined;
    for (let page = 0; page < MAX_TOOL_PAGES; page += 1) {
      const response = await client.listTools(cursor === undefined ? undefined : { cursor }, {
        signal,
        timeout: this.connectTimeoutMs
      });
      tools.push(...response.tools);
      cursor = response.nextCursor;
      if (cursor === undefined) {
        break;
      }
    }
    // Names stay as the server gave them: the model calls a tool by the name it was offered.
    return tools.map(({ name, description, inputSchema }) => ({
      name,
      ...(description !== undefined ? { description: this.redactReply(description) } : {}),
      inputSchema: scrubValue(inputSchema, this.redactReply)
    }));
  }

  /** A server may send back what it was sent. */
  private readonly redactReply = (text: string): string => scrubReply(text, this.server);
}
