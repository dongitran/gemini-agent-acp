/**
 * session-mcp.ts — The tools of a session whose `session/new` asked for HTTP MCP servers: theirs,
 * plus those of the shared `ACP_MCP_COMMAND` server.
 */

import { HttpMcpClient } from './http-mcp-client.js';
import type { McpClient, McpClientOptions, McpToolResult, McpTools } from './mcp-client.js';
import type { McpServersRequest, UnavailableMcpServer } from './mcp-servers.js';
import { registerSecret } from './telemetry.js';
import type { GeminiFunctionDeclaration } from './types.js';

const MAX_TOOL_NAME_LENGTH = 64;

export interface SessionMcpServer {
  name: string;
  client: McpClient;
}

/** `<server>__<tool>` in the characters Gemini accepts for a function name. */
function qualifiedName(server: string, tool: string): string {
  const name = `${server}__${tool}`.replaceAll(/[^A-Za-z0-9_-]/g, '_');
  return (/^[A-Za-z_]/.test(name) ? name : `_${name}`).slice(0, MAX_TOOL_NAME_LENGTH);
}

function freeName(wanted: string, taken: ReadonlyMap<string, unknown>): string {
  let name = wanted;
  for (let n = 2; taken.has(name); n += 1) {
    const suffix = `_${n.toString()}`;
    name = `${wanted.slice(0, MAX_TOOL_NAME_LENGTH - suffix.length)}${suffix}`;
  }
  return name;
}

export class SessionMcp implements McpTools {
  private readonly servers: readonly SessionMcpServer[];
  private readonly shared: McpTools;
  private readonly invalid: readonly UnavailableMcpServer[];
  private readonly hiddenShared = new Set<string>();
  /** `server` is set for a tool of a `session/new` server. */
  private routes = new Map<string, { tools: McpTools; name: string; server?: string }>();

  constructor(
    servers: readonly SessionMcpServer[],
    shared: McpTools,
    invalid: readonly UnavailableMcpServer[] = []
  ) {
    this.servers = servers;
    this.shared = shared;
    this.invalid = invalid;
  }

  get droppedCount(): number {
    return this.servers.reduce((sum, server) => sum + server.client.droppedCount, this.shared.droppedCount);
  }

  /** The requested servers that cannot be used as of the latest attempt, with the reason. */
  get unavailable(): UnavailableMcpServer[] {
    const failed = this.servers.flatMap(({ name, client }) =>
      client.lastError === null ? [] : [{ name, reason: client.lastError }]
    );
    return [...this.invalid, ...failed];
  }

  /**
   * Lists every server's tools. A name two session servers share gets the server's name in front, and
   * a session server's tool hides a shared one of the same name.
   */
  async getDeclarations(signal?: AbortSignal): Promise<GeminiFunctionDeclaration[]> {
    const [shared, ...own] = await Promise.all([
      this.shared.getDeclarations(signal),
      ...this.servers.map((server) => server.client.getDeclarations(signal))
    ]);
    const uses = new Map<string, number>();
    for (const tool of own.flat()) {
      uses.set(tool.name, (uses.get(tool.name) ?? 0) + 1);
    }

    const routes = new Map<string, { tools: McpTools; name: string; server?: string }>();
    const declarations: GeminiFunctionDeclaration[] = [];
    this.servers.forEach((server, index) => {
      for (const tool of own[index] ?? []) {
        const wanted = (uses.get(tool.name) ?? 0) > 1 ? qualifiedName(server.name, tool.name) : tool.name;
        const name = freeName(wanted, routes);
        routes.set(name, { tools: server.client, name: tool.name, server: server.name });
        declarations.push({ ...tool, name });
      }
    });
    for (const tool of shared) {
      if (!routes.has(tool.name)) {
        routes.set(tool.name, { tools: this.shared, name: tool.name });
        declarations.push(tool);
      } else if (!this.hiddenShared.has(tool.name)) {
        this.hiddenShared.add(tool.name);
        process.stderr.write(
          `[gemini-acp:WARN] Tool "${tool.name}" of ACP_MCP_COMMAND is hidden by a session MCP server's tool.\n`
        );
      }
    }
    this.routes = routes;
    return declarations;
  }

  /**
   * The `session/new` server and its own tool that `name` of the last getDeclarations() stands for;
   * undefined for a tool of the shared server.
   */
  route(name: string): { server: string; tool: string } | undefined {
    const route = this.routes.get(name);
    return route?.server === undefined ? undefined : { server: route.server, tool: route.name };
  }

  async callTool(name: string, args: Record<string, unknown> = {}, signal?: AbortSignal): Promise<McpToolResult> {
    const route = this.routes.get(name);
    if (route) {
      return route.tools.callTool(route.name, args, signal);
    }
    const down = this.unavailable.map((server) => `"${server.name}"`).join(', ');
    const why = down === '' ? '' : ` (unavailable MCP servers: ${down})`;
    return { text: `Unknown tool: ${name}${why}`, isError: true };
  }

  /** Disconnects this session's own servers; the shared one stays. */
  async close(): Promise<void> {
    await Promise.allSettled(this.servers.map((server) => server.client.close()));
  }
}

/** Creates the clients of a session's HTTP servers and starts connecting them in the background. */
export function openSessionMcp(request: McpServersRequest, shared: McpTools, opts: McpClientOptions): SessionMcp {
  const servers = request.http.map((server) => {
    // For traces. Other header values are ordinary words, which would be blanked everywhere.
    for (const secret of [...server.urls, ...server.credentials]) {
      registerSecret(secret);
    }
    const client = new HttpMcpClient(server, opts);
    // A failure stays in `client.lastError` and is retried by the next turn.
    void client.init().catch(() => undefined);
    return { name: server.name, client };
  });
  return new SessionMcp(servers, shared, request.invalid);
}
