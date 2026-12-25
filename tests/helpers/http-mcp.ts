/**
 * A Streamable HTTP MCP server that behaves like the one Buzz 1.x hands its agents: a bearer token on
 * 127.0.0.1, POST only, no `Origin`, and one `initialize` per server.
 */

import { randomUUID } from 'node:crypto';
import http from 'node:http';
import type { AddressInfo } from 'node:net';

export interface FakeToolResult {
  content?: Array<{ type: 'text'; text: string }>;
  isError?: boolean;
  /** Answer with a JSON-RPC error carrying this message instead. */
  rpcError?: string;
}

export interface FakeTool {
  name: string;
  description?: string;
  inputSchema?: Record<string, unknown>;
  call?: (args: Record<string, unknown>, headers: http.IncomingHttpHeaders) => FakeToolResult;
}

export interface FakeHttpMcpOptions {
  tools?: FakeTool[];
  /** Answer every request with this status, echoing the request headers in the body. */
  status?: number;
  /** JSON-RPC methods that are never answered. */
  hang?: readonly string[];
  pageSize?: number;
  /** A query string added to `url`. */
  query?: string;
}

export interface FakeHttpMcpRequest {
  httpMethod: string;
  rpcMethod?: string;
  headers: http.IncomingHttpHeaders;
}

export interface FakeHttpMcp {
  url: string;
  token: string;
  /** The `mcpServers` headers a client has to send. */
  headers: Array<{ name: string; value: string }>;
  requests: FakeHttpMcpRequest[];
  /** Forgets the current MCP session, as a restarted server would. */
  expireSession(): void;
  close(): Promise<void>;
}

export const SEND_TOOL: FakeTool = {
  name: 'send',
  description: 'Send a message to a channel.',
  inputSchema: {
    type: 'object',
    properties: { channel: { type: 'string' }, content: { type: 'string' } },
    required: ['channel', 'content']
  },
  call: (args) => ({
    content: [{ type: 'text', text: `sent ${'ab'.repeat(32)} to ${String(args.channel)}: ${String(args.content)}` }]
  })
};

export async function startHttpMcpServer(options: FakeHttpMcpOptions = {}): Promise<FakeHttpMcp> {
  const token = `tok-${randomUUID()}`;
  const tools = options.tools ?? [SEND_TOOL];
  const requests: FakeHttpMcpRequest[] = [];
  let sessionId: string | null = null;
  let claimed = false;
  let stopped = false;
  let port = 0;

  const server = http.createServer((req, res) => {
    res.shouldKeepAlive = false;
    const chunks: Buffer[] = [];
    req.on('data', (chunk: Buffer) => chunks.push(chunk));
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8');
      const message = raw ? (JSON.parse(raw) as { id?: number; method?: string; params?: Record<string, unknown> }) : {};
      requests.push({ httpMethod: req.method ?? '', rpcMethod: message.method, headers: req.headers });

      const reply = (status: number, body?: unknown, headers: Record<string, string> = {}): void => {
        res.writeHead(status, { 'Content-Type': 'application/json', ...headers });
        res.end(body === undefined ? undefined : JSON.stringify(body));
      };
      const result = (value: unknown, headers?: Record<string, string>): void => {
        reply(200, { jsonrpc: '2.0', id: message.id, result: value }, headers);
      };

      if (options.status !== undefined) {
        reply(options.status, { error: `refused ${String(req.headers.authorization)} at ${String(req.url)}` });
        return;
      }
      const refused =
        stopped ||
        req.headers.origin !== undefined ||
        req.headers.host !== `127.0.0.1:${port.toString()}` ||
        req.headers.authorization !== `Bearer ${token}`;
      if (refused) {
        reply(404);
        return;
      }
      if (req.method !== 'POST') {
        reply(405);
        return;
      }
      if (message.method !== undefined && options.hang?.includes(message.method)) {
        return;
      }
      if (message.method === 'initialize') {
        if (claimed) {
          stopped = true;
          reply(404);
          return;
        }
        claimed = true;
        sessionId = randomUUID();
        result(
          {
            protocolVersion: message.params?.protocolVersion,
            capabilities: { tools: {} },
            serverInfo: { name: 'fake-buzz', version: '1' }
          },
          { 'Mcp-Session-Id': sessionId }
        );
        return;
      }
      if (req.headers['mcp-session-id'] !== sessionId) {
        reply(404);
        return;
      }
      if (message.id === undefined) {
        reply(202);
        return;
      }
      if (message.method === 'tools/list') {
        const from = Number(message.params?.cursor ?? 0);
        const to = from + (options.pageSize ?? tools.length);
        result({
          tools: tools.slice(from, to).map((tool) => ({
            name: tool.name,
            description: tool.description ?? '',
            inputSchema: tool.inputSchema ?? { type: 'object', properties: {} }
          })),
          ...(to < tools.length ? { nextCursor: to.toString() } : {})
        });
        return;
      }
      if (message.method === 'tools/call') {
        const tool = tools.find((candidate) => candidate.name === message.params?.name);
        const answer = tool?.call?.((message.params?.arguments ?? {}) as Record<string, unknown>, req.headers) ?? {
          content: [{ type: 'text', text: 'ok' }]
        };
        if (answer.rpcError !== undefined) {
          reply(200, { jsonrpc: '2.0', id: message.id, error: { code: -32000, message: answer.rpcError } });
          return;
        }
        result(answer);
        return;
      }
      result({});
    });
  });

  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  port = (server.address() as AddressInfo).port;

  return {
    url: `http://127.0.0.1:${port.toString()}/mcp${options.query ? `?${options.query}` : ''}`,
    token,
    headers: [{ name: 'Authorization', value: `Bearer ${token}` }],
    requests,
    expireSession: () => {
      sessionId = null;
      claimed = false;
    },
    close: async () => {
      server.closeAllConnections();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  };
}
