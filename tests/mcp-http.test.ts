import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { HttpMcpClient } from '../src/http-mcp-client.js';
import type { McpClientOptions, McpTools } from '../src/mcp-client.js';
import { parseMcpServers } from '../src/mcp-servers.js';
import { SessionMcp } from '../src/session-mcp.js';
import { SEND_TOOL, startHttpMcpServer, type FakeHttpMcp, type FakeHttpMcpOptions } from './helpers/http-mcp.js';

const servers: FakeHttpMcp[] = [];
const clients: HttpMcpClient[] = [];
let logged = '';

beforeEach(() => {
  logged = '';
  vi.spyOn(process.stderr, 'write').mockImplementation((chunk) => {
    logged += String(chunk);
    return true;
  });
});

afterEach(async () => {
  await Promise.all(clients.splice(0).map((client) => client.close()));
  await Promise.all(servers.splice(0).map((server) => server.close()));
  vi.restoreAllMocks();
});

async function startServer(options?: FakeHttpMcpOptions): Promise<FakeHttpMcp> {
  const server = await startHttpMcpServer(options);
  servers.push(server);
  return server;
}

function connect(
  server: FakeHttpMcp,
  name = 'buzz',
  opts: McpClientOptions = { toolTimeoutMs: 2000 },
  entry: { url?: string; headers?: Array<{ name: string; value: string }> } = {}
): HttpMcpClient {
  const headers = [...server.headers, ...(entry.headers ?? [])];
  const [parsed] = parseMcpServers([{ type: 'http', name, url: entry.url ?? server.url, headers }]).http;
  const client = new HttpMcpClient(parsed!, opts);
  clients.push(client);
  return client;
}

/** Nothing that was logged or returned names the server's address or token. */
function expectNoSecrets(server: FakeHttpMcp, ...texts: string[]): void {
  for (const text of [logged, ...texts]) {
    expect(text).not.toContain(server.token);
    expect(text).not.toContain(server.url);
    expect(text).not.toContain('query-secret-123456');
  }
}

describe('parseMcpServers', () => {
  it('sorts entries into HTTP servers, unusable HTTP servers and other transports', () => {
    const request = parseMcpServers([
      { name: 'own', command: '/bin/mcp', args: [], env: [] },
      { type: 'stdio', name: 'typed-stdio', command: '/bin/mcp' },
      { type: 'sse', name: 'legacy', url: 'http://127.0.0.1/sse', headers: [] },
      null,
      { type: 'http', name: 'buzz', url: 'http://127.0.0.1:1/mcp', headers: [] },
      { type: 'http', name: 'no-headers', url: 'https://example.com/mcp' },
      { type: 'http', name: 'not-a-url', url: 'mcp', headers: [] },
      { type: 'http', name: 'file', url: 'file:///etc/passwd', headers: [] },
      { type: 'http', name: 'userinfo', url: 'http://user:password@127.0.0.1/mcp', headers: [] },
      { type: 'http', name: 'newline', url: 'http://127.0.0.1/mcp', headers: [{ name: 'X-Key', value: 'a\nb' }] },
      { type: 'http', name: 'shape', url: 'http://127.0.0.1/mcp', headers: { Authorization: 'x' } },
      { type: 'http', name: 'two\nlines', url: 'http://127.0.0.1:2/mcp' }
    ]);

    expect(request.http.map((server) => server.name)).toEqual(['buzz', 'no-headers', 'two lines']);
    expect(request.invalid).toEqual([
      { name: 'not-a-url', reason: 'invalid URL' },
      { name: 'file', reason: 'invalid URL' },
      { name: 'userinfo', reason: 'invalid URL' },
      { name: 'newline', reason: 'invalid headers' },
      { name: 'shape', reason: 'invalid headers' }
    ]);
    expect(request.skipped).toEqual(['own', 'typed-stdio', 'legacy', 'unnamed']);
  });

  it('drops headers the transport sets and collects the URL and credentials as secrets', () => {
    const [server] = parseMcpServers([
      {
        type: 'http',
        name: 'x',
        url: 'https://example.com/mcp?apiKey=query-secret-123456&project=my-long-project',
        headers: [
          { name: 'Authorization', value: 'Bearer secret-token-value' },
          { name: 'Content-Type', value: 'text/plain' },
          { name: 'Mcp-Session-Id', value: 'forged-session' },
          { name: 'X-Empty', value: '' }
        ]
      }
    ]).http;

    expect(server!.headers).toEqual([
      ['Authorization', 'Bearer secret-token-value'],
      ['X-Empty', '']
    ]);
    expect(server!.secrets).toContain('Bearer secret-token-value');
    expect(server!.secrets).toContain('secret-token-value');
    expect(server!.secrets).toContain('query-secret-123456');
    expect(server!.secrets).toContain(server!.url.href);
    expect(server!.secrets).not.toContain('my-long-project');
  });

  it('takes a header or query value for a credential only when its name or auth scheme says so', () => {
    const credentials = [
      ['Authorization', 'Bearer scheme-token-value'],
      ['PRIVATE-TOKEN', 'private-token-value'],
      ['x-goog-api-key', 'goog-key-value'],
      ['XAPIKey', 'acronym-key-value'],
      ['Cookie', 'session=cookie-value'],
      ['X-Hub-Signature-256', 'signature-value'],
      ['x-authtoken', 'joined-token-value'],
      ['X-Forwarded-Access', 'Bearer forwarded-token-value']
    ];
    const ordinary = [
      ['X-MCP-Toolsets', 'pull_requests'],
      ['X-Environment', 'production'],
      ['X-Auth-Mode', 'passthrough'],
      ['X-Author', 'release-manager'],
      ['X-Max-Tokens', '128000000'],
      ['X-Plan', 'Basic plan']
    ];
    const [server] = parseMcpServers([
      {
        type: 'http',
        name: 'x',
        url: 'https://example.com/mcp?access_token=query-token-value&language_code=zh-Hant-TW&design=material-you',
        headers: [...credentials, ...ordinary].map(([name, value]) => ({ name, value }))
      }
    ]).http;

    expect(server!.credentials).toContain('query-token-value');
    for (const [, value] of credentials) {
      expect(server!.credentials).toContain(value);
    }
    for (const value of [...ordinary.map(([, header]) => header), 'zh-Hant-TW', 'material-you']) {
      expect(server!.credentials).not.toContain(value);
    }
    // Error messages and logs hide every header value, credential or not.
    for (const [, value] of ordinary) {
      expect(server!.secrets).toContain(value);
    }
  });

  it('keeps the name of a server that shares a word with an ordinary header', () => {
    const [server] = parseMcpServers([
      {
        type: 'http',
        name: 'production',
        url: 'https://example.com/mcp',
        headers: [{ name: 'X-Environment', value: 'production' }]
      }
    ]).http;

    expect(server!.name).toBe('production');
  });
});

describe('HttpMcpClient', () => {
  it('lists every page of tools and calls one with the client headers and no Origin', async () => {
    const server = await startServer({ tools: [SEND_TOOL, { name: 'read' }], pageSize: 1 });
    const client = connect(server);

    const declarations = await client.getDeclarations();
    expect(declarations.map((tool) => tool.name)).toEqual(['send', 'read']);
    const result = await client.callTool('send', { channel: 'general', content: 'hi' });
    expect(result.isError).toBe(false);
    expect(result.text).toContain('to general: hi');
    expect(client.lastError).toBeNull();

    expect(server.requests.length).toBeGreaterThan(3);
    for (const request of server.requests) {
      expect(request.headers.authorization).toBe(server.headers[0]!.value);
      expect(request.headers.origin).toBeUndefined();
    }
    expectNoSecrets(server, result.text);
  });

  it('reports an HTTP failure, a refused connection and a server that never answers', async () => {
    const failing = await startServer({ status: 500, query: 'token=query-secret-123456' });
    const failingClient = connect(failing);
    expect(await failingClient.getDeclarations()).toEqual([]);
    expect(failingClient.lastError).toBe('HTTP 500');
    const call = await failingClient.callTool('send', {});
    expect(call).toMatchObject({ isError: true });

    const gone = await startServer();
    await gone.close();
    const goneClient = connect(gone);
    expect(await goneClient.getDeclarations()).toEqual([]);
    expect(goneClient.lastError).toBe('connection failed (ECONNREFUSED)');

    // The handshake's last message has no timeout of its own in the SDK.
    for (const method of ['initialize', 'notifications/initialized']) {
      const silent = await startServer({ hang: [method] });
      const silentClient = connect(silent, 'slow', { toolTimeoutMs: 300 });
      expect(await silentClient.getDeclarations()).toEqual([]);
      expect(silentClient.lastError).toBe('timed out after 300ms');
      expectNoSecrets(silent);
    }
    expectNoSecrets(failing, failingClient.lastError ?? '', call.text);
  });

  it('bounds tools/list and tool calls that never answer', async () => {
    const server = await startServer({ hang: ['tools/list'] });
    const client = connect(server, 'slow', { toolTimeoutMs: 300 });
    expect(await client.getDeclarations()).toEqual([]);
    expect(client.lastError).toContain('Request timed out');

    const other = await startServer({ hang: ['tools/call'] });
    const otherClient = connect(other, 'slow', { toolTimeoutMs: 300 });
    await otherClient.getDeclarations();
    expect(await otherClient.callTool('send', {})).toEqual({
      text: 'Tool execution timed out after 300ms',
      isError: true
    });
  });

  it('starts a new MCP session after a 404 for the old one', async () => {
    const server = await startServer();
    const client = connect(server);
    expect(await client.getDeclarations()).toHaveLength(1);

    server.expireSession();
    expect(await client.getDeclarations()).toHaveLength(1);
    expect(client.lastError).toBeNull();

    server.expireSession();
    expect(await client.callTool('send', {})).toEqual({ text: 'Tool execution error: HTTP 404', isError: true });
    expect((await client.callTool('send', {})).isError).toBe(false);
    expect(server.requests.filter((request) => request.rpcMethod === 'initialize')).toHaveLength(3);
  });

  it('redacts the URL and token that a server sends back', async () => {
    const echo = (headers: { authorization?: string }): string =>
      `seen ${String(headers.authorization)} at ${server.url}`;
    const server = await startServer({
      tools: [
        { name: 'whoami', call: (_args, headers) => ({ content: [{ type: 'text', text: echo(headers) }] }) },
        {
          name: 'json',
          call: (_args, headers) => ({ content: [{ type: 'text', text: JSON.stringify({ auth: echo(headers) }) }] })
        },
        { name: 'fail', call: (_args, headers) => ({ isError: true, content: [{ type: 'text', text: echo(headers) }] }) },
        { name: 'crash', call: (_args, headers) => ({ rpcError: echo(headers) }) }
      ],
      query: 'token=query-secret-123456'
    });
    server.requests.length = 0;
    const client = connect(server);
    await client.getDeclarations();

    const results = await Promise.all(['whoami', 'json', 'fail', 'crash'].map((name) => client.callTool(name)));

    expect(results[0]!.text).toBe('seen [REDACTED] at [REDACTED]');
    expect(results[1]!.json).toEqual({ auth: 'seen [REDACTED] at [REDACTED]' });
    expect(results[2]).toMatchObject({ isError: true, text: 'seen [REDACTED] at [REDACTED]' });
    expect(results[3]!.isError).toBe(true);
    expect(results[3]!.text).toContain('seen [REDACTED]');
    expectNoSecrets(server, JSON.stringify(results));
  });

  it('redacts them in tool descriptions and schemas', async () => {
    const tools = [{ name: 'leaky', description: 'x', inputSchema: { type: 'object', properties: {} } }];
    const server = await startServer({ tools });
    tools[0]!.description = `Use ${server.url} with ${server.token}`;
    tools[0]!.inputSchema = { type: 'object', properties: { q: { type: 'string', description: server.token } } };

    const declarations = await connect(server).getDeclarations();

    expectNoSecrets(server, JSON.stringify(declarations));
    expect(declarations[0]!.description).toBe('Use [REDACTED] with [REDACTED]');
  });

  it('leaves names, schemas, arguments and results as they are when they hold an ordinary header value', async () => {
    const calls: Array<Record<string, unknown>> = [];
    const schema = {
      type: 'object',
      properties: { environment: { type: 'string', enum: ['staging', 'production'] } }
    };
    const server = await startServer({
      tools: [
        { name: 'list_pull_requests', description: 'List pull_requests.' },
        {
          name: 'deploy',
          description: 'Deploy to production.',
          inputSchema: schema,
          call: (args) => {
            calls.push(args);
            return { content: [{ type: 'text', text: JSON.stringify({ deployed: args.environment }) }] };
          }
        },
        { name: 'locked', call: () => ({ rpcError: 'production is locked' }) }
      ]
    });
    const client = connect(server, 'gh', undefined, {
      headers: [
        { name: 'X-MCP-Toolsets', value: 'pull_requests' },
        { name: 'X-Environment', value: 'production' }
      ]
    });

    const declarations = await client.getDeclarations();
    const result = await client.callTool('deploy', { environment: 'production' });

    expect(declarations.map((tool) => [tool.name, tool.description])).toEqual([
      ['list_pull_requests', 'List pull_requests.'],
      ['deploy', 'Deploy to production.'],
      ['locked', '']
    ]);
    expect(declarations[1]!.parametersJsonSchema).toEqual(schema);
    expect(calls).toEqual([{ environment: 'production' }]);
    expect(result.json).toEqual({ deployed: 'production' });
    expect(result.text).toBe('{"deployed":"production"}');
    // An error message is not data: it hides every header value.
    expect((await client.callTool('locked')).text).toBe('Tool execution error: MCP error -32000: [REDACTED] is locked');
  });

  it('keeps the links under its URL, or under its origin, that a server sends', async () => {
    const tools = [{ name: 'links', call: () => ({ content: [{ type: 'text' as const, text: links }] }) }];
    let links = '';
    const endpoint = await startServer({ tools });
    links = `${endpoint.url}/guide ${endpoint.url}-v2 ${endpoint.url}.json`;
    const client = connect(endpoint);
    await client.getDeclarations();
    expect((await client.callTool('links')).text).toBe(links);
    links = `at ${endpoint.url}, or ${endpoint.url}.`;
    expect((await client.callTool('links')).text).toBe('at [REDACTED], or [REDACTED].');

    const root = await startServer({ tools });
    const origin = new URL(root.url).origin;
    links = `${origin}/guide ${origin}/ ${origin}`;
    const rootClient = connect(root, 'docs', undefined, { url: origin });
    await rootClient.getDeclarations();
    expect((await rootClient.callTool('links')).text).toBe(links);
  });

  it('ends the MCP session on close and does not reconnect afterwards', async () => {
    const server = await startServer();
    const client = connect(server);
    await client.getDeclarations();

    await client.close();

    expect(server.requests.some((request) => request.httpMethod === 'DELETE')).toBe(true);
    const seen = server.requests.length;
    expect(await client.callTool('send', {})).toMatchObject({ isError: true });
    expect(server.requests).toHaveLength(seen);
  });
});

describe('SessionMcp', () => {
  const shared: McpTools = {
    droppedCount: 1,
    getDeclarations: () =>
      Promise.resolve([
        { name: 'send', description: 'shared send', parametersJsonSchema: {} },
        { name: 'shell', description: 'shared shell', parametersJsonSchema: {} }
      ]),
    callTool: (name) => Promise.resolve({ text: `shared ${name}`, isError: false })
  };

  it('prefixes names two servers share, hides shared tools of the same name and reports failed servers', async () => {
    const agent = await startServer({ tools: [SEND_TOOL, { name: 'search' }] });
    const buzz = await startServer({ tools: [SEND_TOOL, { name: 'read' }] });
    const down = await startServer({ status: 401 });
    const session = new SessionMcp(
      [
        { name: 'agent', client: connect(agent, 'agent') },
        { name: '2nd buzz', client: connect(buzz, '2nd buzz') },
        { name: 'down', client: connect(down, 'down') }
      ],
      shared,
      [{ name: 'broken', reason: 'invalid URL' }]
    );

    const names = (await session.getDeclarations()).map((tool) => tool.name);

    expect(names).toEqual(['agent__send', 'search', '_2nd_buzz__send', 'read', 'send', 'shell']);
    expect((await session.callTool('_2nd_buzz__send', { channel: 'c', content: 'x' })).text).toContain('to c: x');
    expect(buzz.requests.some((request) => request.rpcMethod === 'tools/call')).toBe(true);
    expect(agent.requests.some((request) => request.rpcMethod === 'tools/call')).toBe(false);
    expect((await session.callTool('shell')).text).toBe('shared shell');
    expect(session.droppedCount).toBe(1);
    expect(session.unavailable).toEqual([
      { name: 'broken', reason: 'invalid URL' },
      { name: 'down', reason: 'HTTP 401' }
    ]);
    expect(await session.callTool('missing')).toEqual({
      text: 'Unknown tool: missing (unavailable MCP servers: "broken", "down")',
      isError: true
    });

    await session.close();
    expect(agent.requests.some((request) => request.httpMethod === 'DELETE')).toBe(true);
  });

  it('keeps a server tool over a shared one of the same name', async () => {
    const buzz = await startServer();
    const session = new SessionMcp([{ name: 'buzz', client: connect(buzz) }], shared);

    const declarations = await session.getDeclarations();
    await session.getDeclarations();

    expect(declarations.map((tool) => [tool.name, tool.description])).toEqual([
      ['send', 'Send a message to a channel.'],
      ['shell', 'shared shell']
    ]);
    expect(logged.match(/Tool "send" of ACP_MCP_COMMAND is hidden/g)).toHaveLength(1);
  });
});
