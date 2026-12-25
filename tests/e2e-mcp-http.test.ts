import { describe, expect, it } from 'vitest';
import type { GeminiFunctionResponse } from '../src/types.js';
import { callChunks, runSpawnedAdapter, sse, textChunks, waitFor, type RecordedHttpRequest } from './helpers/acp.js';
import { SEND_TOOL, startHttpMcpServer } from './helpers/http-mcp.js';

type Run = Awaited<ReturnType<typeof runSpawnedAdapter>>;

const BUZZ_1X_INITIALIZE = {
  protocolVersion: 1,
  clientCapabilities: {},
  clientInfo: { name: 'buzz', version: '1' }
};

/** initialize, session/new with `mcpServers`, then one prompt, the way a client drives the adapter. */
function promptWith(mcpServers: unknown[], initialize: Record<string, unknown> = BUZZ_1X_INITIALIZE) {
  return async ({
    send,
    stdout,
    messages
  }: {
    send: (frame: Record<string, unknown>) => void;
    stdout: () => string;
    messages: () => Array<Record<string, unknown>>;
  }): Promise<void> => {
    send({ jsonrpc: '2.0', id: 1, method: 'initialize', params: initialize });
    await waitFor(() => stdout().includes('"id":1'), 5000, 'initialize reply');
    send({ jsonrpc: '2.0', id: 2, method: 'session/new', params: { cwd: '/', mcpServers } });
    await waitFor(() => stdout().includes('"id":2'), 5000, 'session/new reply');
    const session = messages().find((m) => m.id === 2)?.result as { sessionId: string } | undefined;
    send({
      jsonrpc: '2.0',
      id: 3,
      method: 'session/prompt',
      params: { sessionId: session?.sessionId, prompt: [{ type: 'text', text: 'Say hi in general.' }] }
    });
    await waitFor(() => stdout().includes('"id":3'), 10_000, 'prompt reply');
  };
}

function resultOf(run: Run, id: number): Record<string, unknown> {
  const reply = run.messages.find((m) => m.id === id);
  expect(reply?.error).toBeUndefined();
  return reply?.result as Record<string, unknown>;
}

function offeredTools(request: RecordedHttpRequest): string[] {
  return request.body.tools?.[0]?.functionDeclarations.map((tool) => tool.name) ?? [];
}

function toolResponses(request: RecordedHttpRequest): GeminiFunctionResponse[] {
  return (request.body.contents ?? []).flatMap((content) =>
    content.parts.flatMap((part) => (part.functionResponse ? [part.functionResponse] : []))
  );
}

function agentText(run: Run): string {
  return run.messages
    .flatMap((message) => {
      const update = (message.params as { update?: { sessionUpdate: string; content?: { text: string } } } | undefined)
        ?.update;
      return update?.sessionUpdate === 'agent_message_chunk' ? [update.content?.text ?? ''] : [];
    })
    .join('');
}

/** Everything the adapter wrote, logged, traced or sent to the model. */
function everythingWritten(run: Run): string {
  return [run.stdout, run.stderr, JSON.stringify(run.spans), JSON.stringify(run.requests)].join('\n');
}

describe('gemini-agent-acp binary with HTTP MCP servers', () => {
  it('runs a Buzz 1.x session: offers the server tools, calls send, and keeps its address and token private', async () => {
    const server = await startHttpMcpServer({
      query: 'token=query-secret-123456',
      tools: [
        SEND_TOOL,
        {
          name: 'whoami',
          call: (_args, headers) => ({
            content: [{ type: 'text', text: `${String(headers.authorization)} ${String(headers.host)}` }]
          })
        }
      ]
    });
    try {
      const run = await runSpawnedAdapter({
        trace: true,
        reply: (res, n) => {
          if (n === 1) {
            sse(
              res,
              callChunks([
                { id: 'c1', name: 'send', args: { channel: 'general', content: 'hi' } },
                { id: 'c2', name: 'whoami' }
              ])
            );
            return;
          }
          sse(res, textChunks('Done.'));
        },
        run: promptWith([
          { name: 'own', command: '/nonexistent/mcp', args: [], env: [{ name: 'OWN_SECRET', value: 'stdio-env-value' }] },
          { type: 'http', name: 'buzz', url: server.url, headers: server.headers }
        ])
      });

      expect(run.exitCode).toBe(0);
      const capabilities = resultOf(run, 1).agentCapabilities as { mcpCapabilities: { http: boolean } };
      expect(capabilities.mcpCapabilities.http).toBe(true);
      expect(resultOf(run, 3).stopReason).toBe('end_turn');

      // The session server's tools come with those of ACP_MCP_COMMAND.
      expect(offeredTools(run.requests[0]!)).toEqual(expect.arrayContaining(['send', 'whoami', 'reply']));
      const [sent, whoami] = toolResponses(run.requests[1]!);
      expect(JSON.stringify(sent!.response)).toContain('to general: hi');
      expect(whoami!.response).toEqual({ result: `[REDACTED] 127.0.0.1:${new URL(server.url).port}` });
      expect(server.requests.filter((r) => r.rpcMethod === 'initialize')).toHaveLength(1);
      expect(server.requests.every((r) => r.headers.authorization === server.headers[0]!.value)).toBe(true);

      expect(run.stderr).toContain('Skipping MCP server "own"');
      expect(run.spans.length).toBeGreaterThan(0);
      for (const secret of [server.token, server.url, 'query-secret-123456', 'stdio-env-value']) {
        expect(everythingWritten(run)).not.toContain(secret);
      }
    } finally {
      await server.close();
    }
  }, 20_000);

  it('does not rewrite tool names, schemas or results that hold an ordinary header value', async () => {
    const deployed: Array<Record<string, unknown>> = [];
    const server = await startHttpMcpServer({
      tools: [
        { name: 'list_pull_requests' },
        {
          name: 'deploy',
          inputSchema: {
            type: 'object',
            properties: { environment: { type: 'string', enum: ['staging', 'production'] } }
          },
          call: (args) => {
            deployed.push(args);
            return { content: [{ type: 'text', text: `deployed to ${String(args.environment)}` }] };
          }
        }
      ]
    });
    try {
      const run = await runSpawnedAdapter({
        reply: (res, n) => {
          const calls = [
            { id: 'c1', name: 'list_pull_requests' },
            { id: 'c2', name: 'deploy', args: { environment: 'production' } }
          ];
          sse(res, n === 1 ? callChunks(calls) : textChunks('Done.'));
        },
        run: promptWith([
          {
            type: 'http',
            name: 'gh',
            url: server.url,
            headers: [
              ...server.headers,
              { name: 'X-MCP-Toolsets', value: 'pull_requests' },
              { name: 'X-Environment', value: 'production' }
            ]
          }
        ])
      });

      expect(resultOf(run, 3).stopReason).toBe('end_turn');
      expect(offeredTools(run.requests[0]!)).toEqual(expect.arrayContaining(['list_pull_requests', 'deploy']));
      expect(JSON.stringify(run.requests[0]!.body.tools)).toContain('"enum":["staging","production"]');
      expect(deployed).toEqual([{ environment: 'production' }]);
      expect(toolResponses(run.requests[1]!).map((r) => r.response)).toEqual([
        { result: 'ok' },
        { result: 'deployed to production' }
      ]);
      expect(everythingWritten(run)).not.toContain(server.token);
    } finally {
      await server.close();
    }
  }, 20_000);

  it('says which servers it cannot use and still ends the turn, without their address or token', async () => {
    const failing = await startHttpMcpServer({ status: 500, query: 'token=query-secret-123456' });
    const silent = await startHttpMcpServer({ hang: ['initialize'] });
    const gone = await startHttpMcpServer();
    await gone.close();
    try {
      const run = await runSpawnedAdapter({
        trace: true,
        env: { MCP_TOOL_TIMEOUT_MS: '500' },
        reply: (res) => sse(res, textChunks('I could not reach the tools.')),
        run: promptWith([
          { type: 'http', name: 'failing', url: failing.url, headers: failing.headers },
          { type: 'http', name: 'silent', url: silent.url, headers: silent.headers },
          { type: 'http', name: 'gone', url: gone.url, headers: gone.headers },
          { type: 'http', name: 'bad', url: 'http://user:userinfo-password@127.0.0.1/mcp', headers: [] }
        ])
      });

      expect(run.exitCode).toBe(0);
      expect(resultOf(run, 3).stopReason).toBe('end_turn');
      const text = agentText(run);
      expect(text).toContain('MCP server "bad" is unavailable: invalid URL.');
      expect(text).toContain('MCP server "failing" is unavailable: HTTP 500.');
      expect(text).toContain('MCP server "silent" is unavailable: timed out after 500ms.');
      expect(text).toContain('MCP server "gone" is unavailable: connection failed (ECONNREFUSED).');
      for (const server of [failing, silent, gone]) {
        expect(everythingWritten(run)).not.toContain(server.token);
        expect(everythingWritten(run)).not.toContain(server.url);
      }
      expect(everythingWritten(run)).not.toContain('query-secret-123456');
      expect(everythingWritten(run)).not.toContain('userinfo-password');
    } finally {
      await failing.close();
      await silent.close();
    }
  }, 20_000);

  it('accepts the stdio server buzz-acp sends and uses ACP_MCP_COMMAND, without logging its signing key', async () => {
    const run = await runSpawnedAdapter({
      reply: (res) => sse(res, textChunks('Ready.')),
      run: promptWith(
        [
          {
            name: 'buzz-dev-mcp',
            command: '/usr/local/bin/buzz-dev-mcp',
            args: [],
            env: [{ name: 'BUZZ_PRIVATE_KEY', value: 'nsec1signingkeyfromsessionnew' }]
          }
        ],
        { protocolVersion: 2, clientInfo: { name: 'buzz-acp', version: '1.0' } }
      )
    });

    expect(run.exitCode).toBe(0);
    expect(resultOf(run, 1).protocolVersion).toBe(2);
    expect(resultOf(run, 3).stopReason).toBe('end_turn');
    expect(offeredTools(run.requests[0]!)).toContain('reply');
    expect(run.stderr).toContain('Skipping MCP server "buzz-dev-mcp"');
    expect(everythingWritten(run)).not.toContain('nsec1signingkeyfromsessionnew');
  }, 20_000);
});
