import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { buildRequest, streamGenerateContent } from '../src/gemini/client.js';
import {
  E2E_API_KEY,
  callChunks,
  runSpawnedAdapter,
  sse,
  sseChunk,
  textChunks,
  waitFor
} from './helpers/acp.js';

const WIRE_FIXTURE = JSON.parse(
  fs.readFileSync(fileURLToPath(new URL('./fixtures/buzz-acp-wire.json', import.meta.url)), 'utf8')
) as {
  initialize: Record<string, unknown>;
  sessionNew: Record<string, unknown>;
  sessionPrompt: Record<string, unknown>;
  steering: Record<string, unknown>;
  cancel: Record<string, unknown>;
  acceptedStopReasons: string[];
  acceptedSteerOutcomes: string[];
  requiredUsageFields: string[];
};

function withSessionId(frame: Record<string, unknown>, sessionId: string): Record<string, unknown> {
  return JSON.parse(JSON.stringify(frame).replaceAll('__SESSION_ID__', sessionId)) as Record<string, unknown>;
}

describe('gemini-agent-acp binary end-to-end', () => {
  it('handles buzz-acp wire frames end-to-end without duplicating system-prompt.md [B1, M11]', async () => {
    const cwd = fs.mkdtempSync(path.join(os.tmpdir(), 'gemini-cwd-'));
    fs.writeFileSync(path.join(cwd, 'system-prompt.md'), 'PERSONA_UNIQUE_ELIO_MARKER_ON_DISK');

    try {
      const run = await runSpawnedAdapter({
        cwd,
        reply: (res, n) => {
          if (n === 1) {
            sse(res, callChunks([{ id: 'c1', name: 'reply', args: { text: 'Summary done' } }]));
            return;
          }
          sse(res, textChunks('All posted.'));
        },
        run: async ({ send, stdout, messages }) => {
          send(WIRE_FIXTURE.initialize);
          await waitFor(() => stdout().includes('"id":1'), 5000, 'initialize reply');

          send(WIRE_FIXTURE.sessionNew);
          await waitFor(() => stdout().includes('"id":2'), 5000, 'session/new reply');
          const newRes = messages().find((m) => m.id === 2)?.result as { sessionId: string } | undefined;
          const sid = newRes!.sessionId;

          send(withSessionId(WIRE_FIXTURE.sessionPrompt, sid));
          await waitFor(() => stdout().includes('"id":3'), 10_000, 'prompt reply');
        }
      });

      expect(run.exitCode).toBe(0);
      const initReply = run.messages.find((m) => m.id === 1)?.result as Record<string, unknown>;
      expect(initReply.protocolVersion).toBe(2);

      const promptReply = run.messages.find((m) => m.id === 3)?.result as {
        stopReason: string;
        usage: Record<string, number>;
      };
      expect(WIRE_FIXTURE.acceptedStopReasons).toContain(promptReply.stopReason);
      for (const field of WIRE_FIXTURE.requiredUsageFields) {
        expect(typeof promptReply.usage[field]).toBe('number');
      }

      // Persona appears once from buzz-acp systemPrompt, never duplicated from system-prompt.md
      const sysText = run.requests[0]!.body.systemInstruction?.parts[0]?.text ?? '';
      expect(sysText).toContain('PERSONA_UNIQUE_ELIO_MARKER');
      expect(sysText).not.toContain('PERSONA_UNIQUE_ELIO_MARKER_ON_DISK');
    } finally {
      fs.rmSync(cwd, { recursive: true, force: true });
    }
  }, 15_000);

  it('runs a two-step tool turn checking thoughtSignature round-trip, countTokens schema drop, and clean MCP env', async () => {
    const toolsJson = JSON.stringify([
      { name: 'meeting_wait', description: 'wait', inputSchema: { type: 'object', properties: {} } },
      { name: 'broken_tool', description: 'bad', inputSchema: { type: 'object', properties: {} } },
      { name: 'reply', description: 'reply', inputSchema: { type: 'object', properties: {} } }
    ]);

    const run = await runSpawnedAdapter({
      env: { MOCK_MCP_TOOLS_JSON: toolsJson },
      countTokens: (res, req) => {
        const decls =
          req.body.generateContentRequest?.tools?.[0]?.functionDeclarations ??
          req.body.tools?.[0]?.functionDeclarations ??
          [];
        if (decls.some((d) => d.name === 'broken_tool')) {
          res.writeHead(400, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              error: { code: 400, message: 'invalid schema at broken_tool', status: 'INVALID_ARGUMENT' }
            })
          );
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ totalTokens: 10 }));
      },
      reply: (res, n, req) => {
        // Real Gemini sends key in header only, never in URL
        expect(req.headers['x-goog-api-key']).toBe(E2E_API_KEY);
        if (n === 1) {
          sse(res, callChunks([{ id: 'call_w', name: 'meeting_wait', signature: 'SIG_ROUND_TRIP_ABC' }]));
          return;
        }
        const modelTurn = req.body.contents?.[1];
        const sig = modelTurn?.parts[0]?.thoughtSignature;
        if (sig !== 'SIG_ROUND_TRIP_ABC') {
          res.writeHead(400, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: { code: 400, message: 'Function call is missing a thought_signature' } }));
          return;
        }
        sse(res, textChunks('Tool round-trip complete.'));
      },
      run: async ({ send, stdout, messages }) => {
        send({ jsonrpc: '2.0', id: 1, method: 'session/new', params: { sessionId: 's-tools', mcpServers: [] } });
        await waitFor(() => stdout().includes('"id":1'), 5000, 'session/new');
        expect(messages()[0]).toBeDefined();
        send({ jsonrpc: '2.0', id: 2, method: 'session/prompt', params: { sessionId: 's-tools', prompt: 'run tool' } });
        await waitFor(() => stdout().includes('"id":2'), 10_000, 'session/prompt');
      }
    });

    expect(run.exitCode).toBe(0);
    expect(run.messages.find((m) => m.id === 2)?.result).toMatchObject({ stopReason: 'end_turn' });
    expect(run.calls).toEqual(['meeting_wait']);
    // Bad tool schema dropped by batched countTokens bisection before request
    expect(run.countTokensRequests.length).toBeGreaterThanOrEqual(2);
    expect(run.requests[0]!.body.tools?.[0]?.functionDeclarations.map((d) => d.name)).toEqual([
      'meeting_wait',
      'reply'
    ]);
    // Subprocess never received GEMINI_* or GOOGLE_* env variables
    expect(run.mcpEnv.some((k) => /^(?:GEMINI|GOOGLE)_/i.test(k))).toBe(false);
    // Notice API key never leaked into stderr config line
    expect(run.stderr).not.toContain(E2E_API_KEY);
  }, 15_000);

  it('fails over on 503 with fallback thinkingConfig, emits gemini.fallback=true span, and redacts API keys', async () => {
    const run = await runSpawnedAdapter({
      trace: true,
      env: {
        GEMINI_FALLBACK_MODEL: 'gemini-4-hydrogen',
        GEMINI_THINKING_LEVEL: 'HIGH',
        GEMINI_FALLBACK_THINKING_LEVEL: 'LOW',
        GEMINI_INCLUDE_THOUGHTS: 'true',
        GEMINI_FIRST_EVENT_TIMEOUT_MS: '500'
      },
      reply: (res, n) => {
        if (n === 1) {
          res.writeHead(503, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              error: { code: 503, message: `UNAVAILABLE for key ${E2E_API_KEY}`, status: 'UNAVAILABLE' }
            })
          );
          return;
        }
        sse(res, textChunks('Fallback answered cleanly.'), 'gemini-4-hydrogen');
      },
      run: async ({ send, stdout }) => {
        send({ jsonrpc: '2.0', id: 1, method: 'session/new', params: { sessionId: 's-fb', mcpServers: [] } });
        await waitFor(() => stdout().includes('"id":1'), 5000, 'session/new');
        send({ jsonrpc: '2.0', id: 2, method: 'session/prompt', params: { sessionId: 's-fb', prompt: 'failover test' } });
        await waitFor(() => stdout().includes('"id":2'), 10_000, 'prompt reply');
      }
    });

    expect(run.exitCode).toBe(0);
    expect(run.requests.map((r) => r.model)).toEqual(['gemini-3.8-flash', 'gemini-4-hydrogen']);
    expect(run.requests[0]!.body.generationConfig?.thinkingConfig).toEqual({
      thinkingLevel: 'HIGH',
      includeThoughts: true
    });
    expect(run.requests[1]!.body.generationConfig?.thinkingConfig).toEqual({
      thinkingLevel: 'LOW',
      includeThoughts: true
    });

    const llmFallback = run.spans.find((s) => s.name === 'llm:gemini-4-hydrogen');
    expect(llmFallback?.attributes['gemini.fallback']).toBe(true);
    expect(JSON.stringify(run.spans)).not.toContain(E2E_API_KEY);
  }, 15_000);

  it('waits for running prompts on immediate stdin EOF before exiting 0, and supports steering & cancel', async () => {
    // 1. Immediate stdin EOF after prompt: must NOT abort active turn before reply goes out!
    const runEof = await runSpawnedAdapter({
      reply: async (res) => {
        await new Promise((r) => setTimeout(r, 250));
        sse(res, textChunks('Finished after EOF.'));
      },
      run: async ({ send, closeStdin }) => {
        send({ jsonrpc: '2.0', id: 1, method: 'session/new', params: { sessionId: 's-eof', mcpServers: [] } });
        send({ jsonrpc: '2.0', id: 2, method: 'session/prompt', params: { sessionId: 's-eof', prompt: 'work' } });
        closeStdin();
      }
    });
    expect(runEof.exitCode).toBe(0);
    expect(runEof.messages.find((m) => m.id === 2)?.result).toMatchObject({ stopReason: 'end_turn' });

    // 2. Steering + cancel in spawned binary
    const runCancel = await runSpawnedAdapter({
      env: { MOCK_MCP_SLOW_TOOLS: 'meeting_wait:4000' },
      reply: (res, n) => {
        if (n === 1) {
          sse(res, callChunks([{ id: 'c1', name: 'meeting_wait' }]));
          return;
        }
        sse(res, textChunks('Done.'));
      },
      run: async ({ send, stdout, messages }) => {
        send(WIRE_FIXTURE.sessionNew);
        await waitFor(() => stdout().includes('"id":2'), 5000, 'sessionNew');
        const sid = (messages().find((m) => m.id === 2)?.result as { sessionId: string }).sessionId;
        send(withSessionId(WIRE_FIXTURE.sessionPrompt, sid));
        await waitFor(() => stdout().includes('"sessionUpdate":"tool_call"'), 5000, 'tool_call');
        send(withSessionId(WIRE_FIXTURE.steering, sid));
        await waitFor(() => stdout().includes('"id":4'), 5000, 'steer reply');
        expect(messages().find((m) => m.id === 4)?.result).toEqual({ outcome: 'injected' });
        send(withSessionId(WIRE_FIXTURE.cancel, sid));
        await waitFor(() => stdout().includes('"id":3'), 5000, 'cancelled prompt');
      }
    });
    expect(runCancel.messages.find((m) => m.id === 3)?.result).toMatchObject({ stopReason: 'cancelled' });

    // 3. Breaker wrap-up in spawned binary
    const runWrapup = await runSpawnedAdapter({
      env: { MOCK_MCP_EXTRA_TOOLS: 'meeting_join' },
      reply: (res, n) => {
        if (n <= 2) {
          sse(res, callChunks([{ id: `c_${n}`, name: 'meeting_join' }]));
          return;
        }
        sse(res, textChunks('Wrapped up.'));
      },
      run: async ({ send, stdout }) => {
        send({ jsonrpc: '2.0', id: 1, method: 'session/new', params: { sessionId: 's-w', mcpServers: [] } });
        await waitFor(() => stdout().includes('"id":1'), 5000, 'session/new');
        send({ jsonrpc: '2.0', id: 2, method: 'session/prompt', params: { sessionId: 's-w', prompt: 'join' } });
        await waitFor(() => stdout().includes('"id":2'), 10_000, 'wrapup result');
      }
    });
    expect(runWrapup.messages.find((m) => m.id === 2)?.result).toMatchObject({ stopReason: 'end_turn' });
    expect(runWrapup.requests).toHaveLength(3);

    // 4. SIGTERM received after stdin EOF draining starts must cancel active turns promptly
    let markGeminiStarted!: () => void;
    const geminiStarted = new Promise<void>((r) => {
      markGeminiStarted = r;
    });
    const runSigAfterEof = await runSpawnedAdapter({
      reply: (res) => {
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        res.write(':\n\n');
        markGeminiStarted();
        res.on('close', () => res.end());
      },
      run: async ({ send, closeStdin, signalProcess, stdout }) => {
        send({ jsonrpc: '2.0', id: 1, method: 'session/new', params: { sessionId: 's-sig', mcpServers: [] } });
        await waitFor(() => stdout().includes('"id":1'), 5000, 'session/new before SIGTERM');
        send({ jsonrpc: '2.0', id: 2, method: 'session/prompt', params: { sessionId: 's-sig', prompt: 'slow work' } });
        await geminiStarted;
        closeStdin();
        await new Promise((r) => setTimeout(r, 50));
        signalProcess('SIGTERM');
      }
    });
    expect(runSigAfterEof.exitCode).toBe(0);
    expect(runSigAfterEof.stderr).toContain('Received SIGTERM, cancelling active turns and shutting down');
    expect(runSigAfterEof.messages.find((m) => m.id === 2)?.result).toMatchObject({ stopReason: 'cancelled' });
  }, 25_000);

  it('sends temperature to the API only when GEMINI_TEMPERATURE is set', async () => {
    const sentGenerationConfig = async (env: Record<string, string>) => {
      const run = await runSpawnedAdapter({
        env,
        reply: (res) => sse(res, textChunks('ok')),
        run: async ({ send, stdout }) => {
          send({ jsonrpc: '2.0', id: 1, method: 'session/new', params: { sessionId: 's-temp', mcpServers: [] } });
          await waitFor(() => stdout().includes('"id":1'), 5000, 'session/new');
          send({ jsonrpc: '2.0', id: 2, method: 'session/prompt', params: { sessionId: 's-temp', prompt: 'hi' } });
          await waitFor(() => stdout().includes('"id":2'), 10_000, 'session/prompt');
        }
      });
      return run.requests[0]!.body.generationConfig;
    };

    expect(await sentGenerationConfig({})).toBeUndefined();
    // 0 is a value the user chose, not "unset".
    expect(await sentGenerationConfig({ GEMINI_TEMPERATURE: '0' })).toEqual({ temperature: 0 });
  }, 20_000);

  it('redacts accidental API keys echoed inside startup config warnings on stderr', async () => {
    const run = await runSpawnedAdapter({
      env: {
        GEMINI_API_KEY: E2E_API_KEY,
        GEMINI_MODEL: `models/${E2E_API_KEY}`
      },
      reply: (res) => sse(res, textChunks('ok')),
      run: async ({ send, stdout }) => {
        send({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: 2, clientInfo: { name: 'test', version: '1.0' } } });
        await waitFor(() => stdout().includes('"id":1'), 5000, 'initialize');
      }
    });
    expect(run.exitCode).toBe(0);
    expect(run.stderr).toContain('[REDACTED]');
    expect(run.stderr).not.toContain(E2E_API_KEY);
  }, 15_000);

  it('handles reply nudge and slow first event gracefully', async () => {
    let release!: () => void;
    const held = new Promise<void>((r) => {
      release = r;
    });
    const run = await runSpawnedAdapter({
      reply: async (res, n) => {
        if (n === 1) {
          res.writeHead(200, { 'Content-Type': 'text/event-stream' });
          res.write(sseChunk({ candidates: [{ content: { role: 'model', parts: [{ text: 'Plain unposted text' }] }, finishReason: 'STOP' }] }));
          res.end();
          release();
          return;
        }
        if (n === 2) {
          sse(res, callChunks([{ id: 'c2', name: 'reply', args: { text: 'Posted now' } }]));
          return;
        }
        sse(res, textChunks('Done.'));
      },
      run: async ({ send, stdout, messages }) => {
        send(WIRE_FIXTURE.sessionNew);
        await waitFor(() => stdout().includes('"id":2'), 5000, 'sessionNew');
        const sid = (messages().find((m) => m.id === 2)?.result as { sessionId: string }).sessionId;
        send(withSessionId(WIRE_FIXTURE.sessionPrompt, sid));
        await held;
        await waitFor(() => stdout().includes('"id":3'), 10_000, 'prompt end');
      }
    });
    expect(run.calls).toEqual(['reply']);
    expect(run.requests).toHaveLength(3);
  }, 15_000);

  it.skipIf(process.env.RUN_LIVE_GEMINI_TESTS !== '1')(
    'live Gemini smoke: runs a 3.8-flash tool turn and transfers its signed turn to 4-hydrogen [W1]',
    async () => {
      const apiKey = (process.env.GEMINI_API_KEY ?? process.env.GOOGLE_API_KEY ?? '').trim();
      expect(apiKey).not.toBe('');

      const tools = [
        {
          name: 'get_time',
          description: 'Returns current UTC timestamp',
          parametersJsonSchema: {
            type: 'object',
            properties: { tz: { type: 'string' } },
            required: ['tz']
          }
        }
      ];

      const step1Req = buildRequest({
        contents: [{ role: 'user', parts: [{ text: 'Call get_time with tz="UTC" once.' }] }],
        tools,
        temperature: 0,
        thinkingConfig: { thinkingLevel: 'LOW' }
      });

      const step1 = await streamGenerateContent({
        baseUrl: 'https://generativelanguage.googleapis.com',
        apiVersion: 'v1beta',
        model: 'gemini-3.8-flash',
        apiKey,
        request: step1Req,
        requestTimeoutMs: 30_000,
        firstEventTimeoutMs: 25_000
      });

      const calls = step1.accumulator.calls();
      expect(calls.length).toBeGreaterThanOrEqual(1);
      const firstModelTurn = step1.accumulator.content();
      expect(firstModelTurn.parts.some((p) => typeof p.thoughtSignature === 'string' && p.thoughtSignature.length > 0)).toBe(true);

      const step2Req = buildRequest({
        contents: [
          { role: 'user', parts: [{ text: 'Call get_time with tz="UTC" once.' }] },
          firstModelTurn,
          {
            role: 'user',
            parts: calls.map((c) => ({
              functionResponse: {
                ...(c.id ? { id: c.id } : {}),
                name: c.name,
                response: { utc: '2026-12-01T00:00:00Z' }
              }
            }))
          }
        ],
        tools,
        temperature: 0,
        thinkingConfig: { thinkingLevel: 'LOW' }
      });

      const step2 = await streamGenerateContent({
        baseUrl: 'https://generativelanguage.googleapis.com',
        apiVersion: 'v1beta',
        model: 'gemini-4-hydrogen',
        apiKey,
        request: step2Req,
        requestTimeoutMs: 30_000,
        firstEventTimeoutMs: 25_000
      });

      expect(step2.accumulator.finishReason()).toBe('STOP');
      expect(step2.accumulator.text().length).toBeGreaterThan(0);
    },
    60_000
  );
});
