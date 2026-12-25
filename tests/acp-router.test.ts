import { describe, expect, it, vi } from 'vitest';
import {
  AcpRouter,
  buildConfigOptions,
  extractPromptText,
  resolveSessionSystemPrompt
} from '../src/acp/router.js';
import type { AcpDeps, AcpStopReason, TurnResult } from '../src/acp/router.js';
import type { SessionState } from '../src/acp/session.js';
import type { TurnUsage } from '../src/acp/usage.js';
import type { McpTools } from '../src/mcp-client.js';
import type { McpServersRequest } from '../src/mcp-servers.js';
import { SessionMcp } from '../src/session-mcp.js';

interface RpcFrame {
  jsonrpc: '2.0';
  id?: string | number;
  result?: Record<string, unknown>;
  error?: { code: number; message: string };
}

function createHarness(overrides: Partial<AcpDeps> = {}) {
  const sent: RpcFrame[] = [];
  const readSystemPromptFile = vi.fn(() => 'FILE_PERSONA');
  const defaultRunTurn = vi.fn<(session: SessionState, id: string | number, promptText: string) => Promise<TurnResult>>(async () => ({
    stopReason: 'end_turn',
    usage: { inputTokens: 10, outputTokens: 5, thoughtTokens: 1, cachedReadTokens: 2, totalTokens: 17 }
  }));

  const sharedTools: McpTools = {
    droppedCount: 0,
    getDeclarations: () => Promise.resolve([]),
    callTool: () => Promise.resolve({ text: '', isError: false })
  };
  const openMcp = vi.fn((request: McpServersRequest) => new SessionMcp([], sharedTools, request.invalid));

  const deps: AcpDeps = {
    send: (frame) => sent.push(frame as RpcFrame),
    runTurn: defaultRunTurn,
    readSystemPromptFile,
    openMcp,
    availableModels: ['gemini-3.8-flash', 'gemini-4-hydrogen'],
    defaultModel: 'gemini-3.8-flash',
    defaultThinkingLevel: 'LOW',
    version: '0.1.0',
    ...overrides
  };

  const router = new AcpRouter(deps);
  const lastReply = () => sent.at(-1);
  return { router, sent, lastReply, readSystemPromptFile, defaultRunTurn, openMcp };
}

describe('resolveSessionSystemPrompt & extractPromptText & buildConfigOptions', () => {
  it('a systemPrompt string from buzz-acp is the whole instruction; the file is not read [B1]', () => {
    const combined = '[Base]\n…\n[System]\nPERSONA\n[Team Instructions]\n…';
    expect(resolveSessionSystemPrompt({ systemPrompt: combined }, 'PERSONA')).toEqual({ text: combined });
    expect(
      resolveSessionSystemPrompt({ systemPrompt: { mode: 'override', content: [{ type: 'text', text: 'X' }] } }, 'PERSONA')
    ).toEqual({ text: 'X' });
    expect(
      resolveSessionSystemPrompt({ systemPrompt: { mode: 'append', content: [{ type: 'text', text: 'X' }] } }, 'PERSONA')
    ).toEqual({ text: 'PERSONA\n\nX' });
    expect(resolveSessionSystemPrompt({ _meta: { systemPrompt: { append: 'X' } } }, 'PERSONA')).toEqual({
      text: 'PERSONA\n\nX'
    });
    expect(resolveSessionSystemPrompt({}, 'PERSONA')).toEqual({ text: 'PERSONA' });
    expect(resolveSessionSystemPrompt({ systemPrompt: { mode: 'replace' } }, 'PERSONA')).toHaveProperty('error');
  });

  it('extractPromptText joins text and resource.resource.text blocks with newlines', () => {
    expect(extractPromptText({ prompt: 'plain text' })).toBe('plain text');
    expect(
      extractPromptText({
        prompt: [
          { type: 'text', text: 'line 1' },
          { type: 'resource', resource: { uri: 'file:///a.txt', text: 'line 2' } },
          { content: 'line 3' }
        ]
      })
    ).toBe('line 1\nline 2\nline 3');
    expect(extractPromptText({})).toBe('');
  });

  it('buildConfigOptions builds model and thinking_level select options with default', () => {
    const opts = buildConfigOptions(['gemini-3.8-flash', 'gemini-4-hydrogen'], 'gemini-3.8-flash', undefined);
    expect(opts).toHaveLength(2);
    expect(opts[0]).toMatchObject({
      id: 'model',
      category: 'model',
      type: 'select',
      currentValue: 'gemini-3.8-flash'
    });
    expect(opts[1]).toMatchObject({
      id: 'thinking_level',
      category: 'thought_level',
      type: 'select',
      currentValue: 'default'
    });
    expect(opts[1]?.options.map((o) => o.value)).toEqual([
      'default',
      'MINIMAL',
      'LOW',
      'MEDIUM',
      'HIGH',
      'XHIGH'
    ]);
  });
});

describe('AcpRouter', () => {
  it('negotiates protocolVersion 2 only when clientInfo and protocolVersion=2 are sent, otherwise 1', async () => {
    const { router, sent } = createHarness();
    await router.handle({
      jsonrpc: '2.0',
      id: 1,
      method: 'initialize',
      params: { protocolVersion: 2, clientInfo: { name: 'buzz-acp', version: '1.0' } }
    });
    expect(sent[0]).toEqual({
      jsonrpc: '2.0',
      id: 1,
      result: {
        protocolVersion: 2,
        agentInfo: { name: 'gemini-agent-acp', version: '0.1.0' },
        agentCapabilities: {
          loadSession: false,
          mcpCapabilities: { http: true },
          sessionCapabilities: { close: {}, delete: {} }
        },
        _meta: { steering: { supported: true } }
      }
    });

    await router.handle({ jsonrpc: '2.0', id: 2, method: 'initialize', params: { protocolVersion: 2 } });
    expect(sent[1]?.result?.protocolVersion).toBe(1);
    await router.handle({ jsonrpc: '2.0', id: 3, method: 'initialize', params: { protocolVersion: 1 } });
    expect(sent[2]?.result?.protocolVersion).toBe(1);
  });

  it('rejects a non-array mcpServers or invalid systemPrompt on session/new with -32602 and reads file lazily', async () => {
    const { router, sent, readSystemPromptFile } = createHarness();
    await router.handle({
      jsonrpc: '2.0',
      id: 1,
      method: 'session/new',
      params: { sessionId: 'bad-mcp', mcpServers: { name: 'ext' } }
    });
    expect(sent[0]?.error?.code).toBe(-32602);

    await router.handle({
      jsonrpc: '2.0',
      id: 2,
      method: 'session/new',
      params: { sessionId: 'bad-sp', systemPrompt: { mode: 'replace' } }
    });
    expect(sent[1]?.error?.code).toBe(-32602);

    // Neither rejected call created a session: prompting them fails with -32602.
    await router.handle({ jsonrpc: '2.0', id: 3, method: 'session/prompt', params: { sessionId: 'bad-sp', prompt: 'hi' } });
    expect(sent[2]?.error?.code).toBe(-32602);
    expect(readSystemPromptFile).not.toHaveBeenCalled();

    // String systemPrompt skips file read completely.
    await router.handle({
      jsonrpc: '2.0',
      id: 4,
      method: 'session/new',
      params: { sessionId: 's-str', mcpServers: [], systemPrompt: 'COMBINED PROMPT' }
    });
    expect(sent[3]?.result?.sessionId).toBe('s-str');
    expect(readSystemPromptFile).not.toHaveBeenCalled();

    // Default / append reads file.
    await router.handle({
      jsonrpc: '2.0',
      id: 5,
      method: 'session/new',
      params: { sessionId: 's-file', mcpServers: [] }
    });
    expect(sent[4]?.result?.sessionId).toBe('s-file');
    expect(readSystemPromptFile).toHaveBeenCalledTimes(1);
  });

  it('opens only the HTTP entries of mcpServers, logs the others by name, and closes them with the session', async () => {
    const stderr = vi.spyOn(process.stderr, 'write').mockImplementation(() => true);
    try {
      const { router, sent, openMcp } = createHarness();
      const stdioOnly = { name: 'buzz-dev-mcp', command: '/opt/mcp', args: [], env: [{ name: 'BUZZ_PRIVATE_KEY', value: 'nsec1-stdio-secret' }] };
      await router.handle({
        jsonrpc: '2.0',
        id: 1,
        method: 'session/new',
        params: { sessionId: 'stdio', mcpServers: [stdioOnly] }
      });
      expect(sent[0]?.result?.sessionId).toBe('stdio');
      expect(openMcp).not.toHaveBeenCalled();
      expect(router.sessions.get('stdio')?.mcp).toBeUndefined();

      const http = { type: 'http', name: 'buzz', url: 'http://127.0.0.1:9/mcp', headers: [] };
      await router.handle({
        jsonrpc: '2.0',
        id: 2,
        method: 'session/new',
        params: { sessionId: 'http', mcpServers: [stdioOnly, http, { type: 'sse', name: 'legacy' }] }
      });
      expect(sent[1]?.result?.sessionId).toBe('http');
      expect(openMcp).toHaveBeenCalledTimes(1);
      const request = openMcp.mock.calls[0]![0];
      expect(request.http.map((server) => server.name)).toEqual(['buzz']);
      expect(request.skipped).toEqual(['buzz-dev-mcp', 'legacy']);

      const logged = stderr.mock.calls.map((call) => String(call[0])).join('');
      expect(logged).toContain('Skipping MCP server "buzz-dev-mcp"');
      expect(logged).toContain('Skipping MCP server "legacy"');
      expect(logged).not.toContain('nsec1-stdio-secret');

      const close = vi.spyOn(router.sessions.get('http')!.mcp!, 'close');
      await router.handle({ jsonrpc: '2.0', id: 3, method: 'session/new', params: { sessionId: 'http', mcpServers: [http] } });
      expect(close).toHaveBeenCalledTimes(1);

      const closeReplacement = vi.spyOn(router.sessions.get('http')!.mcp!, 'close');
      await router.handle({ jsonrpc: '2.0', id: 4, method: 'session/delete', params: { sessionId: 'http' } });
      expect(closeReplacement).toHaveBeenCalledTimes(1);

      await router.handle({ jsonrpc: '2.0', id: 5, method: 'session/new', params: { sessionId: 'late', mcpServers: [http] } });
      const closeAtShutdown = vi.spyOn(router.sessions.get('late')!.mcp!, 'close');
      await router.closeSessions();
      expect(closeAtShutdown).toHaveBeenCalledTimes(1);
    } finally {
      stderr.mockRestore();
    }
  });

  it('handles set_config_option, set_model, steering, cancel, close/delete, and runTurn errors', async () => {
    let resolveTurn!: (r: { stopReason: AcpStopReason; usage: ReturnType<TurnUsage['toAcp']> }) => void;
    let capturedSession!: SessionState;
    const { router, sent } = createHarness({
      runTurn: async (session) => {
        capturedSession = session;
        return new Promise((resolve) => {
          resolveTurn = resolve;
        });
      }
    });

    await router.handle({ jsonrpc: '2.0', id: 1, method: 'session/new', params: { sessionId: 's1', mcpServers: [] } });
    expect(sent[0]?.result).toMatchObject({
      sessionId: 's1',
      models: {
        currentModelId: 'gemini-3.8-flash',
        availableModels: [
          { modelId: 'gemini-3.8-flash', name: 'gemini-3.8-flash' },
          { modelId: 'gemini-4-hydrogen', name: 'gemini-4-hydrogen' }
        ]
      }
    });

    // Valid & invalid config changes while idle
    await router.handle({
      jsonrpc: '2.0',
      id: 2,
      method: 'session/set_config_option',
      params: { sessionId: 's1', configId: 'model', value: 'gemini-4-hydrogen' }
    });
    expect(sent[1]?.result?.configOptions).toBeDefined();

    await router.handle({
      jsonrpc: '2.0',
      id: 3,
      method: 'session/set_config_option',
      params: { sessionId: 's1', configId: 'thinking_level', value: 'default' }
    });
    expect((sent[2]?.result?.configOptions as Array<{ currentValue: string }>)[1]?.currentValue).toBe('default');

    await router.handle({
      jsonrpc: '2.0',
      id: 4,
      method: 'session/set_config_option',
      params: { sessionId: 's1', configId: 'thinking_level', value: 'BOGUS' }
    });
    expect(sent[3]?.error?.code).toBe(-32602);

    await router.handle({
      jsonrpc: '2.0',
      id: 5,
      method: 'session/set_model',
      params: { sessionId: 's1', modelId: 'no-such-model' }
    });
    expect(sent[4]?.error?.code).toBe(-32602);

    await router.handle({
      jsonrpc: '2.0',
      id: 6,
      method: 'session/set_model',
      params: { sessionId: 's1', modelId: 'gemini-3.8-flash' }
    });
    expect(sent[5]?.result).toEqual({});

    // Idle steering returns promptRequired
    await router.handle({
      jsonrpc: '2.0',
      id: 7,
      method: '_session/steering',
      params: { sessionId: 's1', prompt: 'hello early' }
    });
    expect(sent[6]?.result).toEqual({ outcome: 'promptRequired', reason: 'noRunningTurn' });

    // Start prompt (unawaited while testing mid-turn RPCs)
    const promptPromise = router.handle({
      jsonrpc: '2.0',
      id: 8,
      method: 'session/prompt',
      params: { sessionId: 's1', prompt: 'run job' }
    });
    await Promise.resolve();
    expect(capturedSession.thinkingLevel).toBeUndefined();
    expect(capturedSession.model).toBe('gemini-3.8-flash');

    // Config changes blocked (-32600) while prompt runs
    await router.handle({
      jsonrpc: '2.0',
      id: 9,
      method: 'session/set_config_option',
      params: { sessionId: 's1', configId: 'model', value: 'gemini-4-hydrogen' }
    });
    expect(sent[7]?.error?.code).toBe(-32600);

    await router.handle({
      jsonrpc: '2.0',
      id: 10,
      method: 'session/set_model',
      params: { sessionId: 's1', modelId: 'gemini-4-hydrogen' }
    });
    expect(sent[8]?.error?.code).toBe(-32600);

    // Steering while running -> injected
    await router.handle({
      jsonrpc: '2.0',
      id: 11,
      method: '_session/steering',
      params: { sessionId: 's1', prompt: 'steer payload' }
    });
    expect(sent[9]?.result).toEqual({ outcome: 'injected' });
    expect(capturedSession.pendingSteers[0]).toContain('steer payload');

    // session/cancel signals without rolling back; steer afterward gets promptRequired
    const rollbackSpy = vi.spyOn(capturedSession, 'rollback');
    await router.handle({ jsonrpc: '2.0', method: 'session/cancel', params: { sessionId: 's1' } });
    expect(capturedSession.cancelRequested).toBe(true);
    expect(capturedSession.abortController?.signal.aborted).toBe(true);
    expect(rollbackSpy).not.toHaveBeenCalled();

    await router.handle({
      jsonrpc: '2.0',
      id: 12,
      method: '_session/steering',
      params: { sessionId: 's1', prompt: 'late steer' }
    });
    expect(sent[10]?.result).toEqual({ outcome: 'promptRequired', reason: 'turnCancelled' });

    resolveTurn({
      stopReason: 'cancelled',
      usage: { inputTokens: 0, outputTokens: 0, thoughtTokens: 0, cachedReadTokens: 0, totalTokens: 0 }
    });
    await promptPromise;
    expect(sent[11]?.result).toMatchObject({ stopReason: 'cancelled', sessionId: 's1' });
  });

  it('maps runTurn { error } of an API key failure to -32000 gemini: <reason> and session/close cancels a running turn', async () => {
    const abortSignals: AbortSignal[] = [];
    const { router, sent } = createHarness({
      runTurn: async (session) => {
        if (session.abortController) {
          abortSignals.push(session.abortController.signal);
        }
        if (session.id === 's-err') {
          return { error: 'GEMINI_API_KEY is not set', errorClass: 'auth' };
        }
        return await new Promise((resolve) => {
          session.abortController?.signal.addEventListener('abort', () => {
            resolve({
              stopReason: 'cancelled',
              usage: { inputTokens: 0, outputTokens: 0, thoughtTokens: 0, cachedReadTokens: 0, totalTokens: 0 }
            });
          });
        });
      }
    });

    await router.handle({ jsonrpc: '2.0', id: 1, method: 'session/new', params: { sessionId: 's-err', mcpServers: [] } });
    await router.handle({ jsonrpc: '2.0', id: 2, method: 'session/prompt', params: { sessionId: 's-err', prompt: 'hi' } });
    expect(sent[1]?.error).toEqual({ code: -32000, message: 'gemini: GEMINI_API_KEY is not set' });

    await router.handle({ jsonrpc: '2.0', id: 3, method: 'session/new', params: { sessionId: 's-close', mcpServers: [] } });
    const p = router.handle({
      jsonrpc: '2.0',
      id: 4,
      method: 'session/prompt',
      params: { sessionId: 's-close', prompt: 'hold' }
    });
    await Promise.resolve();
    await router.handle({ jsonrpc: '2.0', id: 5, method: 'session/close', params: { sessionId: 's-close' } });
    expect(abortSignals[1]?.aborted).toBe(true);
    await router.idle();
    await p;
  });

  it('keeps -32000 away from errors of the adapter itself and from a second prompt', async () => {
    let release!: () => void;
    const { router, sent } = createHarness({
      runTurn: (session) => {
        if (session.id === 'throws') {
          return Promise.reject(new Error('boom'));
        }
        return new Promise((resolve) => {
          release = () => resolve({ error: 'gemini: stopped', errorClass: 'other' });
        });
      },
      openMcp: () => {
        throw new Error('cannot open MCP');
      }
    });
    const open = (id: number, sessionId: string, mcpServers: unknown[] = []) =>
      router.handle({ jsonrpc: '2.0', id, method: 'session/new', params: { sessionId, mcpServers } });
    const prompt = (id: number, sessionId: string) =>
      router.handle({ jsonrpc: '2.0', id, method: 'session/prompt', params: { sessionId, prompt: 'hi' } });

    await open(1, 'throws');
    await prompt(2, 'throws');
    expect(sent.at(-1)?.error).toEqual({ code: -32603, message: 'gemini: boom' });

    await open(3, 'mcp', [{ type: 'http', name: 'buzz', url: 'http://127.0.0.1:1/mcp', headers: [] }]);
    expect(sent.at(-1)?.error).toEqual({ code: -32603, message: 'cannot open MCP' });

    await open(4, 'busy');
    const running = prompt(5, 'busy');
    await prompt(6, 'busy');
    expect(sent.at(-1)?.error).toEqual({ code: -32600, message: 'Session busy already has an active prompt' });
    release();
    await running;
    expect(sent.at(-1)?.error).toEqual({ code: -32603, message: 'gemini: stopped' });
  });
});
