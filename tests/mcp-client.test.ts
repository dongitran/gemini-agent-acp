import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  McpClient,
  mcpToolToGeminiDeclaration,
  normalizeJsonSchemaForGemini,
  sanitizeSubprocessEnv,
  validateDeclarations
} from '../src/mcp-client.js';
import type { CountTokensResult, GeminiFunctionDeclaration } from '../src/types.js';

const MOCK_MCP = fileURLToPath(new URL('./fixtures/mock-mcp-server.mjs', import.meta.url));
const GATE_SCHEMAS = JSON.parse(
  fs.readFileSync(fileURLToPath(new URL('./fixtures/gate-schemas.json', import.meta.url)), 'utf8')
) as Array<{ name: string; inputSchema: Record<string, unknown> }>;

const tempDirs: string[] = [];

function makeLogPath(name: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gemini-mcp-test-'));
  tempDirs.push(dir);
  return path.join(dir, name);
}

function readLines(file: string): string[] {
  return fs.existsSync(file) ? fs.readFileSync(file, 'utf8').split('\n').filter(Boolean) : [];
}

const loopTurn = (): Promise<void> => new Promise((resolve) => setImmediate(resolve));

async function waitForReal(condition: () => boolean, timeoutMs: number, what: string): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!condition()) {
    if (Date.now() > deadline) {
      throw new Error(`timed out waiting for ${what}`);
    }
    await loopTurn();
  }
}

async function withEnv(vars: Record<string, string | undefined>, fn: () => Promise<void>): Promise<void> {
  const saved = Object.fromEntries(Object.keys(vars).map((key) => [key, process.env[key]]));
  for (const [key, value] of Object.entries(vars)) {
    if (value === undefined) {
      delete process.env[key];
    } else {
      process.env[key] = value;
    }
  }
  try {
    await fn();
  } finally {
    for (const [key, value] of Object.entries(saved)) {
      if (value === undefined) {
        delete process.env[key];
      } else {
        process.env[key] = value;
      }
    }
  }
}

function decl(name: string): GeminiFunctionDeclaration {
  return {
    name,
    description: `desc ${name}`,
    parametersJsonSchema: { type: 'object', properties: {} }
  };
}

afterEach(() => {
  vi.useRealTimers();
  for (const dir of tempDirs.splice(0)) {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe('sanitizeSubprocessEnv', () => {
  it('strips model/secret keys and preserves workspace & Nostr credentials', () => {
    const clean = sanitizeSubprocessEnv({
      PATH: '/usr/bin',
      GEMINI_API_KEY: 'secret-gemini',
      GEMINI_MODEL: 'gemini-3.8-flash',
      GOOGLE_API_KEY: 'secret-google',
      DEEPSEEK_API_KEY: 'secret-ds',
      OPENAI_API_KEY: 'secret-oa',
      ANTHROPIC_API_KEY: 'secret-ant',
      CUSTOM_ADMIN_TOKEN: 'admin-val',
      USER_NSEC: 'nsec1abc',
      IDENTITY__AGENT: 'id-secret',
      WEBHOOK_SECRET: 'hook-secret',
      BUZZ_PRIVATE_KEY: 'buzz-priv',
      BUZZ_AUTH_TAG: 'buzz-tag',
      GITLAB_TOKEN: 'glpat-123',
      USER_TOKEN: 'user-tok',
      AUTH_TAG: 'auth-tag',
      CLIENT_AUTH_KEY: 'client-key'
    });

    expect(clean.GEMINI_API_KEY).toBeUndefined();
    expect(clean.GEMINI_MODEL).toBeUndefined();
    expect(clean.GOOGLE_API_KEY).toBeUndefined();
    expect(clean.DEEPSEEK_API_KEY).toBeUndefined();
    expect(clean.OPENAI_API_KEY).toBeUndefined();
    expect(clean.ANTHROPIC_API_KEY).toBeUndefined();
    expect(clean.CUSTOM_ADMIN_TOKEN).toBeUndefined();
    expect(clean.USER_NSEC).toBeUndefined();
    expect(clean.IDENTITY__AGENT).toBeUndefined();
    expect(clean.WEBHOOK_SECRET).toBeUndefined();

    expect(clean.PATH).toBe('/usr/bin');
    expect(clean.BUZZ_PRIVATE_KEY).toBe('buzz-priv');
    expect(clean.BUZZ_AUTH_TAG).toBe('buzz-tag');
    expect(clean.GITLAB_TOKEN).toBe('glpat-123');
    expect(clean.USER_TOKEN).toBe('user-tok');
    expect(clean.AUTH_TAG).toBe('auth-tag');
    expect(clean.CLIENT_AUTH_KEY).toBe('client-key');
  });
});

describe('normalizeJsonSchemaForGemini', () => {
  it('normalizes Draft-04 bounds and dangling required', () => {
    expect(
      normalizeJsonSchemaForGemini({
        type: 'object',
        properties: { n: { type: 'integer', minimum: 1, exclusiveMinimum: true } },
        required: ['n', 'dangling']
      })
    ).toEqual({
      type: 'object',
      properties: { n: { type: 'integer', exclusiveMinimum: 1 } },
      required: ['n']
    });

    expect(
      normalizeJsonSchemaForGemini({
        type: 'object',
        properties: {
          limit: { type: 'number', maximum: 10, exclusiveMaximum: true },
          inclusive: { type: 'number', minimum: 0, exclusiveMinimum: false },
          required: { type: 'boolean' }
        },
        required: ['missing_only']
      })
    ).toEqual({
      type: 'object',
      properties: {
        limit: { type: 'number', exclusiveMaximum: 10 },
        inclusive: { type: 'number', minimum: 0 },
        required: { type: 'boolean' }
      }
    });
  });

  it('preserves $defs/$ref, anyOf with null, additionalProperties, and all gate schemas unchanged', () => {
    const complex = {
      $schema: 'https://json-schema.org/draft/2020-12/schema',
      type: 'object',
      additionalProperties: false,
      $defs: {
        node: {
          type: 'object',
          properties: {
            label: { anyOf: [{ type: 'string' }, { type: 'null' }] },
            child: { $ref: '#/$defs/node' }
          },
          required: ['label']
        }
      },
      properties: {
        root: { $ref: '#/$defs/node' }
      },
      required: ['root']
    };
    expect(normalizeJsonSchemaForGemini(complex)).toEqual(complex);

    expect(GATE_SCHEMAS.length).toBeGreaterThanOrEqual(20);
    for (const tool of GATE_SCHEMAS) {
      expect(normalizeJsonSchemaForGemini(tool.inputSchema)).toEqual(tool.inputSchema);
      expect(mcpToolToGeminiDeclaration(tool).parametersJsonSchema).toEqual(tool.inputSchema);
    }
  });
});

describe('validateDeclarations', () => {
  it('checks declarations in one batch, bisects on 400 to drop only bad tools, and keeps all on transient errors [M4]', async () => {
    const seen: string[][] = [];
    const check = async (batch: readonly GeminiFunctionDeclaration[]): Promise<CountTokensResult> => {
      seen.push(batch.map((d) => d.name));
      return batch.some((d) => d.name === 'bad')
        ? { ok: false, kind: 'invalid_schema', status: 400, message: 'value at properties.n.exclusiveMinimum must be a number' }
        : { ok: true };
    };
    const r = await validateDeclarations([decl('g1'), decl('bad'), decl('g2'), decl('g3')], check);
    expect(seen[0]).toEqual(['g1', 'bad', 'g2', 'g3']);
    expect(r.kept.map((d) => d.name)).toEqual(['g1', 'g2', 'g3']);
    expect(r.dropped).toEqual([{ name: 'bad', message: expect.stringContaining('exclusiveMinimum') }]);

    expect(await validateDeclarations([decl('g1'), decl('g2')], async () => ({ ok: true }))).toMatchObject({
      kept: [decl('g1'), decl('g2')],
      dropped: []
    });
    expect(
      (
        await validateDeclarations([decl('g1'), decl('g2')], async () => ({
          ok: false,
          kind: 'transient',
          status: 503,
          message: 'UNAVAILABLE'
        }))
      ).kept.map((d) => d.name)
    ).toEqual(['g1', 'g2']);
  });

  it('isolates multiple bad declarations and stops on auth error without dropping tools', async () => {
    const checkMulti = async (batch: readonly GeminiFunctionDeclaration[]): Promise<CountTokensResult> => {
      const bad = batch.find((d) => d.name.startsWith('bad_'));
      return bad
        ? { ok: false, kind: 'invalid_schema', status: 400, message: `bad schema in ${bad.name}` }
        : { ok: true };
    };
    const multi = await validateDeclarations(
      [decl('ok1'), decl('bad_a'), decl('ok2'), decl('bad_b'), decl('ok3')],
      checkMulti
    );
    expect(multi.kept.map((d) => d.name)).toEqual(['ok1', 'ok2', 'ok3']);
    expect(multi.dropped.map((d) => d.name)).toEqual(['bad_a', 'bad_b']);

    const authRes = await validateDeclarations([decl('ok1'), decl('ok2')], async () => ({
      ok: false,
      kind: 'auth',
      status: 400,
      message: 'API_KEY_INVALID'
    }));
    expect(authRes.authError).toBe('API_KEY_INVALID');
    expect(authRes.kept.map((d) => d.name)).toEqual(['ok1', 'ok2']);
    expect(authRes.dropped).toEqual([]);
  });
});

describe('McpClient', () => {
  it('sets isError solely from the MCP flag, never from the text wording', async () => {
    await withEnv({ MOCK_MCP_EXTRA_TOOLS: 'meeting_join' }, async () => {
      const client = new McpClient(MOCK_MCP, [], { toolTimeoutMs: 5000 });
      try {
        await client.init();
        const textWithErrorWord = await client.callTool('error_word_ok', {});
        expect(textWithErrorWord.isError).toBe(false);
        expect(textWithErrorWord.text).toContain('error');

        const parsedJson = await client.callTool('meeting_wait', {});
        expect(parsedJson.isError).toBe(false);
        expect(parsedJson.json).toEqual({
          event: 'addressed',
          addressed: [{ text: 'Chao cau nho!', speaker: 'Elio' }]
        });

        const mcpFlaggedErr = await client.callTool('meeting_join', {});
        expect(mcpFlaggedErr.isError).toBe(true);
        expect(mcpFlaggedErr.text).toContain('MCP error 400');
      } finally {
        await client.close();
      }
    });
  });

  it('caches declaration validation per distinct tools/list answer and notifies on dropped tools', async () => {
    const toolsJson = JSON.stringify([
      { name: 'good_tool', description: 'ok', inputSchema: { type: 'object', properties: {} } },
      { name: 'broken_tool', description: 'bad', inputSchema: { type: 'object', properties: {} } }
    ]);
    const listLog = makeLogPath('list.log');
    await withEnv({ MOCK_MCP_TOOLS_JSON: toolsJson, MOCK_MCP_LIST_LOG: listLog }, async () => {
      const batches: string[][] = [];
      const dropped: Array<[string, string]> = [];
      const client = new McpClient(MOCK_MCP, [], {
        toolTimeoutMs: 5000,
        checkDeclarations: async (batch) => {
          batches.push(batch.map((d) => d.name));
          return batch.some((d) => d.name === 'broken_tool')
            ? { ok: false, kind: 'invalid_schema', status: 400, message: 'broken ref' }
            : { ok: true };
        },
        onDropped: (name, message) => dropped.push([name, message])
      });
      try {
        const first = await client.getDeclarations();
        const callsAfterFirst = batches.length;
        const second = await client.getDeclarations();
        expect(first.map((d) => d.name)).toEqual(['good_tool']);
        expect(second.map((d) => d.name)).toEqual(['good_tool']);
        expect(batches[0]).toEqual(['good_tool', 'broken_tool']);
        // Second getDeclarations got the same tools/list answer and must not re-run countTokens.
        expect(callsAfterFirst).toBeGreaterThanOrEqual(2);
        expect(batches.length).toBe(callsAfterFirst);
        expect(dropped).toEqual([['broken_tool', 'broken ref']]);
      } finally {
        await client.close();
      }
    });
  });

  it('lets a 180s tool timeout run past the SDK 60s default and cancels on the server at 180s', async () => {
    const calls = makeLogPath('calls.log');
    const cancels = makeLogPath('cancels.log');
    await withEnv(
      {
        MOCK_MCP_EXTRA_TOOLS: 'meeting_join',
        MOCK_MCP_SLOW_TOOLS: 'meeting_join:5000',
        MOCK_MCP_CALL_LOG: calls,
        MOCK_MCP_CANCEL_LOG: cancels
      },
      async () => {
        const client = new McpClient(MOCK_MCP, [], { toolTimeoutMs: 180_000 });
        try {
          await client.init();
          vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
          let settled = false;
          const call = client.callTool('meeting_join', {}).finally(() => {
            settled = true;
          });
          await waitForReal(() => readLines(calls).length === 1, 5000, 'server to start call');

          vi.advanceTimersByTime(60_001);
          for (let i = 0; i < 50; i += 1) {
            await loopTurn();
          }
          expect(settled).toBe(false);

          vi.advanceTimersByTime(120_000);
          const result = await call;
          expect(result.isError).toBe(true);
          expect(result.text).toMatch(/timed out after 180000ms/);
          await waitForReal(() => readLines(cancels).length === 1, 5000, 'server cancel notification');
        } finally {
          vi.useRealTimers();
          await client.close();
        }
      }
    );
  });

  it('cancels a call exceeding short toolTimeoutMs on the server right away and also on turn abort', async () => {
    const cancelsTimeout = makeLogPath('cancels-timeout.log');
    await withEnv(
      { MOCK_MCP_SLOW_TOOLS: 'meeting_wait:3000', MOCK_MCP_CANCEL_LOG: cancelsTimeout },
      async () => {
        const client = new McpClient(MOCK_MCP, [], { toolTimeoutMs: 300 });
        try {
          await client.init();
          const started = Date.now();
          const res = await client.callTool('meeting_wait', {});
          expect(Date.now() - started).toBeLessThan(2000);
          expect(res.isError).toBe(true);
          expect(res.text).toMatch(/timed out after 300ms/);
          await waitForReal(() => readLines(cancelsTimeout).includes('meeting_wait'), 2000, 'server cancel');
        } finally {
          await client.close();
        }
      }
    );

    const cancelsAbort = makeLogPath('cancels-abort.log');
    await withEnv(
      { MOCK_MCP_SLOW_TOOLS: 'thread_read:200,meeting_wait:4000', MOCK_MCP_CANCEL_LOG: cancelsAbort },
      async () => {
        const client = new McpClient(MOCK_MCP, [], { toolTimeoutMs: 5000 });
        try {
          const okRes = await client.callTool('thread_read', {});
          expect(okRes.isError).toBe(false);
          expect(okRes.text).toMatch(/^Thread:/);

          const turn = new AbortController();
          const call = client.callTool('meeting_wait', {}, turn.signal);
          await new Promise((resolve) => setTimeout(resolve, 150));
          const started = Date.now();
          turn.abort();
          const cancelled = await call;
          expect(Date.now() - started).toBeLessThan(500);
          expect(cancelled.isError).toBe(true);
          expect(cancelled.text).toMatch(/cancelled/i);
          await waitForReal(() => readLines(cancelsAbort).includes('meeting_wait'), 2000, 'abort cancel');
          expect(readLines(cancelsAbort)).toEqual(['meeting_wait']);
        } finally {
          await client.close();
        }
      }
    );
  });

  it('guards onclose so a stale transport closing never tears down the current transport', async () => {
    const client = new McpClient(MOCK_MCP, [], { toolTimeoutMs: 5000 });
    try {
      await client.init();
      const firstTransport = client.transport;
      expect(firstTransport).not.toBeNull();
      expect(client.isConnected).toBe(true);

      await client.close();
      await client.init();
      const secondTransport = client.transport;
      expect(secondTransport).not.toBeNull();
      expect(secondTransport).not.toBe(firstTransport);

      // Firing onclose on the old transport must leave the active connection intact.
      firstTransport?.onclose?.();
      expect(client.isConnected).toBe(true);
      expect(client.transport).toBe(secondTransport);
      expect(client.client).not.toBeNull();

      // Firing onclose on the active transport clears state so the next call reconnects cleanly.
      secondTransport?.onclose?.();
      expect(client.isConnected).toBe(false);
      expect(client.transport).toBeNull();
      const res = await client.callTool('thread_read', {});
      expect(res.isError).toBe(false);
      expect(res.text).toMatch(/^Thread:/);
    } finally {
      await client.close();
    }
  });

  it('warns and retries countTokens validation on subsequent calls after a transient error', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gemini-mcp-transient-'));
    tempDirs.push(dir);
    const toolsJson = JSON.stringify([
      { name: 'ok_tool', description: 'ok', inputSchema: { type: 'object', properties: {} } },
      { name: 'bad_tool', description: 'bad', inputSchema: { type: 'object', properties: {} } }
    ]);
    let calls = 0;
    const stderrSpy = vi.spyOn(process.stderr, 'write').mockImplementation(() => true);

    await withEnv({ MOCK_MCP_TOOLS_JSON: toolsJson }, async () => {
      const client = new McpClient(MOCK_MCP, [], {
        toolTimeoutMs: 5000,
        checkDeclarations: async (batch) => {
          calls += 1;
          if (calls === 1) {
            return { ok: false, kind: 'transient', status: 503, message: 'Service Unavailable' };
          }
          return batch.some((d) => d.name === 'bad_tool')
            ? { ok: false, kind: 'invalid_schema', status: 400, message: 'bad bad_tool' }
            : { ok: true };
        }
      });
      try {
        await client.init();
        const first = await client.getDeclarations();
        expect(first.map((d) => d.name)).toEqual(['ok_tool', 'bad_tool']);
        const warned = stderrSpy.mock.calls.some(([chunk]) => String(chunk).includes('transient'));
        expect(warned).toBe(true);

        const second = await client.getDeclarations();
        expect(calls).toBeGreaterThan(1);
        expect(second.map((d) => d.name)).toEqual(['ok_tool']);
      } finally {
        stderrSpy.mockRestore();
        await client.close();
      }
    });
  });
});
