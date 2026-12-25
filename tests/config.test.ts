import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  DEFAULT_FIRST_EVENT_TIMEOUT_MS,
  DEFAULT_ITERATION_LIMIT,
  DEFAULT_MAX_RETRIES,
  DEFAULT_MODEL,
  DEFAULT_REPLY_NUDGES,
  DEFAULT_REQUEST_TIMEOUT_MS,
  DEFAULT_TOOL_TIMEOUT_MS,
  DEFAULT_WRAPUP_ITERATIONS,
  MAX_TIMER_MS,
  PRESERVED_GEMINI_CONFIG,
  purgeGeminiSecrets,
  resolveApiKey,
  resolveApiVersion,
  resolveAvailableModels,
  resolveFallbackModel,
  resolveFirstEventTimeoutMs,
  resolveIterationLimit,
  resolveLookupTools,
  resolveMaxHistoryTurns,
  resolveMaxRetries,
  resolveMcpServerConfig,
  resolveModel,
  resolveReplyNudges,
  resolveRequestTimeoutMs,
  resolveSafetySettings,
  resolveStore,
  resolveTemperature,
  resolveThinking,
  resolveToolTimeoutMs,
  resolveWrapupIterations,
} from '../src/config.js';

const tempDirs: string[] = [];

function writeSecrets(entries: Record<string, string>): string {
  const dir = mkdtempSync(join(tmpdir(), 'gemini-secrets-'));
  tempDirs.push(dir);
  const file = join(dir, 'env');
  const content = Object.entries(entries)
    .map(([k, v]) => `${k}=${Buffer.from(v, 'utf8').toString('base64')}`)
    .join('\n');
  writeFileSync(file, `${content}\n`, 'utf8');
  return file;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) {
      rmSync(dir, { recursive: true, force: true });
    }
  }
});

describe('API key & secret purge', () => {
  it('takes the key from GEMINI_API_KEY or GOOGLE_API_KEY only, never from another secret [B2]', () => {
    const others = writeSecrets({
      BUZZ_PRIVATE_KEY: 'nsec1abc',
      GITLAB_TOKEN: 'glpat-abc',
      MEETING_GATE_TOKEN: 't',
      API_KEY: 'k',
      GEMINI_API_KEY_ELIO: 'should-not-pick',
      GEMINI_MODEL: 'gemini-3.8-flash',
    });
    expect(resolveApiKey({}, others).key).toBeNull();
    expect(resolveApiKey({}, writeSecrets({ GOOGLE_API_KEY: 'AQ.abc' }))).toMatchObject({
      key: 'AQ.abc',
      source: 'file:GOOGLE_API_KEY',
    });
    expect(resolveApiKey({}, writeSecrets({ GOOGLE_API_KEY: 'AQ.o', GEMINI_API_KEY: 'AQ.g' }))).toMatchObject({
      key: 'AQ.g',
      source: 'file:GEMINI_API_KEY',
    });
    expect(resolveApiKey({ GEMINI_API_KEY: 'g', GOOGLE_API_KEY: 'o' }, others)).toMatchObject({
      key: 'g',
      source: 'GEMINI_API_KEY',
    });
    expect(resolveApiKey({ GOOGLE_API_KEY: 'o' }, others)).toMatchObject({
      key: 'o',
      source: 'GOOGLE_API_KEY',
    });
  });

  it('registers every non-preserved GEMINI_/GOOGLE_ value and purges it, keeping the settings', () => {
    const env: Record<string, string | undefined> = {
      GEMINI_API_KEY: 'g',
      GEMINI_EXTRA_TOKEN: 'x',
      GOOGLE_CLOUD_KEY: 'y',
      GEMINI_MODEL: 'gemini-4-hydrogen',
      PATH: '/usr/bin',
    };
    expect(resolveApiKey(env, '/nonexistent').secrets.sort()).toEqual(['g', 'x', 'y']);
    purgeGeminiSecrets(env);
    expect(env).toEqual({ GEMINI_MODEL: 'gemini-4-hydrogen', PATH: '/usr/bin' });
  });

  it('emits only a bounded error code when secretsPath cannot be read', () => {
    const dir = mkdtempSync(join(tmpdir(), 'gemini-acp-secret-dir-'));
    tempDirs.push(dir);
    const unreadable = join(dir, 'subdir');
    mkdirSync(unreadable);

    const res = resolveApiKey({}, unreadable);
    expect(res.key).toBeNull();
    expect(res.source).toBeNull();
    expect(res.warnings).toEqual([`Could not read ${unreadable} (EISDIR)`]);
  });

  it('preserves exactly the documented GEMINI_* configuration names', () => {
    expect([...PRESERVED_GEMINI_CONFIG].sort()).toEqual(
      [
        'GEMINI_ACCOUNT',
        'GEMINI_API_VERSION',
        'GEMINI_AVAILABLE_MODELS',
        'GEMINI_BASE_URL',
        'GEMINI_FALLBACK_MODEL',
        'GEMINI_FALLBACK_THINKING_LEVEL',
        'GEMINI_FIRST_EVENT_TIMEOUT_MS',
        'GEMINI_INCLUDE_THOUGHTS',
        'GEMINI_MAX_HISTORY_TURNS',
        'GEMINI_MAX_RETRIES',
        'GEMINI_MODEL',
        'GEMINI_REQUEST_TIMEOUT_MS',
        'GEMINI_SAFETY_THRESHOLD',
        'GEMINI_STORE',
        'GEMINI_TEMPERATURE',
        'GEMINI_THINKING_BUDGET',
        'GEMINI_THINKING_LEVEL',
      ].sort(),
    );
  });
});

describe('thinking & model settings', () => {
  it('sends no thinkingConfig unless one is configured, per model [M2]', () => {
    expect(resolveThinking({})).toMatchObject({ primary: null, fallback: null, warnings: [] });
    expect(resolveThinking({ GEMINI_THINKING_LEVEL: 'low', GEMINI_FALLBACK_THINKING_LEVEL: 'HIGH' })).toMatchObject({
      primary: { thinkingLevel: 'LOW' },
      fallback: { thinkingLevel: 'HIGH' },
      warnings: [],
    });
    expect(resolveThinking({ GEMINI_THINKING_LEVEL: 'LOW', GEMINI_THINKING_BUDGET: '0' }).warnings.join()).toMatch(
      /budget.*ignored/i,
    );
    expect(resolveThinking({ GEMINI_THINKING_BUDGET: '1024' }).warnings.join()).toMatch(/Gemini 3/);
    expect(resolveThinking({ GEMINI_THINKING_BUDGET: '-1' })).toMatchObject({
      primary: { thinkingBudget: -1 },
    });
    expect(resolveThinking({ GEMINI_INCLUDE_THOUGHTS: 'true' })).toMatchObject({
      primary: { includeThoughts: true },
      fallback: { includeThoughts: true },
    });
    expect(resolveThinking({ GEMINI_THINKING_LEVEL: 'bogus' })).toMatchObject({
      primary: null,
      warnings: [expect.stringMatching(/GEMINI_THINKING_LEVEL/)],
    });
  });

  it('defaults and strips leading models/ with warning', () => {
    expect(DEFAULT_MODEL).toBe('gemini-3.8-flash');
    expect(resolveModel({})).toEqual({ model: 'gemini-3.8-flash', warnings: [] });
    expect(resolveModel({ GEMINI_MODEL: 'models/gemini-4-hydrogen' })).toMatchObject({
      model: 'gemini-4-hydrogen',
      warnings: [expect.stringMatching(/models\//)],
    });
    expect(resolveModel({ GEMINI_MODEL: '../bad' })).toMatchObject({
      model: 'gemini-3.8-flash',
      warnings: [expect.stringMatching(/GEMINI_MODEL/)],
    });
    expect(resolveFallbackModel({}, 'gemini-3.8-flash')).toEqual({ model: null, warnings: [] });
    expect(resolveFallbackModel({ GEMINI_FALLBACK_MODEL: 'gemini-3.8-flash' }, 'gemini-3.8-flash')).toMatchObject({
      model: null,
      warnings: [expect.stringMatching(/GEMINI_FALLBACK_MODEL/)],
    });
    expect(resolveAvailableModels({}, 'gemini-3.8-flash', 'gemini-4-argon')).toEqual([
      'gemini-4-hydrogen',
      'gemini-3.8-flash',
      'gemini-3.5-flash-lite',
      'gemini-4-argon',
    ]);
    expect(resolveApiVersion({})).toEqual({ apiVersion: 'v1beta', warnings: [] });
    expect(resolveApiVersion({ GEMINI_API_VERSION: 'v1/../x' })).toMatchObject({
      apiVersion: 'v1beta',
      warnings: [expect.stringMatching(/GEMINI_API_VERSION/)],
    });
  });

  it('defaults for temperature, safety, store, and lookup tools', () => {
    expect(resolveTemperature({})).toEqual({ warnings: [] });
    expect(resolveTemperature({ GEMINI_TEMPERATURE: '' })).toEqual({ warnings: [] });
    for (const bad of ['1.0abc', 'Infinity', '-0.1', '2.1']) {
      const resolved = resolveTemperature({ GEMINI_TEMPERATURE: bad });
      expect(resolved.temperature).toBeUndefined();
      expect(resolved.warnings).toEqual([expect.stringMatching(/GEMINI_TEMPERATURE.*not sending temperature/)]);
    }
    expect(resolveTemperature({ GEMINI_TEMPERATURE: '0.25' })).toEqual({ temperature: 0.25, warnings: [] });
    expect(resolveTemperature({ GEMINI_TEMPERATURE: '0' })).toEqual({ temperature: 0, warnings: [] });
    expect(resolveSafetySettings({ GEMINI_SAFETY_THRESHOLD: 'BLOCK_ONLY_HIGH' }).settings).toHaveLength(5);
    const badSafety = resolveSafetySettings({ GEMINI_SAFETY_THRESHOLD: 'INVALID' });
    expect(badSafety.settings).toBeUndefined();
    expect(badSafety.warnings).toEqual([expect.stringMatching(/GEMINI_SAFETY_THRESHOLD/)]);
    expect(resolveStore({})).toEqual({ warnings: [] });
    expect(resolveStore({ GEMINI_STORE: 'false' })).toEqual({ store: false, warnings: [] });
    const badStore = resolveStore({ GEMINI_STORE: 'maybe' });
    expect(badStore.store).toBeUndefined();
    expect(badStore.warnings).toEqual([expect.stringMatching(/GEMINI_STORE/)]);
    expect([...resolveLookupTools({})]).toEqual(['knowledge_search', 'knowledge_show', 'knowledge_evidence']);
    expect([...resolveLookupTools({ ACP_LOOKUP_TOOLS: ' a , b , ' })]).toEqual(['a', 'b']);
  });
});

describe('loop, timeout, history & mcp settings', () => {
  it('validates timeouts, retries, wrapup, nudges, and MAX_TIMER_MS bounds', () => {
    expect(MAX_TIMER_MS).toBe(2_147_483_647);
    expect(resolveRequestTimeoutMs({})).toEqual({ timeoutMs: DEFAULT_REQUEST_TIMEOUT_MS, warnings: [] });
    expect(resolveRequestTimeoutMs({ GEMINI_REQUEST_TIMEOUT_MS: String(MAX_TIMER_MS + 1) })).toMatchObject({
      timeoutMs: DEFAULT_REQUEST_TIMEOUT_MS,
      warnings: [expect.stringMatching(/GEMINI_REQUEST_TIMEOUT_MS/)],
    });
    expect(resolveFirstEventTimeoutMs({})).toEqual({ timeoutMs: DEFAULT_FIRST_EVENT_TIMEOUT_MS, warnings: [] });
    expect(resolveToolTimeoutMs({})).toEqual({ timeoutMs: DEFAULT_TOOL_TIMEOUT_MS, warnings: [] });
    expect(resolveMaxRetries({})).toEqual({ retries: DEFAULT_MAX_RETRIES, warnings: [] });
    expect(resolveMaxRetries({ GEMINI_MAX_RETRIES: '6' })).toMatchObject({
      retries: DEFAULT_MAX_RETRIES,
      warnings: [expect.stringMatching(/GEMINI_MAX_RETRIES/)],
    });
    expect(resolveWrapupIterations({})).toEqual({ iterations: DEFAULT_WRAPUP_ITERATIONS, warnings: [] });
    expect(resolveReplyNudges({})).toEqual({ nudges: DEFAULT_REPLY_NUDGES, warnings: [] });
  });

  it('resolveMaxHistoryTurns rejects 1, 0, and non-integers', () => {
    expect(resolveMaxHistoryTurns({})).toEqual({ maxUnits: null, warnings: [] });
    for (const bad of ['1', '0', '-2', 'abc']) {
      expect(resolveMaxHistoryTurns({ GEMINI_MAX_HISTORY_TURNS: bad })).toMatchObject({
        maxUnits: null,
        warnings: [expect.stringMatching(/GEMINI_MAX_HISTORY_TURNS/)],
      });
    }
    expect(resolveMaxHistoryTurns({ GEMINI_MAX_HISTORY_TURNS: '40' })).toEqual({ maxUnits: 40, warnings: [] });
  });

  it('resolveIterationLimit gives 25 for coder/builder else 15 unless overridden', () => {
    expect(DEFAULT_ITERATION_LIMIT).toBe(15);
    expect(resolveIterationLimit({}, 'gemini-3.8-flash')).toEqual({ limit: 15, source: 'default', warnings: [] });
    expect(resolveIterationLimit({ AGENT_ROLE: 'coder' }, 'gemini-3.8-flash')).toMatchObject({
      limit: 25,
      source: 'default',
    });
    expect(resolveIterationLimit({ AGENT_ROLE: 'builder' }, 'gemini-3.8-flash')).toMatchObject({
      limit: 25,
      source: 'default',
    });
    expect(resolveIterationLimit({ ACP_MAX_ITERATIONS: '10000' }, 'gemini-3.8-flash')).toEqual({
      limit: 10000,
      source: 'ACP_MAX_ITERATIONS',
      warnings: [],
    });
  });

  it('resolveMcpServerConfig parses JSON array and falls back to splitting with a warning', () => {
    expect(resolveMcpServerConfig({})).toEqual({ command: 'buzz-dev-mcp', args: [], warnings: [] });
    expect(resolveMcpServerConfig({ BUZZ_ACP_MCP_COMMAND: 'my-mcp', ACP_MCP_ARGS: '["--flag","val"]' })).toEqual({
      command: 'my-mcp',
      args: ['--flag', 'val'],
      warnings: [],
    });
    expect(resolveMcpServerConfig({ ACP_MCP_ARGS: '--foo bar' })).toMatchObject({
      command: 'buzz-dev-mcp',
      args: ['--foo', 'bar'],
      warnings: [expect.stringMatching(/ACP_MCP_ARGS/)],
    });
  });
});
