/**
 * config.ts — Pure, side-effect-free resolution of adapter settings and allow-listed API keys.
 *
 * Invalid non-endpoint settings fall back to documented defaults with a warning naming the offending variable.
 * GEMINI_BASE_URL is the exception: non-https non-loopback URLs have no fallback and refuse model calls before connecting.
 */
import { existsSync, readFileSync } from 'node:fs';
import type { GeminiThinkingConfig, SafetySetting, ThinkingLevel } from './types.js';

export type Env = Readonly<Record<string, string | undefined>>;

/** Documented GEMINI_* configuration variables preserved across secret purge. */
export const PRESERVED_GEMINI_CONFIG: ReadonlySet<string> = new Set([
  'GEMINI_BASE_URL',
  'GEMINI_API_VERSION',
  'GEMINI_MODEL',
  'GEMINI_FALLBACK_MODEL',
  'GEMINI_AVAILABLE_MODELS',
  'GEMINI_TEMPERATURE',
  'GEMINI_THINKING_LEVEL',
  'GEMINI_FALLBACK_THINKING_LEVEL',
  'GEMINI_THINKING_BUDGET',
  'GEMINI_INCLUDE_THOUGHTS',
  'GEMINI_SAFETY_THRESHOLD',
  'GEMINI_STORE',
  'GEMINI_REQUEST_TIMEOUT_MS',
  'GEMINI_FIRST_EVENT_TIMEOUT_MS',
  'GEMINI_MAX_RETRIES',
  'GEMINI_MAX_HISTORY_TURNS',
  'GEMINI_ACCOUNT',
]);

// ============================================================================
// Secrets & API key resolution
// ============================================================================

const ALLOWED_KEY_NAMES = ['GEMINI_API_KEY', 'GOOGLE_API_KEY'] as const;

export interface ApiKeyResolution {
  key: string | null;
  source: string | null;
  secrets: string[];
  warnings: string[];
}

function extractReadErrorCode(err: unknown): string {
  if (err && typeof err === 'object' && 'code' in err) {
    const code = (err as { code?: unknown }).code;
    if (typeof code === 'string' && /^[A-Za-z0-9_.-]{1,64}$/.test(code)) {
      return code;
    }
  }
  return err instanceof Error && err.name ? err.name : 'read_error';
}

/**
 * Resolves the Gemini API key strictly from `GEMINI_API_KEY` or `GOOGLE_API_KEY` (env first, else `/run/agent-secrets/env`),
 * never falling back to unrelated secrets, while collecting every non-preserved `GEMINI_*` / `GOOGLE_*` env value for redaction.
 */
export function resolveApiKey(env: Env, secretsPath = '/run/agent-secrets/env'): ApiKeyResolution {
  const warnings: string[] = [];
  const collectedSecrets = new Set<string>();

  for (const [k, v] of Object.entries(env)) {
    if (/^(?:GEMINI|GOOGLE)_/i.test(k) && !PRESERVED_GEMINI_CONFIG.has(k) && v && v.trim() !== '') {
      collectedSecrets.add(v.trim());
    }
  }

  let key: string | null = null;
  let source: string | null = null;

  for (const name of ALLOWED_KEY_NAMES) {
    const raw = (env[name] ?? '').trim();
    if (raw !== '') {
      key = raw;
      source = name;
      collectedSecrets.add(raw);
      break;
    }
  }

  if (key === null && existsSync(secretsPath)) {
    let rawFile: string | null = null;
    try {
      rawFile = readFileSync(secretsPath, 'utf8');
    } catch (err: unknown) {
      warnings.push(`Could not read ${secretsPath} (${extractReadErrorCode(err)})`);
    }
    if (rawFile !== null) {
      const fileEntries = new Map<string, string>();
      for (const line of rawFile.split('\n')) {
        const trimmed = line.trim();
        if (!trimmed || trimmed.startsWith('#')) {
          continue;
        }
        const eqIdx = trimmed.indexOf('=');
        if (eqIdx <= 0) {
          continue;
        }
        const k = trimmed.slice(0, eqIdx).trim();
        const encoded = trimmed.slice(eqIdx + 1).trim();
        if (!ALLOWED_KEY_NAMES.includes(k as (typeof ALLOWED_KEY_NAMES)[number])) {
          continue;
        }
        const decoded = Buffer.from(encoded, 'base64').toString('utf8').trim();
        if (decoded !== '') {
          fileEntries.set(k, decoded);
        }
      }
      for (const name of ALLOWED_KEY_NAMES) {
        const val = fileEntries.get(name);
        if (val) {
          key = val;
          source = `file:${name}`;
          collectedSecrets.add(val);
          break;
        }
      }
    }
  }

  return {
    key,
    source,
    secrets: [...collectedSecrets],
    warnings,
  };
}

/**
 * A key is sent in an HTTP header as it is, so it has to be one run of visible ASCII: a space, a line break or any
 * other character means something else got into it.
 */
export function isWellFormedApiKey(key: string): boolean {
  return /^[\x21-\x7e]+$/.test(key);
}

/** Deletes all non-preserved `GEMINI_*` / `GOOGLE_*` environment variables in memory. */
export function purgeGeminiSecrets(env: Record<string, string | undefined>): void {
  for (const envKey of Object.keys(env)) {
    if (/^(?:GEMINI|GOOGLE)_/i.test(envKey) && !PRESERVED_GEMINI_CONFIG.has(envKey)) {
      delete env[envKey];
    }
  }
}

// ============================================================================
// Endpoint (ported from deepseek-agent-acp v0.8.0)
// ============================================================================

export const DEFAULT_BASE_URL = 'https://generativelanguage.googleapis.com';

export type BaseUrlResolution =
  | { baseUrl: string; error?: undefined; warnings: string[] }
  | { baseUrl: null; error: string; warnings: string[] };

function isLoopbackHost(hostname: string): boolean {
  return hostname === 'localhost' || hostname === '[::1]' || /^127(?:\.\d{1,3}){3}$/.test(hostname);
}

/** Resolves `GEMINI_BASE_URL`: accepts `https:` everywhere and plain `http:` only to loopback hosts. */
export function resolveBaseUrl(env: Env): BaseUrlResolution {
  const raw = (env.GEMINI_BASE_URL ?? '').trim();
  if (raw === '') {
    return { baseUrl: DEFAULT_BASE_URL, warnings: [] };
  }
  const baseUrl = raw.replace(/\/+$/, '');
  let url: URL;
  try {
    url = new URL(baseUrl);
  } catch {
    return {
      baseUrl: null,
      error: `Refusing GEMINI_BASE_URL: it is not an absolute URL such as ${DEFAULT_BASE_URL}.`,
      warnings: [],
    };
  }
  if (url.protocol !== 'https:' && url.protocol !== 'http:') {
    return {
      baseUrl: null,
      error: `Refusing GEMINI_BASE_URL: it is not an http(s) URL such as ${DEFAULT_BASE_URL}.`,
      warnings: [],
    };
  }
  if (url.protocol === 'http:' && !isLoopbackHost(url.hostname)) {
    return {
      baseUrl: null,
      error:
        `Refusing GEMINI_BASE_URL=${url.protocol}//${url.host}: the API key goes only over https, ` +
        'or over http to this machine (localhost, 127.0.0.0/8, [::1]).',
      warnings: [],
    };
  }
  return { baseUrl, warnings: [] };
}

// ============================================================================
// Models, API version, temperature, safety, store
// ============================================================================

export const DEFAULT_API_VERSION = 'v1beta';
const API_VERSION_RE = /^[A-Za-z0-9_-]{1,32}$/;

/** Resolves `GEMINI_API_VERSION` (default `v1beta`). */
export function resolveApiVersion(env: Env): { apiVersion: string; warnings: string[] } {
  const raw = (env.GEMINI_API_VERSION ?? '').trim();
  if (raw === '') {
    return { apiVersion: DEFAULT_API_VERSION, warnings: [] };
  }
  if (!API_VERSION_RE.test(raw)) {
    return {
      apiVersion: DEFAULT_API_VERSION,
      warnings: [`Ignoring GEMINI_API_VERSION="${raw}": expected ${API_VERSION_RE.source}; using ${DEFAULT_API_VERSION}.`],
    };
  }
  return { apiVersion: raw, warnings: [] };
}

export const DEFAULT_MODEL = 'gemini-3.8-flash';
const MODEL_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;

function normalizeModelInput(
  rawInput: string | undefined,
  varName: string,
): { model: string | null; warnings: string[] } {
  const raw = (rawInput ?? '').trim();
  if (raw === '') {
    return { model: null, warnings: [] };
  }
  const warnings: string[] = [];
  let candidate = raw;
  if (candidate.startsWith('models/')) {
    candidate = candidate.slice('models/'.length);
    warnings.push(`Stripped leading "models/" prefix from ${varName}="${raw}" -> "${candidate}".`);
  }
  if (!MODEL_ID_RE.test(candidate)) {
    warnings.push(`Ignoring ${varName}="${raw}": expected a valid Gemini model ID.`);
    return { model: null, warnings };
  }
  return { model: candidate, warnings };
}

/** Resolves `GEMINI_MODEL` (default `gemini-3.8-flash`). */
export function resolveModel(env: Env): { model: string; warnings: string[] } {
  const parsed = normalizeModelInput(env.GEMINI_MODEL, 'GEMINI_MODEL');
  if (parsed.model === null) {
    return { model: DEFAULT_MODEL, warnings: parsed.warnings };
  }
  return { model: parsed.model, warnings: parsed.warnings };
}

/** Resolves `GEMINI_FALLBACK_MODEL` (unset by default; ignored if equal to `primary`). */
export function resolveFallbackModel(env: Env, primary: string): { model: string | null; warnings: string[] } {
  const parsed = normalizeModelInput(env.GEMINI_FALLBACK_MODEL, 'GEMINI_FALLBACK_MODEL');
  if (parsed.model === null) {
    return { model: null, warnings: parsed.warnings };
  }
  if (parsed.model === primary) {
    return {
      model: null,
      warnings: [...parsed.warnings, `Ignoring GEMINI_FALLBACK_MODEL="${parsed.model}": matches primary model.`],
    };
  }
  return { model: parsed.model, warnings: parsed.warnings };
}

const DEFAULT_AVAILABLE_MODELS = ['gemini-4-hydrogen', 'gemini-3.8-flash', 'gemini-3.5-flash-lite'] as const;

/** Resolves the model catalog advertised in `session/new` (`GEMINI_AVAILABLE_MODELS` + primary + fallback). */
export function resolveAvailableModels(env: Env, primary: string, fallback: string | null): string[] {
  const raw = (env.GEMINI_AVAILABLE_MODELS ?? '').trim();
  const baseList =
    raw === ''
      ? [...DEFAULT_AVAILABLE_MODELS]
      : raw
          .split(',')
          .map((item) => normalizeModelInput(item, 'GEMINI_AVAILABLE_MODELS').model)
          .filter((item): item is string => item !== null);
  const unique = new Set<string>(baseList);
  unique.add(primary);
  if (fallback) {
    unique.add(fallback);
  }
  return [...unique];
}

const STRICT_NUMBER_RE = /^-?(?:\d+\.?\d*|\.\d+)$/;

/**
 * Resolves `GEMINI_TEMPERATURE` strictly within `[0, 2]`. There is no default: Google has deprecated the parameter,
 * so it is only sent when the user sets a valid value.
 */
export function resolveTemperature(env: Env): { temperature?: number; warnings: string[] } {
  const raw = (env.GEMINI_TEMPERATURE ?? '').trim();
  if (raw === '') {
    return { warnings: [] };
  }
  if (!STRICT_NUMBER_RE.test(raw)) {
    return {
      warnings: [`Ignoring GEMINI_TEMPERATURE="${raw}": expected a finite number in [0, 2]; not sending temperature.`],
    };
  }
  const value = Number(raw);
  if (!Number.isFinite(value) || value < 0 || value > 2) {
    return {
      warnings: [`Ignoring GEMINI_TEMPERATURE="${raw}": expected value in [0, 2]; not sending temperature.`],
    };
  }
  return { temperature: value, warnings: [] };
}

// ============================================================================
// Thinking configuration
// ============================================================================

const THINKING_LEVELS: readonly ThinkingLevel[] = ['MINIMAL', 'LOW', 'MEDIUM', 'HIGH', 'XHIGH'];

function parseThinkingLevel(rawInput: string | undefined, varName: string, warnings: string[]): ThinkingLevel | undefined {
  const raw = (rawInput ?? '').trim();
  if (raw === '') {
    return undefined;
  }
  const upper = raw.toUpperCase();
  if ((THINKING_LEVELS as readonly string[]).includes(upper)) {
    return upper as ThinkingLevel;
  }
  warnings.push(`Ignoring ${varName}="${raw}": expected one of ${THINKING_LEVELS.join('|')}.`);
  return undefined;
}

function parseThinkingBudget(rawInput: string | undefined, warnings: string[]): number | undefined {
  const raw = (rawInput ?? '').trim();
  if (raw === '') {
    return undefined;
  }
  if (!/^-?\d+$/.test(raw)) {
    warnings.push(`Ignoring GEMINI_THINKING_BUDGET="${raw}": expected integer >= -1.`);
    return undefined;
  }
  const value = Number(raw);
  if (!Number.isSafeInteger(value) || value < -1) {
    warnings.push(`Ignoring GEMINI_THINKING_BUDGET="${raw}": expected integer >= -1.`);
    return undefined;
  }
  return value;
}

function resolveBooleanFlag(env: Env, name: string, warnings: string[]): boolean | undefined {
  const raw = (env[name] ?? '').trim();
  if (raw === '') {
    return undefined;
  }
  const lower = raw.toLowerCase();
  if (lower === 'true') {
    return true;
  }
  if (lower === 'false') {
    return false;
  }
  warnings.push(`Ignoring ${name}="${raw}": expected "true" or "false".`);
  return undefined;
}

export interface ThinkingResolution {
  primary: GeminiThinkingConfig | null;
  fallback: GeminiThinkingConfig | null;
  includeThoughts: boolean;
  warnings: string[];
}

/**
 * Resolves `GEMINI_THINKING_LEVEL`, `GEMINI_FALLBACK_THINKING_LEVEL`, `GEMINI_THINKING_BUDGET`, and
 * `GEMINI_INCLUDE_THOUGHTS`. Returns `null` when nothing is configured so the model default applies.
 */
export function resolveThinking(env: Env): ThinkingResolution {
  const warnings: string[] = [];
  const primaryLevel = parseThinkingLevel(env.GEMINI_THINKING_LEVEL, 'GEMINI_THINKING_LEVEL', warnings);
  const fallbackLevel = parseThinkingLevel(
    env.GEMINI_FALLBACK_THINKING_LEVEL,
    'GEMINI_FALLBACK_THINKING_LEVEL',
    warnings,
  );
  let budget = parseThinkingBudget(env.GEMINI_THINKING_BUDGET, warnings);
  const includeThoughts = resolveBooleanFlag(env, 'GEMINI_INCLUDE_THOUGHTS', warnings) ?? false;

  if (budget !== undefined) {
    if (primaryLevel !== undefined) {
      warnings.push('GEMINI_THINKING_BUDGET is ignored because GEMINI_THINKING_LEVEL is set.');
      budget = undefined;
    } else {
      warnings.push('GEMINI_THINKING_BUDGET is set: Gemini 3+ models prefer GEMINI_THINKING_LEVEL.');
    }
  }

  const buildConfig = (level: ThinkingLevel | undefined, budgetVal: number | undefined): GeminiThinkingConfig | null => {
    const cfg: GeminiThinkingConfig = {};
    if (level !== undefined) {
      cfg.thinkingLevel = level;
    }
    if (budgetVal !== undefined) {
      cfg.thinkingBudget = budgetVal;
    }
    if (includeThoughts) {
      cfg.includeThoughts = true;
    }
    return Object.keys(cfg).length > 0 ? cfg : null;
  };

  return {
    primary: buildConfig(primaryLevel, budget),
    fallback: buildConfig(fallbackLevel, undefined),
    includeThoughts,
    warnings,
  };
}

// ============================================================================
// Safety settings & Store
// ============================================================================

const SAFETY_CATEGORIES = [
  'HARM_CATEGORY_HARASSMENT',
  'HARM_CATEGORY_HATE_SPEECH',
  'HARM_CATEGORY_SEXUALLY_EXPLICIT',
  'HARM_CATEGORY_DANGEROUS_CONTENT',
  'HARM_CATEGORY_CIVIC_INTEGRITY',
] as const;

const SAFETY_THRESHOLDS = new Set([
  'BLOCK_LOW_AND_ABOVE',
  'BLOCK_MEDIUM_AND_ABOVE',
  'BLOCK_ONLY_HIGH',
  'BLOCK_NONE',
  'OFF',
]);

/** Resolves optional `GEMINI_SAFETY_THRESHOLD` across the 5 standard harm categories. */
export function resolveSafetySettings(env: Env): { settings?: SafetySetting[]; warnings: string[] } {
  const raw = (env.GEMINI_SAFETY_THRESHOLD ?? '').trim();
  if (raw === '') {
    return { warnings: [] };
  }
  const threshold = raw.toUpperCase();
  if (!SAFETY_THRESHOLDS.has(threshold)) {
    return {
      warnings: [`Ignoring GEMINI_SAFETY_THRESHOLD="${raw}": expected one of ${[...SAFETY_THRESHOLDS].join('|')}.`],
    };
  }
  return {
    settings: SAFETY_CATEGORIES.map((category) => ({ category, threshold })),
    warnings: [],
  };
}

/** Resolves optional `GEMINI_STORE` (`true|false`). */
export function resolveStore(env: Env): { store?: boolean; warnings: string[] } {
  const warnings: string[] = [];
  const store = resolveBooleanFlag(env, 'GEMINI_STORE', warnings);
  return store === undefined ? { warnings } : { store, warnings };
}

// ============================================================================
// Integers, Timeouts, Limits, MCP, Lookup tools
// ============================================================================

/** Strict positive decimal integer helper (rejects `"10abc"`, `"1.5"`, `"0"`, `"-5"`). */
export function parsePositiveInt(raw: string): number | null {
  if (!/^[1-9]\d*$/.test(raw)) {
    return null;
  }
  const value = Number(raw);
  return Number.isSafeInteger(value) ? value : null;
}

export const MAX_TIMER_MS = 2_147_483_647;
export const DEFAULT_ITERATION_LIMIT = 15;
export const CODER_ITERATION_LIMIT = 25;
export const DEFAULT_REQUEST_TIMEOUT_MS = 90_000;
export const DEFAULT_FIRST_EVENT_TIMEOUT_MS = 300_000;
export const DEFAULT_TOOL_TIMEOUT_MS = 60_000;
export const DEFAULT_MAX_RETRIES = 2;
export const MAX_MAX_RETRIES = 5;
export const DEFAULT_WRAPUP_ITERATIONS = 2;
export const MAX_WRAPUP_ITERATIONS = 5;
export const DEFAULT_REPLY_NUDGES = 1;
export const MAX_REPLY_NUDGES = 3;

function resolveTimeoutMs(env: Env, name: string, fallback: number): { timeoutMs: number; warnings: string[] } {
  const raw = (env[name] ?? '').trim();
  if (raw === '') {
    return { timeoutMs: fallback, warnings: [] };
  }
  const value = parsePositiveInt(raw);
  if (value === null || value > MAX_TIMER_MS) {
    return {
      timeoutMs: fallback,
      warnings: [
        `Ignoring ${name}="${raw}": expected a positive integer up to ${MAX_TIMER_MS.toString()}; using ${fallback.toString()} ms.`,
      ],
    };
  }
  return { timeoutMs: value, warnings: [] };
}

function resolveBoundedInt(
  env: Env,
  name: string,
  fallback: number,
  max: number,
): { value: number; warnings: string[] } {
  const raw = (env[name] ?? '').trim();
  if (raw === '') {
    return { value: fallback, warnings: [] };
  }
  const parsed = raw === '0' ? 0 : parsePositiveInt(raw);
  if (parsed === null || parsed > max) {
    return {
      value: fallback,
      warnings: [
        `Ignoring ${name}="${raw}": expected integer 0..${max.toString()}; using ${fallback.toString()}.`,
      ],
    };
  }
  return { value: parsed, warnings: [] };
}

/** Resolves `ACP_MAX_ITERATIONS` / `BUZZ_MAX_ITERATIONS` (25 for `coder`/`builder`, else 15). */
export function resolveIterationLimit(
  env: Env,
  model: string,
): { limit: number; source: 'ACP_MAX_ITERATIONS' | 'BUZZ_MAX_ITERATIONS' | 'default'; warnings: string[] } {
  const warnings: string[] = [];
  for (const name of ['ACP_MAX_ITERATIONS', 'BUZZ_MAX_ITERATIONS'] as const) {
    const raw = (env[name] ?? '').trim();
    if (raw === '') {
      continue;
    }
    const value = parsePositiveInt(raw);
    if (value !== null) {
      return { limit: value, source: name, warnings };
    }
    warnings.push(`Ignoring ${name}="${raw}": expected a positive integer.`);
  }
  const isCoder = model.includes('coder') || env.AGENT_ROLE === 'coder' || env.AGENT_ROLE === 'builder';
  return { limit: isCoder ? CODER_ITERATION_LIMIT : DEFAULT_ITERATION_LIMIT, source: 'default', warnings };
}

/** Resolves `GEMINI_REQUEST_TIMEOUT_MS` (default 90,000 ms). */
export function resolveRequestTimeoutMs(env: Env): { timeoutMs: number; warnings: string[] } {
  return resolveTimeoutMs(env, 'GEMINI_REQUEST_TIMEOUT_MS', DEFAULT_REQUEST_TIMEOUT_MS);
}

/** Resolves `GEMINI_FIRST_EVENT_TIMEOUT_MS` (default 300,000 ms). */
export function resolveFirstEventTimeoutMs(env: Env): { timeoutMs: number; warnings: string[] } {
  return resolveTimeoutMs(env, 'GEMINI_FIRST_EVENT_TIMEOUT_MS', DEFAULT_FIRST_EVENT_TIMEOUT_MS);
}

/** Resolves `MCP_TOOL_TIMEOUT_MS` (default 60,000 ms). */
export function resolveToolTimeoutMs(env: Env): { timeoutMs: number; warnings: string[] } {
  return resolveTimeoutMs(env, 'MCP_TOOL_TIMEOUT_MS', DEFAULT_TOOL_TIMEOUT_MS);
}

/** Resolves `GEMINI_MAX_RETRIES` (0..5, default 2). */
export function resolveMaxRetries(env: Env): { retries: number; warnings: string[] } {
  const res = resolveBoundedInt(env, 'GEMINI_MAX_RETRIES', DEFAULT_MAX_RETRIES, MAX_MAX_RETRIES);
  return { retries: res.value, warnings: res.warnings };
}

/** Resolves `ACP_WRAPUP_ITERATIONS` (0..5, default 2). */
export function resolveWrapupIterations(env: Env): { iterations: number; warnings: string[] } {
  const res = resolveBoundedInt(env, 'ACP_WRAPUP_ITERATIONS', DEFAULT_WRAPUP_ITERATIONS, MAX_WRAPUP_ITERATIONS);
  return { iterations: res.value, warnings: res.warnings };
}

/** Resolves `ACP_REPLY_NUDGES` (0..3, default 1). */
export function resolveReplyNudges(env: Env): { nudges: number; warnings: string[] } {
  const res = resolveBoundedInt(env, 'ACP_REPLY_NUDGES', DEFAULT_REPLY_NUDGES, MAX_REPLY_NUDGES);
  return { nudges: res.value, warnings: res.warnings };
}

/** Resolves `GEMINI_MAX_HISTORY_TURNS` (integer >= 2, else null for unbounded). */
export function resolveMaxHistoryTurns(env: Env): { maxUnits: number | null; warnings: string[] } {
  const raw = (env.GEMINI_MAX_HISTORY_TURNS ?? '').trim();
  if (raw === '') {
    return { maxUnits: null, warnings: [] };
  }
  const value = parsePositiveInt(raw);
  if (value === null || value < 2) {
    return {
      maxUnits: null,
      warnings: [`Ignoring GEMINI_MAX_HISTORY_TURNS="${raw}": expected integer >= 2; history remains unbounded.`],
    };
  }
  return { maxUnits: value, warnings: [] };
}

/** Resolves stdio MCP server command (`ACP_MCP_COMMAND` / `BUZZ_ACP_MCP_COMMAND`) and `ACP_MCP_ARGS`. */
export function resolveMcpServerConfig(env: Env): { command: string; args: string[]; warnings: string[] } {
  const warnings: string[] = [];
  const acpCmd = (env.ACP_MCP_COMMAND ?? '').trim();
  const buzzCmd = (env.BUZZ_ACP_MCP_COMMAND ?? '').trim();
  const command = acpCmd || buzzCmd || 'buzz-dev-mcp';

  const rawArgs = (env.ACP_MCP_ARGS ?? '').trim();
  if (rawArgs === '') {
    return { command, args: [], warnings };
  }
  if (rawArgs.startsWith('[')) {
    try {
      const parsed: unknown = JSON.parse(rawArgs);
      if (Array.isArray(parsed) && parsed.every((item): item is string => typeof item === 'string')) {
        return { command, args: parsed, warnings };
      }
    } catch {
      // fall through to whitespace split with warning
    }
  }
  warnings.push(`ACP_MCP_ARGS is not a JSON string array; splitting on whitespace.`);
  return { command, args: rawArgs.split(/\s+/).filter(Boolean), warnings };
}

const DEFAULT_LOOKUP_TOOLS = ['knowledge_search', 'knowledge_show', 'knowledge_evidence'] as const;

/** Resolves `ACP_LOOKUP_TOOLS` set used for ordering `meeting_speak` before lookups. */
export function resolveLookupTools(env: Env): ReadonlySet<string> {
  const raw = (env.ACP_LOOKUP_TOOLS ?? '').trim();
  if (raw === '') {
    return new Set(DEFAULT_LOOKUP_TOOLS);
  }
  const items = raw
    .split(',')
    .map((item) => item.trim())
    .filter(Boolean);
  return new Set(items.length > 0 ? items : DEFAULT_LOOKUP_TOOLS);
}
