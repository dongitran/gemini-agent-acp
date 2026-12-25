/**
 * errors.ts — Gemini Developer API (`v1beta`) error types, RetryInfo parser, and retry/failover classifier.
 *
 * Classification relies primarily on HTTP status and `error.status` (treatment of `details[].reason` is optional,
 * because live 503 responses omit `MODEL_CAPACITY_EXHAUSTED`), plus explicit history-shape and thinking-level detection.
 */
import { DEFAULT_BASE_URL } from '../config.js';
import type { ErrorClass, ThinkingLevel } from '../types.js';
import {
  FirstEventTimeoutError,
  ModelEmptyStreamError,
  ModelStreamIncompleteError,
  StreamReadTimeoutError,
} from './sse.js';

export const RETRY_BASE_DELAY_MS = 1_000;

export interface ModelHttpErrorDetail {
  status?: string;
  reason?: string;
  retryDelayMs?: number;
}

export class ModelHttpError extends Error {
  readonly status: number;
  readonly errorStatus?: string;
  readonly reason?: string;
  readonly retryDelayMs?: number;

  constructor(status: number, message: string, detail?: ModelHttpErrorDetail) {
    super(message);
    this.name = 'ModelHttpError';
    this.status = status;
    this.errorStatus = detail?.status;
    this.reason = detail?.reason;
    this.retryDelayMs = detail?.retryDelayMs;
  }
}

export class ModelTimeoutError extends Error {
  readonly timeoutMs: number;

  constructor(timeoutMs: number) {
    super(`Gemini API request timeout: no response within ${timeoutMs.toString()} ms.`);
    this.name = 'ModelTimeoutError';
    this.timeoutMs = timeoutMs;
  }
}

/** No API key is configured: an authentication failure, like a key the API rejects. */
export class MissingApiKeyError extends Error {
  constructor() {
    super('GEMINI_API_KEY is not set');
    this.name = 'MissingApiKeyError';
  }
}

/** The configured key is not one run of visible ASCII, so it is not sent: an authentication failure too. */
export class MalformedApiKeyError extends Error {
  constructor() {
    super(
      'GEMINI_API_KEY / GOOGLE_API_KEY is malformed: it holds a space, a line break or another character that is not ' +
        'part of an API key. Set it to the key alone and restart the agent.'
    );
    this.name = 'MalformedApiKeyError';
  }
}

/** The API refused the key. The message says which setting to mend and holds no part of the key. */
export class RejectedKeyError extends ModelHttpError {
  constructor(status: number, message: string, detail?: ModelHttpErrorDetail) {
    super(status, message, detail);
    this.name = 'RejectedKeyError';
  }
}

/** How many characters of the key in a row make a text unfit to quote. */
const KEY_FRAGMENT_LENGTH = 4;

/** Whether `text` repeats any part of `key`: a server may name the key it refused, mostly masked. */
export function quotesApiKey(text: string, key: string): boolean {
  const width = Math.min(KEY_FRAGMENT_LENGTH, key.length);
  for (let at = 0; width > 0 && at + width <= key.length; at += 1) {
    if (text.includes(key.slice(at, at + width))) {
      return true;
    }
  }
  return false;
}

/**
 * A refusal of the key becomes a {@link RejectedKeyError}. It keeps the server's text only when `baseUrl` is the default
 * one and the text holds no part of the key: nothing another server says is repeated. Any other error is returned as it
 * is.
 */
export function describeKeyRejection(err: ModelHttpError, key: string, baseUrl: string): ModelHttpError {
  if (classifyGeminiError(err).errorClass !== 'auth') {
    return err;
  }
  const refused =
    `Gemini API error (HTTP ${err.status.toString()}): the API rejected GEMINI_API_KEY / GOOGLE_API_KEY. ` +
    'Check the key and restart the agent.';
  const quotable = baseUrl === DEFAULT_BASE_URL && !quotesApiKey(err.message, key);
  return new RejectedKeyError(err.status, quotable ? `${refused} The API said: ${err.message}` : refused, {
    status: err.errorStatus,
    reason: err.reason,
    retryDelayMs: err.retryDelayMs
  });
}

/** Parses `google.rpc.RetryInfo.retryDelay` (`"35s"`, `"1.5s"`, `"250ms"`, or Duration object) from `error.details`. */
export function parseRetryDelayMs(details: unknown): number | undefined {
  if (!Array.isArray(details)) {
    return undefined;
  }
  for (const item of details) {
    if (!item || typeof item !== 'object') {
      continue;
    }
    const rec = item as Record<string, unknown>;
    const typeVal = rec['@type'];
    if (typeof typeVal !== 'string' || !typeVal.includes('RetryInfo')) {
      continue;
    }
    const rawDelay = rec.retryDelay;
    if (typeof rawDelay === 'string') {
      const msMatch = /^(\d+(?:\.\d+)?)ms$/i.exec(rawDelay.trim());
      if (msMatch?.[1]) {
        const ms = Math.ceil(Number(msMatch[1]));
        return Number.isFinite(ms) && ms > 0 ? ms : undefined;
      }
      const sMatch = /^(\d+(?:\.\d+)?)s$/i.exec(rawDelay.trim());
      if (sMatch?.[1]) {
        const ms = Math.ceil(Number(sMatch[1]) * 1_000);
        return Number.isFinite(ms) && ms > 0 ? ms : undefined;
      }
    } else if (rawDelay && typeof rawDelay === 'object') {
      const dur = rawDelay as Record<string, unknown>;
      const secs = typeof dur.seconds === 'number' ? dur.seconds : Number(dur.seconds ?? 0);
      const nanos = typeof dur.nanos === 'number' ? dur.nanos : Number(dur.nanos ?? 0);
      const total = Math.ceil(secs * 1_000 + nanos / 1_000_000);
      if (Number.isFinite(total) && total > 0) {
        return total;
      }
    }
  }
  return undefined;
}

const HISTORY_SHAPE_PATTERNS = [
  /Please ensure that function (?:response|call) turn comes immediately/i,
  /missing a thought_signature/i,
] as const;

/** True when a 400 error message explicitly names a function-turn ordering or missing thoughtSignature contract violation. */
export function isHistoryShapeMessage(message: string): boolean {
  return HISTORY_SHAPE_PATTERNS.some((pattern) => pattern.test(message));
}

/** Extracts the rejected thinking level from Gemini's unsupported-level 400 message, or `null`. */
export function unsupportedThinkingLevel(message: string): ThinkingLevel | null {
  const match = /Thinking level\s+(MINIMAL|LOW|MEDIUM|HIGH|XHIGH)\s+is not supported/i.exec(message);
  if (!match?.[1]) {
    return null;
  }
  return match[1].toUpperCase() as ThinkingLevel;
}

const THINKING_CONFIG_ERROR_RE = /only works in thinking mode|thinking budget|thinking level/i;

const NETWORK_ERROR_CODES = new Set(['EAI_AGAIN', 'ECONNRESET', 'ECONNREFUSED', 'ETIMEDOUT', 'EPIPE']);

function extractCauseCode(err: unknown): string | undefined {
  if (!err || typeof err !== 'object' || !('cause' in err)) {
    return undefined;
  }
  const cause = (err as { cause?: unknown }).cause;
  if (!cause || typeof cause !== 'object' || !('code' in cause)) {
    return undefined;
  }
  const code = (cause as { code?: unknown }).code;
  return typeof code === 'string' ? code : undefined;
}

function isNetworkError(err: unknown): boolean {
  if (err instanceof TypeError && (err.message === 'fetch failed' || err.message === 'terminated')) {
    return true;
  }
  const code = extractCauseCode(err);
  if (!code) {
    return false;
  }
  return NETWORK_ERROR_CODES.has(code) || code.startsWith('UND_ERR_');
}

export interface ErrorClassification {
  errorClass: ErrorClass;
  httpCode?: number;
  retryable: boolean;
  failover: boolean;
}

/** Classifies any thrown error during a Gemini model attempt into canonical `ErrorClass`, retryability, and failover eligibility. */
export function classifyGeminiError(err: unknown): ErrorClassification {
  if (err instanceof MissingApiKeyError || err instanceof MalformedApiKeyError) {
    return { errorClass: 'auth', retryable: false, failover: false };
  }
  if (err instanceof FirstEventTimeoutError || err instanceof ModelEmptyStreamError) {
    return { errorClass: 'stall', retryable: true, failover: true };
  }
  if (err instanceof StreamReadTimeoutError || err instanceof ModelTimeoutError) {
    return { errorClass: 'timeout', retryable: true, failover: false };
  }
  if (err instanceof ModelStreamIncompleteError) {
    return { errorClass: 'network', retryable: true, failover: false };
  }

  if (err instanceof ModelHttpError) {
    const httpCode = err.status;
    if (
      err instanceof RejectedKeyError ||
      httpCode === 401 ||
      httpCode === 403 ||
      err.reason === 'API_KEY_INVALID' ||
      (httpCode === 400 && /API key not valid/i.test(err.message))
    ) {
      return { errorClass: 'auth', httpCode, retryable: false, failover: false };
    }
    if (httpCode === 429 || err.errorStatus === 'RESOURCE_EXHAUSTED') {
      return { errorClass: 'quota', httpCode, retryable: true, failover: true };
    }
    if (httpCode === 503 || err.errorStatus === 'UNAVAILABLE') {
      return { errorClass: 'unavailable', httpCode, retryable: true, failover: true };
    }
    if (httpCode === 408) {
      return { errorClass: 'timeout', httpCode, retryable: true, failover: false };
    }
    if (httpCode >= 500 && httpCode <= 599) {
      return { errorClass: 'server', httpCode, retryable: true, failover: false };
    }
    if (httpCode === 404) {
      return { errorClass: 'model_config', httpCode, retryable: false, failover: false };
    }
    if (httpCode === 400 && (unsupportedThinkingLevel(err.message) !== null || THINKING_CONFIG_ERROR_RE.test(err.message))) {
      return { errorClass: 'model_config', httpCode, retryable: false, failover: false };
    }
    if (httpCode === 400 && isHistoryShapeMessage(err.message)) {
      return { errorClass: 'history_invalid', httpCode, retryable: false, failover: false };
    }
    if (httpCode >= 400 && httpCode < 500) {
      return { errorClass: 'bad_request', httpCode, retryable: false, failover: false };
    }
    return { errorClass: 'other', httpCode, retryable: false, failover: false };
  }

  if (isNetworkError(err)) {
    return { errorClass: 'network', retryable: true, failover: false };
  }

  return { errorClass: 'other', retryable: false, failover: false };
}

/** Exponential backoff wait (ms) before attempt `retry` (1-indexed: 1 s, 2 s, 4 s...). */
export function retryDelayMs(retry: number): number {
  return RETRY_BASE_DELAY_MS * 2 ** Math.max(0, retry - 1);
}
