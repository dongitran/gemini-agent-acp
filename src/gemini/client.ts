/**
 * client.ts — Native Gemini Developer API (`v1beta`) REST SSE client and `countTokens` validator.
 */
import { MAX_TIMER_MS } from '../config.js';
import type {
  CountTokensResult,
  GeminiContent,
  GeminiFunctionDeclaration,
  GeminiGenerateRequest,
  GeminiThinkingConfig,
  SafetySetting,
} from '../types.js';
import {
  ModelHttpError,
  ModelTimeoutError,
  parseRetryDelayMs,
  classifyGeminiError,
  describeKeyRejection,
} from './errors.js';
import {
  FirstEventTimeoutError,
  GeminiStreamAccumulator,
  ModelEmptyStreamError,
  parseGeminiSSEStream,
  type GeminiStreamStats,
} from './sse.js';

export function buildStreamUrl(baseUrl: string, apiVersion: string, model: string): string {
  return `${baseUrl.replace(/\/+$/, '')}/${apiVersion}/models/${model}:streamGenerateContent?alt=sse`;
}

export function buildCountTokensUrl(baseUrl: string, apiVersion: string, model: string): string {
  return `${baseUrl.replace(/\/+$/, '')}/${apiVersion}/models/${model}:countTokens`;
}

export interface BuildRequestParams {
  contents: GeminiContent[];
  systemInstruction?: string;
  tools?: GeminiFunctionDeclaration[];
  temperature?: number;
  thinkingConfig?: GeminiThinkingConfig | null;
  safetySettings?: SafetySetting[];
  store?: boolean;
}

/** Builds a `GenerateContentRequest` payload, omitting unset or empty optional blocks. */
export function buildRequest(p: BuildRequestParams): GeminiGenerateRequest {
  const generationConfig: NonNullable<GeminiGenerateRequest['generationConfig']> = {};
  if (p.temperature !== undefined) {
    generationConfig.temperature = p.temperature;
  }
  if (p.thinkingConfig && Object.keys(p.thinkingConfig).length > 0) {
    generationConfig.thinkingConfig = { ...p.thinkingConfig };
  }

  const req: GeminiGenerateRequest = { contents: p.contents };

  if (Object.keys(generationConfig).length > 0) {
    req.generationConfig = generationConfig;
  }
  if (p.systemInstruction !== undefined && p.systemInstruction.trim() !== '') {
    req.systemInstruction = { parts: [{ text: p.systemInstruction }] };
  }
  if (p.tools && p.tools.length > 0) {
    req.tools = [{ functionDeclarations: p.tools }];
  }
  if (p.safetySettings && p.safetySettings.length > 0) {
    req.safetySettings = p.safetySettings;
  }
  if (p.store !== undefined) {
    req.store = p.store;
  }
  return req;
}

interface RawGeminiError {
  code?: unknown;
  message?: unknown;
  status?: unknown;
  details?: unknown;
}

function extractRawError(parsed: unknown): RawGeminiError | null {
  if (Array.isArray(parsed)) {
    const first = parsed[0] as { error?: unknown } | undefined;
    if (first?.error && typeof first.error === 'object') {
      return first.error;
    }
    return null;
  }
  if (parsed && typeof parsed === 'object') {
    const rec = parsed as { error?: unknown };
    if (rec.error && typeof rec.error === 'object') {
      return rec.error;
    }
  }
  return null;
}

/**
 * Parses Gemini HTTP error bodies (either `{ error }` under `alt=sse` or `[{ error }]` or plain HTML/text),
 * scanning all `details[]` entries for `reason` and `RetryInfo.retryDelay`, and redacting secrets cleanly.
 */
export function parseGeminiHttpError(
  status: number,
  bodyText: string,
  redact: (s: string) => string = (s) => s,
): ModelHttpError {
  try {
    const parsed: unknown = JSON.parse(bodyText);
    const errObj = extractRawError(parsed);
    if (errObj) {
      const msg = typeof errObj.message === 'string' && errObj.message.trim() ? errObj.message : `HTTP ${status.toString()}`;
      const errorStatus = typeof errObj.status === 'string' ? errObj.status : undefined;
      let reason: string | undefined;
      if (Array.isArray(errObj.details)) {
        for (const d of errObj.details) {
          if (d && typeof d === 'object' && typeof (d as { reason?: unknown }).reason === 'string') {
            reason = (d as { reason: string }).reason;
            break;
          }
        }
      }
      const retryDelayMs = parseRetryDelayMs(errObj.details);
      return new ModelHttpError(status, redact(msg), { status: errorStatus, reason, retryDelayMs });
    }
  } catch {
    // Non-JSON / HTML body falls through to text fallback
  }

  const compact = bodyText.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
  const safeMsg = redact(compact.slice(0, 500) || `Gemini API HTTP error ${status.toString()}`);
  return new ModelHttpError(status, safeMsg);
}

export interface StreamGenerateParams {
  baseUrl: string | null;
  baseUrlError?: string;
  apiVersion: string;
  model: string;
  apiKey: string | null;
  request: GeminiGenerateRequest;
  requestTimeoutMs: number;
  firstEventTimeoutMs: number;
  signal?: AbortSignal;
  redact?: (s: string) => string;
  onThoughtDelta?: (delta: string) => void;
  onTextDelta?: (delta: string) => void;
}

/** Sends one streaming `streamGenerateContent?alt=sse` request with `x-goog-api-key` auth and tight abort bounds. */
export async function streamGenerateContent(
  p: StreamGenerateParams,
): Promise<{ accumulator: GeminiStreamAccumulator; stats: GeminiStreamStats }> {
  if (!p.apiKey) {
    throw new Error('GEMINI_API_KEY is missing or empty. Cannot authenticate with Gemini API.');
  }
  if (p.baseUrl === null) {
    throw new Error(p.baseUrlError ?? 'GEMINI_BASE_URL is invalid; refusing request.');
  }

  const redact = p.redact ?? ((s: string) => s);
  const connection = new AbortController();
  const signal = p.signal ? AbortSignal.any([p.signal, connection.signal]) : connection.signal;
  const headerDeadlineMs = Math.min(MAX_TIMER_MS, Math.min(p.requestTimeoutMs, p.firstEventTimeoutMs));
  const responseTimer = setTimeout(() => {
    const err =
      p.firstEventTimeoutMs <= p.requestTimeoutMs
        ? new FirstEventTimeoutError(p.firstEventTimeoutMs, p.firstEventTimeoutMs)
        : new ModelTimeoutError(p.requestTimeoutMs);
    connection.abort(err);
  }, headerDeadlineMs);

  const stats: GeminiStreamStats = { firstEventMs: null, usefulEvents: 0, end: null };
  const accumulator = new GeminiStreamAccumulator();
  let finishedCleanly = false;

  try {
    const sentAt = Date.now();
    const response = await fetch(buildStreamUrl(p.baseUrl, p.apiVersion, p.model), {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-goog-api-key': p.apiKey,
      },
      body: JSON.stringify(p.request),
      signal,
    });

    if (!response.ok) {
      let bodyText: string;
      try {
        bodyText = await response.text();
      } catch (readErr: unknown) {
        if (connection.signal.aborted && connection.signal.reason instanceof Error) {
          throw connection.signal.reason;
        }
        const msg = readErr instanceof Error ? readErr.message : String(readErr);
        bodyText = `(HTTP ${response.status.toString()} error body read failed: ${msg})`;
      }
      throw describeKeyRejection(parseGeminiHttpError(response.status, bodyText, redact), p.apiKey, p.baseUrl);
    }

    clearTimeout(responseTimer);

    if (!response.body) {
      throw new ModelEmptyStreamError();
    }

    for await (const chunk of parseGeminiSSEStream(response.body, {
      sentAt,
      firstEventTimeoutMs: p.firstEventTimeoutMs,
      silenceTimeoutMs: p.requestTimeoutMs,
      stats,
    })) {
      if (p.signal?.aborted) {
        const reason: unknown = p.signal.reason;
        throw reason instanceof Error ? reason : new DOMException('Aborted', 'AbortError');
      }
      const { textDelta, thoughtDelta } = accumulator.add(chunk);
      if (thoughtDelta) {
        p.onThoughtDelta?.(thoughtDelta);
      }
      if (textDelta) {
        p.onTextDelta?.(textDelta);
      }
    }

    accumulator.finish();
    finishedCleanly = true;
    return { accumulator, stats };
  } catch (err: unknown) {
    if (
      connection.signal.aborted &&
      (connection.signal.reason instanceof FirstEventTimeoutError ||
        connection.signal.reason instanceof ModelTimeoutError)
    ) {
      stats.end ??= 'first_event';
      throw connection.signal.reason;
    }
    throw err;
  } finally {
    clearTimeout(responseTimer);
    if (!finishedCleanly) {
      connection.abort();
    }
  }
}

const DEFAULT_COUNT_TOKENS_TIMEOUT_MS = 10_000;

/**
 * Validates one or more tool declarations via Gemini `:countTokens` (free, fast, same schema validation as `generateContent`).
 * Distinguishes schema errors (`invalid_schema`) from `auth` and `transient` errors so outages never purge valid tools.
 */
export async function countTokens(p: {
  baseUrl: string;
  apiVersion: string;
  model: string;
  apiKey: string;
  declarations: readonly GeminiFunctionDeclaration[];
  signal?: AbortSignal;
  redact?: (s: string) => string;
}): Promise<CountTokensResult> {
  const redact = p.redact ?? ((s: string) => s);
  const timeoutCtrl = new AbortController();
  const timer = setTimeout(() => timeoutCtrl.abort(new ModelTimeoutError(DEFAULT_COUNT_TOKENS_TIMEOUT_MS)), DEFAULT_COUNT_TOKENS_TIMEOUT_MS);
  const signal = p.signal ? AbortSignal.any([p.signal, timeoutCtrl.signal]) : timeoutCtrl.signal;

  try {
    const body = {
      generateContentRequest: {
        model: `models/${p.model}`,
        contents: [{ role: 'user', parts: [{ text: '.' }] }],
        ...(p.declarations.length > 0 ? { tools: [{ functionDeclarations: p.declarations }] } : {}),
      },
    };
    const response = await fetch(buildCountTokensUrl(p.baseUrl, p.apiVersion, p.model), {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-goog-api-key': p.apiKey,
      },
      body: JSON.stringify(body),
      signal,
    });
    if (response.ok) {
      return { ok: true };
    }
    const text = await response.text().catch(() => '');
    const httpErr = describeKeyRejection(parseGeminiHttpError(response.status, text, redact), p.apiKey, p.baseUrl);
    const cls = classifyGeminiError(httpErr);
    if (cls.errorClass === 'auth') {
      return { ok: false, kind: 'auth', status: response.status, message: httpErr.message };
    }
    if (response.status === 400) {
      return { ok: false, kind: 'invalid_schema', status: 400, message: httpErr.message };
    }
    return { ok: false, kind: 'transient', status: response.status, message: httpErr.message };
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    return { ok: false, kind: 'transient', message: redact(msg) };
  } finally {
    clearTimeout(timer);
  }
}
