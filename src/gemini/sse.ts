/**
 * sse.ts — Gemini Developer API (`v1beta`) SSE reader, lossless accumulator, and finish-reason classifier.
 *
 * Gemini `streamGenerateContent?alt=sse` frames events with `\r\n\r\n` (no `[DONE]`, ends at EOF).
 * Reader deadlines match `deepseek-agent-acp/src/sse-parser.ts`: separate first-event and inter-chunk silence bounds.
 */
import { MAX_TIMER_MS } from '../config.js';
import type {
  GeminiFunctionCall,
  GeminiPart,
  GeminiSSEChunk,
  GeminiUsageMetadata,
  GeminiContent,
} from '../types.js';

export type FinishAction = 'answer' | 'truncated' | 'blocked' | 'malformed' | 'account' | 'history_invalid';

const BLOCKED_FINISH_REASONS: ReadonlySet<string> = new Set([
  'SAFETY',
  'RECITATION',
  'LANGUAGE',
  'BLOCKLIST',
  'PROHIBITED_CONTENT',
  'SPII',
  'IMAGE_SAFETY',
  'IMAGE_PROHIBITED_CONTENT',
  'IMAGE_RECITATION',
  'IMAGE_OTHER',
  'NO_IMAGE',
  'ESCALATION',
]);

/** Maps every discovery-doc `finishReason` (plus unknown values) to an adapter turn-loop action. */
export function finishActionOf(reason: string | null | undefined): FinishAction {
  if (reason === 'STOP') {
    return 'answer';
  }
  if (reason === 'MAX_TOKENS' || reason === 'CONTINUATION') {
    return 'truncated';
  }
  if (reason === 'MISSING_THOUGHT_SIGNATURE') {
    return 'history_invalid';
  }
  if (reason === 'PUP_LIMITED_DISABLED') {
    return 'account';
  }
  if (reason && BLOCKED_FINISH_REASONS.has(reason)) {
    return 'blocked';
  }
  return 'malformed';
}

export class FirstEventTimeoutError extends Error {
  readonly timeoutMs: number;
  readonly waitedMs: number;

  constructor(timeoutMs: number, waitedMs: number) {
    super(
      `No useful event within ${timeoutMs.toString()} ms of sending the request (waited ${waitedMs.toString()} ms).`,
    );
    this.name = 'FirstEventTimeoutError';
    this.timeoutMs = timeoutMs;
    this.waitedMs = waitedMs;
  }
}

export class StreamReadTimeoutError extends Error {
  readonly timeoutMs: number;

  constructor(timeoutMs: number) {
    super(`Gemini stream read went silent for ${timeoutMs.toString()} ms.`);
    this.name = 'StreamReadTimeoutError';
    this.timeoutMs = timeoutMs;
  }
}

export class ModelEmptyStreamError extends Error {
  constructor() {
    super('Gemini SSE stream ended without any output, finish reason, or block reason.');
    this.name = 'ModelEmptyStreamError';
  }
}

export class ModelStreamIncompleteError extends Error {
  constructor() {
    super('Gemini SSE stream ended after partial output without finishReason or blockReason.');
    this.name = 'ModelStreamIncompleteError';
  }
}

export interface GeminiStreamStats {
  firstEventMs: number | null;
  usefulEvents: number;
  end: 'eof' | 'first_event' | 'silence' | null;
}

function isPlainMergeableTextPart(part: GeminiPart): part is { text: string; thought?: boolean } {
  if (typeof part.text !== 'string') {
    return false;
  }
  if (part.thoughtSignature !== undefined || part.functionCall !== undefined || part.functionResponse !== undefined) {
    return false;
  }
  const keys = Object.keys(part);
  return keys.every((k) => k === 'text' || k === 'thought');
}

function clonePart(part: GeminiPart): GeminiPart {
  return structuredClone(part);
}

/** Losslessly accumulates Gemini SSE chunks into canonical `GeminiContent`, calls, text, usage, and finish metadata. */
export class GeminiStreamAccumulator {
  private readonly partsList: GeminiPart[] = [];
  private readonly callsList: GeminiFunctionCall[] = [];
  private textVal = '';
  private thoughtVal = '';
  private finishReasonVal: string | null = null;
  private blockReasonVal: string | null = null;
  private continuationTokenVal: string | null = null;
  private usageVal: GeminiUsageMetadata = {};
  private servedModelVal: string | null = null;
  private streamedVisibleVal = false;
  private sawUsefulOrTerminal = false;

  add(chunk: GeminiSSEChunk): { textDelta: string; thoughtDelta: string } {
    let textDelta = '';
    let thoughtDelta = '';

    if (chunk.modelVersion) {
      this.servedModelVal = chunk.modelVersion;
    }
    if (chunk.usageMetadata) {
      this.usageVal = structuredClone(chunk.usageMetadata);
    }
    if (chunk.promptFeedback?.blockReason) {
      this.blockReasonVal = chunk.promptFeedback.blockReason;
      this.sawUsefulOrTerminal = true;
    }

    const cand = chunk.candidates?.[0];
    if (cand) {
      if (cand.finishReason) {
        this.finishReasonVal = cand.finishReason;
        this.sawUsefulOrTerminal = true;
      }
      if (cand.continuationToken) {
        this.continuationTokenVal = cand.continuationToken;
      }
      for (const part of cand.content?.parts ?? []) {
        if (part.functionCall) {
          this.sawUsefulOrTerminal = true;
          this.callsList.push(structuredClone(part.functionCall));
          this.partsList.push(clonePart(part));
          continue;
        }
        if (typeof part.text === 'string') {
          if (part.thought === true) {
            if (part.text.length > 0) {
              this.sawUsefulOrTerminal = true;
              thoughtDelta += part.text;
              this.thoughtVal += part.text;
            }
          } else if (part.text.length > 0) {
            this.sawUsefulOrTerminal = true;
            this.streamedVisibleVal = true;
            textDelta += part.text;
            this.textVal += part.text;
          }
        }
        const prev = this.partsList.at(-1);
        if (
          prev &&
          isPlainMergeableTextPart(prev) &&
          isPlainMergeableTextPart(part) &&
          Boolean(prev.thought) === Boolean(part.thought)
        ) {
          prev.text += part.text;
        } else {
          this.partsList.push(clonePart(part));
        }
      }
    }

    return { textDelta, thoughtDelta };
  }

  content(): GeminiContent {
    return {
      role: 'model',
      parts: this.partsList.map(clonePart),
    };
  }

  calls(): GeminiFunctionCall[] {
    return this.callsList.map((c) => structuredClone(c));
  }

  text(): string {
    return this.textVal;
  }

  thoughtText(): string {
    return this.thoughtVal;
  }

  finishReason(): string | null {
    return this.finishReasonVal;
  }

  blockReason(): string | null {
    return this.blockReasonVal;
  }

  continuationToken(): string | null {
    return this.continuationTokenVal;
  }

  usage(): GeminiUsageMetadata {
    return structuredClone(this.usageVal);
  }

  servedModel(): string | null {
    return this.servedModelVal;
  }

  streamedVisible(): boolean {
    return this.streamedVisibleVal;
  }

  hasVisibleOutputOrCalls(): boolean {
    return this.callsList.length > 0 || this.textVal.length > 0;
  }

  finish(): void {
    if (!this.sawUsefulOrTerminal) {
      throw new ModelEmptyStreamError();
    }
    if (this.blockReasonVal === null && this.finishReasonVal === null) {
      throw new ModelStreamIncompleteError();
    }
  }
}

class GeminiSSEParser {
  private buffer = '';
  private dataLines: string[] = [];

  feed(text: string): GeminiSSEChunk[] {
    this.buffer += text;
    const chunks: GeminiSSEChunk[] = [];
    let nlIdx: number;
    while ((nlIdx = this.buffer.indexOf('\n')) !== -1) {
      let line = this.buffer.slice(0, nlIdx);
      this.buffer = this.buffer.slice(nlIdx + 1);
      if (line.endsWith('\r')) {
        line = line.slice(0, -1);
      }
      this.processLine(line, chunks);
    }
    return chunks;
  }

  flush(): GeminiSSEChunk[] {
    const chunks: GeminiSSEChunk[] = [];
    if (this.buffer.length > 0) {
      const lastLine = this.buffer.endsWith('\r') ? this.buffer.slice(0, -1) : this.buffer;
      this.buffer = '';
      this.processLine(lastLine, chunks);
    }
    this.emitEvent(chunks);
    return chunks;
  }

  private processLine(line: string, out: GeminiSSEChunk[]): void {
    if (line === '') {
      this.emitEvent(out);
      return;
    }
    if (line.startsWith(':')) {
      return;
    }
    if (line.startsWith('data:')) {
      const value = line[5] === ' ' ? line.slice(6) : line.slice(5);
      this.dataLines.push(value);
    }
  }

  private emitEvent(out: GeminiSSEChunk[]): void {
    if (this.dataLines.length === 0) {
      return;
    }
    const payload = this.dataLines.join('\n').trim();
    this.dataLines = [];
    if (!payload || payload === '[DONE]') {
      return;
    }
    try {
      out.push(JSON.parse(payload) as GeminiSSEChunk);
    } catch {
      // Ignore malformed SSE JSON payload frames cleanly
    }
  }
}

function isUsefulChunk(chunk: GeminiSSEChunk): boolean {
  if (chunk.promptFeedback?.blockReason) {
    return true;
  }
  const cand = chunk.candidates?.[0];
  if (!cand) {
    return false;
  }
  if (cand.finishReason) {
    return true;
  }
  for (const part of cand.content?.parts ?? []) {
    if (part.functionCall || (typeof part.text === 'string' && part.text.length > 0)) {
      return true;
    }
  }
  return false;
}

const TIMED_OUT = Symbol('timed out');

async function readUntil<T>(promise: Promise<T>, deadlineMs: number): Promise<T | typeof TIMED_OUT> {
  if (!Number.isFinite(deadlineMs)) {
    return promise;
  }
  let timer: NodeJS.Timeout | undefined;
  const timeout = new Promise<typeof TIMED_OUT>((resolve) => {
    const delay = Math.min(MAX_TIMER_MS, Math.max(0, deadlineMs - Date.now()));
    timer = setTimeout(() => resolve(TIMED_OUT), delay);
  });
  try {
    return await Promise.race([promise, timeout]);
  } finally {
    clearTimeout(timer);
  }
}

/** Streams parsed `GeminiSSEChunk` objects from an `alt=sse` response body with separate first-event and silence bounds. */
export async function* parseGeminiSSEStream(
  body: ReadableStream<Uint8Array>,
  bounds: {
    sentAt: number;
    firstEventTimeoutMs: number;
    silenceTimeoutMs: number;
    stats: GeminiStreamStats;
  },
): AsyncGenerator<GeminiSSEChunk, void, unknown> {
  const reader = body.getReader();
  const decoder = new TextDecoder('utf-8');
  const parser = new GeminiSSEParser();
  const { sentAt, firstEventTimeoutMs, silenceTimeoutMs, stats } = bounds;
  const firstEventDeadline = sentAt + firstEventTimeoutMs;

  let lastByteAt = Date.now();
  let lastUsefulAt: number | null = null;

  const nextBound = (): { at: number; makeError: () => Error } => {
    const silenceAt = (lastUsefulAt ?? lastByteAt) + silenceTimeoutMs;
    if (lastUsefulAt !== null || firstEventDeadline > silenceAt) {
      return {
        at: silenceAt,
        makeError: () => {
          stats.end = 'silence';
          return new StreamReadTimeoutError(silenceTimeoutMs);
        },
      };
    }
    return {
      at: firstEventDeadline,
      makeError: () => {
        stats.end = 'first_event';
        return new FirstEventTimeoutError(firstEventTimeoutMs, Date.now() - sentAt);
      },
    };
  };

  try {
    for (;;) {
      const bound = nextBound();
      const result = await readUntil(reader.read(), bound.at);
      if (result === TIMED_OUT) {
        throw bound.makeError();
      }
      if (result.done) {
        const trailing = decoder.decode();
        if (trailing) {
          for (const chunk of parser.feed(trailing)) {
            if (isUsefulChunk(chunk)) {
              const now = Date.now();
              stats.usefulEvents++;
              stats.firstEventMs ??= now - sentAt;
              lastUsefulAt = now;
            }
            yield chunk;
          }
        }
        for (const chunk of parser.flush()) {
          if (isUsefulChunk(chunk)) {
            const now = Date.now();
            stats.usefulEvents++;
            stats.firstEventMs ??= now - sentAt;
            lastUsefulAt = now;
          }
          yield chunk;
        }
        stats.end = 'eof';
        return;
      }

      lastByteAt = Date.now();
      const decoded = decoder.decode(result.value, { stream: true });
      for (const chunk of parser.feed(decoded)) {
        if (isUsefulChunk(chunk)) {
          const now = Date.now();
          stats.usefulEvents++;
          stats.firstEventMs ??= now - sentAt;
          lastUsefulAt = now;
        }
        yield chunk;
      }
    }
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // ignore release failure
    }
  }
}
