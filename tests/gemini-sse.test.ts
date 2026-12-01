import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  FirstEventTimeoutError,
  GeminiStreamAccumulator,
  ModelEmptyStreamError,
  ModelStreamIncompleteError,
  StreamReadTimeoutError,
  finishActionOf,
  parseGeminiSSEStream,
  type GeminiStreamStats,
} from '../src/gemini/sse.js';
import type { GeminiSSEChunk } from '../src/types.js';

function streamFromStrings(chunks: string[], delayMs = 0): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    async start(controller) {
      for (const chunk of chunks) {
        if (delayMs > 0) {
          await new Promise((r) => setTimeout(r, delayMs));
        }
        controller.enqueue(enc.encode(chunk));
      }
      controller.close();
    },
  });
}

function hangingStream(firstChunk?: string): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(controller) {
      if (firstChunk !== undefined) {
        controller.enqueue(enc.encode(firstChunk));
      }
      // intentionally never closes
    },
  });
}

async function accumulate(fixturePath: string): Promise<GeminiStreamAccumulator> {
  const raw = readFileSync(fixturePath, 'utf8');
  const stats: GeminiStreamStats = { firstEventMs: null, usefulEvents: 0, end: null };
  const acc = new GeminiStreamAccumulator();
  for await (const chunk of parseGeminiSSEStream(streamFromStrings([raw]), {
    sentAt: Date.now(),
    firstEventTimeoutMs: 5_000,
    silenceTimeoutMs: 5_000,
    stats,
  })) {
    acc.add(chunk);
  }
  acc.finish();
  return acc;
}

function lastUsageOf(fixturePath: string): GeminiSSEChunk['usageMetadata'] {
  const raw = readFileSync(fixturePath, 'utf8');
  let last: GeminiSSEChunk['usageMetadata'];
  for (const block of raw.split(/\r?\n\r?\n/)) {
    const line = block
      .split(/\r?\n/)
      .filter((l) => l.startsWith('data:'))
      .map((l) => (l[5] === ' ' ? l.slice(6) : l.slice(5)))
      .join('\n');
    if (!line.trim()) {
      continue;
    }
    const parsed = JSON.parse(line) as GeminiSSEChunk;
    if (parsed.usageMetadata) {
      last = parsed.usageMetadata;
    }
  }
  return last;
}

describe('finishActionOf [M3]', () => {
  it.each<[string, string]>([
    ['STOP', 'answer'],
    ['MAX_TOKENS', 'truncated'],
    ['CONTINUATION', 'truncated'],
    ...[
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
    ].map((r): [string, string] => [r, 'blocked']),
    ...[
      'MALFORMED_FUNCTION_CALL',
      'UNEXPECTED_TOOL_CALL',
      'TOO_MANY_TOOL_CALLS',
      'MALFORMED_RESPONSE',
      'OTHER',
      'FINISH_REASON_UNSPECIFIED',
      'A_REASON_ADDED_LATER',
    ].map((r): [string, string] => [r, 'malformed']),
    ['MISSING_THOUGHT_SIGNATURE', 'history_invalid'],
    ['PUP_LIMITED_DISABLED', 'account'],
  ])('finish reason %s → %s', (reason, action) => {
    expect(finishActionOf(reason)).toBe(action);
  });
});

describe('GeminiStreamAccumulator & parseGeminiSSEStream', () => {
  it('keeps the signed empty text part and merges only plain text', async () => {
    const acc = await accumulate('tests/fixtures/sse/hydrogen-text.txt');
    expect(acc.content()).toEqual({
      role: 'model',
      parts: [{ text: expect.stringMatching(/^Sunli/) }, { text: '', thoughtSignature: 'SIG' }],
    });
    expect(acc.usage()).toEqual(lastUsageOf('tests/fixtures/sse/hydrogen-text.txt'));
    expect(acc.servedModel()).toBe('gemini-4-hydrogen');
    expect(acc.streamedVisible()).toBe(true);
    expect(acc.hasVisibleOutputOrCalls()).toBe(true);
  });

  it('a blocked prompt is a block, not an empty stream [M3]', () => {
    const acc = new GeminiStreamAccumulator();
    acc.add({ promptFeedback: { blockReason: 'SAFETY' }, usageMetadata: { promptTokenCount: 9 } });
    expect(() => acc.finish()).not.toThrow();
    expect(acc.blockReason()).toBe('SAFETY');
    expect(acc.hasVisibleOutputOrCalls()).toBe(false);
  });

  it('MAX_TOKENS with thoughts only has no visible output', async () => {
    const acc = await accumulate('tests/fixtures/sse/maxtokens-thought-only.txt');
    expect([acc.finishReason(), acc.hasVisibleOutputOrCalls()]).toEqual(['MAX_TOKENS', false]);
    expect(acc.streamedVisible()).toBe(false);
  });

  it('throws ModelEmptyStreamError on empty stream and ModelStreamIncompleteError without finishReason', () => {
    const empty = new GeminiStreamAccumulator();
    expect(() => empty.finish()).toThrow(ModelEmptyStreamError);

    const incomplete = new GeminiStreamAccumulator();
    incomplete.add({ candidates: [{ content: { role: 'model', parts: [{ text: 'partial' }] } }] });
    expect(() => incomplete.finish()).toThrow(ModelStreamIncompleteError);
  });

  it('parses LF framing, multi-line data: blocks, unterminated trailing block, and preserves parallel call signatures', async () => {
    const chunk1 = [
      'data: {"candidates":[{"content":{"role":"model","parts":[',
      'data: {"functionCall":{"id":"call_1","name":"a","args":{"x":1}},"thoughtSignature":"SIG_1"}',
      'data: ]}}]}',
      '',
    ].join('\n');
    const chunk2 =
      'data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"id":"call_2","name":"b","args":{"y":2}}}]},"finishReason":"STOP"}]}';

    const stats: GeminiStreamStats = { firstEventMs: null, usefulEvents: 0, end: null };
    const acc = new GeminiStreamAccumulator();
    for await (const c of parseGeminiSSEStream(streamFromStrings([chunk1, '\n', chunk2]), {
      sentAt: Date.now(),
      firstEventTimeoutMs: 5_000,
      silenceTimeoutMs: 5_000,
      stats,
    })) {
      acc.add(c);
    }
    acc.finish();
    expect(stats.end).toBe('eof');
    expect(acc.calls()).toEqual([
      { id: 'call_1', name: 'a', args: { x: 1 } },
      { id: 'call_2', name: 'b', args: { y: 2 } },
    ]);
    expect(acc.content().parts).toEqual([
      { functionCall: { id: 'call_1', name: 'a', args: { x: 1 } }, thoughtSignature: 'SIG_1' },
      { functionCall: { id: 'call_2', name: 'b', args: { y: 2 } } },
    ]);
  });

  it('raises FirstEventTimeoutError and StreamReadTimeoutError on deadline expiry', async () => {
    const stats1: GeminiStreamStats = { firstEventMs: null, usefulEvents: 0, end: null };
    await expect(
      (async () => {
        for await (const _ of parseGeminiSSEStream(hangingStream(), {
          sentAt: Date.now(),
          firstEventTimeoutMs: 30,
          silenceTimeoutMs: 1_000,
          stats: stats1,
        })) {
          // wait
        }
      })(),
    ).rejects.toThrow(FirstEventTimeoutError);
    expect(stats1.end).toBe('first_event');

    const stats2: GeminiStreamStats = { firstEventMs: null, usefulEvents: 0, end: null };
    const firstUseful = 'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]}}]}\n\n';
    await expect(
      (async () => {
        for await (const _ of parseGeminiSSEStream(hangingStream(firstUseful), {
          sentAt: Date.now(),
          firstEventTimeoutMs: 1_000,
          silenceTimeoutMs: 30,
          stats: stats2,
        })) {
          // wait for silence
        }
      })(),
    ).rejects.toThrow(StreamReadTimeoutError);
    expect(stats2.end).toBe('silence');
  });
});
