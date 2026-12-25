import { describe, expect, it } from 'vitest';
import {
  MissingApiKeyError,
  ModelHttpError,
  ModelTimeoutError,
  classifyGeminiError,
  isHistoryShapeMessage,
  parseRetryDelayMs,
  retryDelayMs,
  unsupportedThinkingLevel,
} from '../src/gemini/errors.js';
import { FirstEventTimeoutError, ModelEmptyStreamError, StreamReadTimeoutError } from '../src/gemini/sse.js';

describe('Gemini error classification [M5]', () => {
  it.each([
    [
      new ModelHttpError(400, 'API key not valid. Please pass a valid API key.', {
        status: 'INVALID_ARGUMENT',
        reason: 'API_KEY_INVALID',
      }),
      'auth',
      false,
      false,
    ],
    [
      new ModelHttpError(429, 'You exceeded your current quota', {
        status: 'RESOURCE_EXHAUSTED',
        retryDelayMs: 35_000,
      }),
      'quota',
      true,
      true,
    ],
    [
      new ModelHttpError(503, 'This model is currently experiencing high demand.', { status: 'UNAVAILABLE' }),
      'unavailable',
      true,
      true,
    ],
    [new ModelHttpError(500, 'Internal error encountered.', { status: 'INTERNAL' }), 'server', true, false],
    [
      new ModelHttpError(400, 'Please ensure that function response turn comes immediately after a function call turn.'),
      'history_invalid',
      false,
      false,
    ],
    [
      new ModelHttpError(400, 'Please ensure that function call turn comes immediately after a user turn.'),
      'history_invalid',
      false,
      false,
    ],
    [
      new ModelHttpError(400, 'Function call is missing a thought_signature in functionCall parts.'),
      'history_invalid',
      false,
      false,
    ],
    [
      new ModelHttpError(400, 'Thinking level XHIGH is not supported for this model. Please retry with other thinking level.'),
      'model_config',
      false,
      false,
    ],
    [
      new ModelHttpError(400, 'Budget 0 is invalid. This model only works in thinking mode.'),
      'model_config',
      false,
      false,
    ],
    [
      new ModelHttpError(404, 'This model models/gemini-2.5-flash is no longer available to new users.'),
      'model_config',
      false,
      false,
    ],
    [new ModelHttpError(400, 'Request contains an invalid argument.'), 'bad_request', false, false],
    [new FirstEventTimeoutError(15_000, 15_000), 'stall', true, true],
    [new ModelEmptyStreamError(), 'stall', true, true],
    [new StreamReadTimeoutError(90_000), 'timeout', true, false],
    [new ModelTimeoutError(90_000), 'timeout', true, false],
    [Object.assign(new TypeError('fetch failed'), { cause: { code: 'ECONNRESET' } }), 'network', true, false],
    [Object.assign(new TypeError('terminated'), { cause: { code: 'UND_ERR_BODY_TIMEOUT' } }), 'network', true, false],
    [new MissingApiKeyError(), 'auth', false, false],
    [new Error('unrelated boom'), 'other', false, false],
  ])('%s → %s', (err, errorClass, retryable, failover) => {
    expect(classifyGeminiError(err)).toMatchObject({ errorClass, retryable, failover });
  });

  it('reads google.rpc.RetryInfo retryDelay strings', () => {
    expect(parseRetryDelayMs([{ '@type': 'type.googleapis.com/google.rpc.RetryInfo', retryDelay: '35s' }])).toBe(
      35_000,
    );
    expect(parseRetryDelayMs([{ '@type': 'type.googleapis.com/google.rpc.RetryInfo', retryDelay: '1.25s' }])).toBe(
      1_250,
    );
    expect(parseRetryDelayMs([{ '@type': 'other' }])).toBeUndefined();
  });

  it('parses unsupported thinking level messages and history shape messages', () => {
    expect(
      unsupportedThinkingLevel('Thinking level XHIGH is not supported for this model. Please retry with other thinking level.'),
    ).toBe('XHIGH');
    expect(unsupportedThinkingLevel('Thinking level minimal is not supported.')).toBe('MINIMAL');
    expect(unsupportedThinkingLevel('Random 400 error')).toBeNull();
    expect(isHistoryShapeMessage('Please ensure that function response turn comes immediately after a function call turn.')).toBe(
      true,
    );
    expect(isHistoryShapeMessage('Request contains an invalid argument.')).toBe(false);
  });

  it('computes exponential backoff delays matching the reference', () => {
    expect([retryDelayMs(1), retryDelayMs(2), retryDelayMs(3)]).toEqual([1_000, 2_000, 4_000]);
  });
});
