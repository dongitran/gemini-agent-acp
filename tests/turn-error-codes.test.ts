import type http from 'node:http';
import { afterEach, describe, expect, it } from 'vitest';
import { callAnswer, createTurnHarness, sseReply, type GeminiHandler } from './helpers/mock-gemini.js';

const cleanups: Array<() => Promise<void>> = [];

afterEach(async () => {
  for (const fn of cleanups.splice(0)) {
    await fn();
  }
});

function failWith(status: number, apiStatus: string, message: string, reason?: string) {
  return (res: http.ServerResponse) => {
    res.writeHead(status, { 'Content-Type': 'application/json' });
    const details = reason === undefined ? {} : { details: [{ reason }] };
    res.end(JSON.stringify({ error: { code: status, message, status: apiStatus, ...details } }));
  };
}

async function failedTurn(handler: GeminiHandler, config: Parameters<typeof createTurnHarness>[0]['config'] = {}) {
  const h = await createTurnHarness({ handler, config: { maxRetries: 0, ...config } });
  cleanups.push(h.cleanup);
  const reply = await h.startPrompt('hi').result;
  return reply?.error as { code: number; message: string } | undefined;
}

// ACP reads -32000 as "authentication required": Buzz 1.x then asks its owner to sign in and restarts the adapter.
describe('the JSON-RPC code of a failed turn', () => {
  it.each([
    ['an overloaded model', failWith(503, 'UNAVAILABLE', 'The model is overloaded.'), 'overloaded'],
    ['a spent quota', failWith(429, 'RESOURCE_EXHAUSTED', 'You exceeded your current quota.'), 'quota'],
    ['a server error', failWith(500, 'INTERNAL', 'Internal error encountered.'), 'Internal error'],
    ['a refused request', failWith(400, 'INVALID_ARGUMENT', 'Request contains an invalid argument.'), 'invalid argument'],
    ['a missing model', failWith(404, 'NOT_FOUND', 'This model is not found.'), 'not found'],
    ['a dropped connection', (res: http.ServerResponse) => void res.socket?.destroy(), 'fetch failed']
  ])('is -32603 for %s', async (_what, handler, reason) => {
    const error = await failedTurn(handler);
    expect(error?.code).toBe(-32603);
    expect(error?.message).toContain(reason);
  });

  it('is -32603 for a GEMINI_BASE_URL the adapter refuses', async () => {
    const error = await failedTurn(() => undefined, { baseUrl: null, baseUrlError: 'Refusing GEMINI_BASE_URL' });
    expect(error).toEqual({ code: -32603, message: 'gemini: Refusing GEMINI_BASE_URL' });
  });

  it.each([
    ['is not valid', failWith(400, 'INVALID_ARGUMENT', 'API key not valid. Please pass a valid API key.', 'API_KEY_INVALID')],
    ['is not authenticated', failWith(401, 'UNAUTHENTICATED', 'Request had invalid authentication credentials.')],
    ['has no permission', failWith(403, 'PERMISSION_DENIED', 'The caller does not have permission.')]
  ])('is -32000 when the API key %s', async (_what, handler) => {
    expect((await failedTurn(handler))?.code).toBe(-32000);
  });

  it('is -32000 when no API key is set', async () => {
    expect(await failedTurn(() => undefined, { apiKey: null })).toEqual({
      code: -32000,
      message: 'gemini: GEMINI_API_KEY is not set'
    });
  });

  it('is -32000 when the key is refused after a tool step', async () => {
    const error = await failedTurn((res, n) => {
      if (n === 1) {
        sseReply(res, callAnswer([{ id: 'c1', name: 'meeting_wait' }]));
        return;
      }
      failWith(401, 'UNAUTHENTICATED', 'Request had invalid authentication credentials.')(res);
    });
    expect(error?.code).toBe(-32000);
  });
});
