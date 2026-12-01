import { afterEach, describe, expect, it } from 'vitest';
import { createTurnHarness, sseReply, textAnswer } from './helpers/mock-gemini.js';

const cleanups: Array<() => Promise<void>> = [];

afterEach(async () => {
  for (const fn of cleanups.splice(0)) {
    await fn();
  }
});

describe('failover & first-event timeout routing', () => {
  it('cuts a keep-alive-only / silent-before-first-event stream at firstEventTimeoutMs and fails over immediately with fallback', async () => {
    const openSockets: Array<{ destroy: () => void }> = [];
    const h = await createTurnHarness({
      defaultModel: 'gemini-3.8-flash',
      config: {
        fallbackModel: 'gemini-4-hydrogen',
        firstEventTimeoutMs: 250,
        requestTimeoutMs: 5000
      },
      handler: (res, n) => {
        if (n === 1) {
          res.writeHead(200, { 'Content-Type': 'text/event-stream' });
          // Open SSE with an empty/metadata chunk that emits neither text, thought, call nor finishReason
          res.write('data: {"modelVersion":"gemini-3.8-flash"}\r\n\r\n');
          if (res.socket) {
            openSockets.push(res.socket);
          }
          return;
        }
        sseReply(res, textAnswer(`Answer ${n}`), 'gemini-4-hydrogen');
      }
    });
    cleanups.push(async () => {
      for (const s of openSockets) {
        s.destroy();
      }
      await h.cleanup();
    });

    const p1 = await h.startPrompt('hi').result;
    expect(p1?.result).toMatchObject({ stopReason: 'end_turn' });
    expect(h.server.requests.map((r) => r.model)).toEqual(['gemini-3.8-flash', 'gemini-4-hydrogen']);

    const gap = h.server.requests[1]!.arrivedAt - h.server.requests[0]!.arrivedAt;
    expect(gap).toBeLessThan(1200);

    // While cooling down, next prompt goes straight to fallback
    const p2 = await h.startPrompt('again').result;
    expect(p2?.result).toMatchObject({ stopReason: 'end_turn' });
    expect(h.server.requests[2]!.model).toBe('gemini-4-hydrogen');
  });

  it('a stall on the fallback sends the next attempt to the primary [C5]', async () => {
    const h = await createTurnHarness({
      defaultModel: 'p',
      availableModels: ['p', 'f'],
      config: {
        fallbackModel: 'f',
        firstEventTimeoutMs: 200,
        requestTimeoutMs: 5000,
        maxRetries: 3
      },
      handler: (res, n) => {
        if (n === 1 || n === 2) {
          res.writeHead(503, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: { code: 503, message: 'unavailable', status: 'UNAVAILABLE' } }));
          return;
        }
        sseReply(res, textAnswer('Recovered on primary.'), 'p');
      }
    });
    cleanups.push(h.cleanup);

    const res = await h.startPrompt('test C5').result;
    expect(res?.result).toMatchObject({ stopReason: 'end_turn' });
    // Attempt 1 on p fails (503 unavailable) -> Attempt 2 on f fails (503 unavailable) -> Attempt 3 back on p succeeds!
    expect(h.server.requests.map((r) => r.model)).toEqual(['p', 'f', 'p']);
  });

  it('disables fallback on 404 / model_config and recovers on primary even during cooldown', async () => {
    const h = await createTurnHarness({
      defaultModel: 'p',
      availableModels: ['p', 'missing-fallback'],
      config: {
        fallbackModel: 'missing-fallback',
        firstEventTimeoutMs: 200,
        requestTimeoutMs: 5000,
        maxRetries: 2
      },
      handler: (res, n) => {
        if (n === 1) {
          res.writeHead(503, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: { code: 503, message: 'busy', status: 'UNAVAILABLE' } }));
          return;
        }
        if (n === 2) {
          res.writeHead(404, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: { code: 404, message: 'model not found', status: 'NOT_FOUND' } }));
          return;
        }
        sseReply(res, textAnswer('Primary answered.'), 'p');
      }
    });
    cleanups.push(h.cleanup);

    const res = await h.startPrompt('recover').result;
    expect(res?.result).toMatchObject({ stopReason: 'end_turn' });
    expect(h.server.requests.map((r) => r.model)).toEqual(['p', 'missing-fallback', 'p']);

    // Next turn still uses primary directly since fallback is permanently disabled
    await h.startPrompt('second').result;
    expect(h.server.requests[3]!.model).toBe('p');
  });

  it('aborts retry sleep immediately when session/cancel arrives', async () => {
    const h = await createTurnHarness({
      config: { maxRetries: 2 },
      handler: (res) => {
        res.writeHead(503, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: { code: 503, message: 'busy', status: 'UNAVAILABLE' } }));
      }
    });
    cleanups.push(h.cleanup);

    const p = h.startPrompt('hello');
    await new Promise((r) => setTimeout(r, 80));
    const t0 = Date.now();
    await h.cancel();
    const res = await p.result;
    expect(Date.now() - t0).toBeLessThan(800);
    expect(res?.result).toMatchObject({ stopReason: 'cancelled' });
  });
});
