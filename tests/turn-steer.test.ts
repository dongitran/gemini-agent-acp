import { afterEach, describe, expect, it } from 'vitest';
import { createTurnHarness, sseChunk, sseReply, callAnswer, textAnswer, waitUntil } from './helpers/mock-gemini.js';

const cleanups: Array<() => Promise<void>> = [];

afterEach(async () => {
  for (const fn of cleanups.splice(0)) {
    await fn();
  }
});

describe('turn steering (_session/steering)', () => {
  it('injects a steer arriving during a slow tool call after its functionResponse turn', async () => {
    const h = await createTurnHarness({
      mcpEnv: { MOCK_MCP_SLOW_TOOLS: 'meeting_wait:400' },
      handler: (res, n) => {
        if (n === 1) {
          sseReply(res, callAnswer([{ id: 'c1', name: 'meeting_wait' }]));
          return;
        }
        sseReply(res, textAnswer('Yes.'));
      }
    });
    cleanups.push(h.cleanup);

    const p = h.startPrompt('Start');
    await waitUntil(
      () =>
        h.sentFrames.some(
          (f) => f.method === 'session/update' && (f.params as { update?: { sessionUpdate?: string } })?.update?.sessionUpdate === 'tool_call'
        ),
      5000,
      'tool_call notification'
    );

    const steerRes = await h.steer('Are you there?');
    expect(steerRes).toEqual({ outcome: 'injected' });

    const reply = await p.result;
    expect(reply?.result).toMatchObject({ stopReason: 'end_turn' });
    expect(h.server.requests).toHaveLength(2);
    const secondReq = h.server.requests[1]!.body.contents;
    expect(secondReq.map((c) => c.role)).toEqual(['user', 'model', 'user', 'user']);
    expect(secondReq.at(-1)?.parts[0]?.text).toBe('[New message — arrived while you were working]\nAre you there?');
  });

  it('gives a steer arriving while the final answer streams one more call within iteration budget', async () => {
    let release!: () => void;
    const gate = new Promise<void>((r) => {
      release = r;
    });

    const h = await createTurnHarness({
      handler: (res, n) => {
        if (n === 1) {
          res.writeHead(200, { 'Content-Type': 'text/event-stream' });
          res.write(sseChunk({ candidates: [{ content: { role: 'model', parts: [{ text: 'Bye' }] } }] }));
          void gate.then(() => {
            res.write(
              sseChunk({
                candidates: [{ content: { role: 'model', parts: [{ text: '.' }] }, finishReason: 'STOP' }],
                usageMetadata: { promptTokenCount: 5, candidatesTokenCount: 2, totalTokenCount: 7 }
              })
            );
            res.end();
          });
          return;
        }
        sseReply(res, textAnswer('Still here.'));
      }
    });
    cleanups.push(h.cleanup);

    const p = h.startPrompt('Hello');
    await waitUntil(
      () => h.sentFrames.some((f) => JSON.stringify(f).includes('Bye')),
      5000,
      'partial text'
    );
    expect(await h.steer('Wait one more question')).toEqual({ outcome: 'injected' });
    release();

    const reply = await p.result;
    expect(reply?.result).toMatchObject({ stopReason: 'end_turn' });
    expect(h.server.requests).toHaveLength(2);
    expect(h.server.requests[1]!.body.contents.map((c) => c.role)).toEqual(['user', 'model', 'user']);
  });

  it('a steer that arrived during the last allowed call reaches the next prompt [C1]', async () => {
    let release!: () => void;
    const gate = new Promise<void>((r) => {
      release = r;
    });

    const h = await createTurnHarness({
      config: { maxIterations: 1 },
      handler: (res, n) => {
        if (n === 1) {
          res.writeHead(200, { 'Content-Type': 'text/event-stream' });
          res.write(sseChunk({ candidates: [{ content: { role: 'model', parts: [{ text: 'done' }] } }] }));
          void gate.then(() => {
            res.write(
              sseChunk({
                candidates: [{ content: { role: 'model', parts: [{ text: '!' }] }, finishReason: 'STOP' }]
              })
            );
            res.end();
          });
          return;
        }
        sseReply(res, textAnswer('Next reply.'));
      }
    });
    cleanups.push(h.cleanup);

    const p1 = h.startPrompt('First');
    await waitUntil(() => h.sentFrames.some((f) => JSON.stringify(f).includes('done')), 5000, 'stream partial');
    expect(await h.steer('also Berlin')).toEqual({ outcome: 'injected' });
    release();

    const res1 = await p1.result;
    expect(res1?.result).toMatchObject({ stopReason: 'end_turn' });

    const p2 = h.startPrompt('next');
    await p2.result;

    const allTexts = h.server.requests.at(-1)!.body.contents.flatMap((c) => c.parts.map((pt) => pt.text ?? ''));
    expect(allTexts.some((t) => t.includes('also Berlin'))).toBe(true);
  });

  it('a steer arriving during the breaker wrap-up last tool call goes before the wrap-up notice', async () => {
    const h = await createTurnHarness({
      mcpEnv: { MOCK_MCP_EXTRA_TOOLS: 'meeting_join', MOCK_MCP_SLOW_TOOLS: 'meeting_join:400' },
      handler: (res, n) => {
        if (n <= 2) {
          sseReply(res, callAnswer([{ id: `c_${n}`, name: 'meeting_join', args: { url: 'https://meet.google.com/a-b-c' } }]));
          return;
        }
        sseReply(res, textAnswer('Sorry.'));
      }
    });
    cleanups.push(h.cleanup);

    const p = h.startPrompt('Join');
    await waitUntil(
      () =>
        h.sentFrames.filter(
          (f) => f.method === 'session/update' && (f.params as { update?: { sessionUpdate?: string } })?.update?.sessionUpdate === 'tool_call'
        ).length === 2,
      5000,
      'second join tool call'
    );
    expect(await h.steer('Did it work?')).toEqual({ outcome: 'injected' });
    const res = await p.result;
    expect(res?.result).toMatchObject({ stopReason: 'end_turn' });

    const wrapupReq = h.server.requests[2]!.body.contents;
    expect(wrapupReq.at(-2)?.parts[0]?.text).toContain('Did it work?');
    expect(wrapupReq.at(-1)?.parts[0]?.text).toMatch(/^\[gemini-agent-acp: this turn is being stopped\]/);
  });

  it('drops a steer on a turn that gets cancelled before its next call', async () => {
    const h = await createTurnHarness({
      mcpEnv: { MOCK_MCP_SLOW_TOOLS: 'meeting_wait:2000' },
      handler: (res, n) => {
        if (n === 1) {
          sseReply(res, callAnswer([{ id: 'c1', name: 'meeting_wait' }]));
          return;
        }
        sseReply(res, textAnswer('Clean restart.'));
      }
    });
    cleanups.push(h.cleanup);

    const p1 = h.startPrompt('Join call');
    await waitUntil(
      () =>
        h.sentFrames.some(
          (f) => f.method === 'session/update' && (f.params as { update?: { sessionUpdate?: string } })?.update?.sessionUpdate === 'tool_call'
        ),
      5000,
      'tool_call'
    );
    expect(await h.steer('Drop me')).toEqual({ outcome: 'injected' });
    await h.cancel();
    expect((await p1.result)?.result).toMatchObject({ stopReason: 'cancelled' });

    const p2 = h.startPrompt('Hello again');
    await p2.result;
    expect(h.server.requests[1]!.body.contents).toEqual([{ role: 'user', parts: [{ text: 'Hello again' }] }]);
  });
});
