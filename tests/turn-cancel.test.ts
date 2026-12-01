import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { callAnswer, createTurnHarness, sseChunk, sseReply, textAnswer, waitUntil } from './helpers/mock-gemini.js';

const cleanups: Array<() => Promise<void>> = [];
const tempDirs: string[] = [];

afterEach(async () => {
  for (const fn of cleanups.splice(0)) {
    await fn();
  }
  for (const d of tempDirs.splice(0)) {
    fs.rmSync(d, { recursive: true, force: true });
  }
});

describe('turn cancellation (session/cancel)', () => {
  it('cancels a streaming model response quickly, rolls back history, and starts next turn clean', async () => {
    const h = await createTurnHarness({
      handler: (res, n) => {
        if (n === 1) {
          res.writeHead(200, { 'Content-Type': 'text/event-stream' });
          res.write(sseChunk({ candidates: [{ content: { role: 'model', parts: [{ text: 'Partial' }] } }] }));
          return;
        }
        sseReply(res, textAnswer('Clean.'));
      }
    });
    cleanups.push(h.cleanup);

    const p1 = h.startPrompt('hello');
    await waitUntil(() => h.sentFrames.some((f) => JSON.stringify(f).includes('Partial')), 5000, 'partial chunk');
    const t0 = Date.now();
    await h.cancel();
    const r1 = await p1.result;
    expect(Date.now() - t0).toBeLessThan(2000);
    expect(r1?.result).toMatchObject({ stopReason: 'cancelled' });

    const p2 = h.startPrompt('again');
    await p2.result;
    expect(h.server.requests[1]!.body.contents).toEqual([{ role: 'user', parts: [{ text: 'again' }] }]);
  });

  it('cancels during a slow tool call without running remaining parallel calls', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gemini-cancel-'));
    tempDirs.push(dir);
    const callLog = path.join(dir, 'calls.log');

    const h = await createTurnHarness({
      mcpEnv: { MOCK_MCP_SLOW_TOOLS: 'meeting_wait:4000', MOCK_MCP_CALL_LOG: callLog },
      handler: (res) => {
        sseReply(
          res,
          callAnswer([
            { id: 'c_w', name: 'meeting_wait' },
            { id: 'c_r', name: 'reply', args: { text: 'should never run' } }
          ])
        );
      }
    });
    cleanups.push(h.cleanup);

    const p = h.startPrompt('run tools');
    await waitUntil(
      () =>
        h.sentFrames.some((f) => JSON.stringify(f).includes('c_w')) &&
        fs.existsSync(callLog) &&
        fs.readFileSync(callLog, 'utf8').includes('meeting_wait'),
      5000,
      'c_w start on MCP server'
    );
    const t0 = Date.now();
    await h.cancel();
    const res = await p.result;
    expect(Date.now() - t0).toBeLessThan(2000);
    expect(res?.result).toMatchObject({ stopReason: 'cancelled' });

    const ran = fs.readFileSync(callLog, 'utf8').trim().split('\n').filter(Boolean);
    expect(ran).toEqual(['meeting_wait']);
    expect(h.sentFrames.some((f) => JSON.stringify(f).includes('c_r'))).toBe(false);
  });

  it('answers cancelled during slow tools/list without calling the model', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gemini-list-'));
    tempDirs.push(dir);
    const listLog = path.join(dir, 'lists.log');

    const h = await createTurnHarness({
      mcpEnv: { MOCK_MCP_SLOW_LIST: '5000', MOCK_MCP_LIST_LOG: listLog },
      handler: (res) => sseReply(res, textAnswer('Never called'))
    });
    cleanups.push(h.cleanup);

    const p = h.startPrompt('hello');
    await waitUntil(() => fs.existsSync(listLog), 5000, 'tools/list');
    await h.cancel();
    const res = await p.result;
    expect(res?.result).toMatchObject({ stopReason: 'cancelled' });
    expect(h.server.requests).toHaveLength(0);
  });

  it('a cancel during the last tool call answers cancelled, not max_turn_requests [C4]', async () => {
    const h = await createTurnHarness({
      config: { maxIterations: 1 },
      mcpEnv: { MOCK_MCP_SLOW_TOOLS: 'meeting_wait:4000' },
      handler: (res) => sseReply(res, callAnswer([{ id: 'c1', name: 'meeting_wait' }]))
    });
    cleanups.push(h.cleanup);

    const p = h.startPrompt('last iter');
    await waitUntil(() => h.sentFrames.some((f) => JSON.stringify(f).includes('c1')), 5000, 'c1 started');
    await h.cancel();
    const res = await p.result;
    expect(res?.result).toMatchObject({ stopReason: 'cancelled' });
    expect(JSON.stringify(h.sentFrames)).not.toContain('iteration limit');
  });

  it('refuses steering arriving right after session/cancel with promptRequired', async () => {
    const h = await createTurnHarness({
      handler: (res) => {
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        res.write(sseChunk({ candidates: [{ content: { role: 'model', parts: [{ text: 'Partial' }] } }] }));
      }
    });
    cleanups.push(h.cleanup);

    const p = h.startPrompt('hi');
    await waitUntil(() => h.sentFrames.some((f) => JSON.stringify(f).includes('Partial')), 5000, 'partial');
    await h.cancel();
    const steerRes = await h.steer('after cancel');
    expect(steerRes).toEqual({ outcome: 'promptRequired', reason: 'turnCancelled' });
    expect((await p.result)?.result).toMatchObject({ stopReason: 'cancelled' });
  });
});
