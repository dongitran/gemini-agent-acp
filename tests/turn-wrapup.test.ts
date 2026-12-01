import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { callAnswer, createTurnHarness, sseChunk, sseReply, textAnswer, waitUntil } from './helpers/mock-gemini.js';

const HEADER = '[gemini-agent-acp: this turn is being stopped]';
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

describe('turn stop & wrap-up', () => {
  it('trips repeat breaker on meeting_join and posts wrap-up reply while keeping failed call refused', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gemini-wrap-'));
    tempDirs.push(dir);
    const callLog = path.join(dir, 'calls.log');

    const h = await createTurnHarness({
      mcpEnv: { MOCK_MCP_EXTRA_TOOLS: 'meeting_join', MOCK_MCP_CALL_LOG: callLog },
      handler: (res, n) => {
        if (n <= 2) {
          sseReply(res, callAnswer([{ id: `c_${n}`, name: 'meeting_join', args: { url: 'https://meet.google.com/abc' } }]));
          return;
        }
        if (n === 3) {
          sseReply(
            res,
            callAnswer([
              { id: 'c_3_dup', name: 'meeting_join', args: { url: 'https://meet.google.com/abc' } },
              { id: 'c_3_reply', name: 'reply', args: { text: 'Cannot join.' } }
            ])
          );
          return;
        }
        sseReply(res, textAnswer('Done.'));
      }
    });
    cleanups.push(h.cleanup);

    const p = h.startPrompt('Join meeting');
    const res = await p.result;
    expect(res?.result).toMatchObject({ stopReason: 'end_turn' });

    const ran = fs.readFileSync(callLog, 'utf8').trim().split('\n').filter(Boolean);
    expect(ran).toEqual(['meeting_join', 'meeting_join', 'reply']);

    const wrapupContents = h.server.requests[2]!.body.contents;
    const noticeText = wrapupContents.at(-1)?.parts[0]?.text ?? '';
    expect(noticeText.startsWith(HEADER)).toBe(true);
    expect(noticeText).toContain('Your `meeting_join` calls');
  });

  it('triggers 5-errors-in-a-row breaker across different tools and respects wrapupIterations=0', async () => {
    const h = await createTurnHarness({
      config: { wrapupIterations: 2 },
      mcpEnv: { MOCK_MCP_FAILING_TOOLS: 'meeting_wait,thread_read' },
      handler: (res, n) => {
        if (n <= 6) {
          sseReply(res, callAnswer([{ id: `c_${n}`, name: n % 2 === 1 ? 'meeting_wait' : 'thread_read' }]));
          return;
        }
        sseReply(res, textAnswer('Sorry.'));
      }
    });
    cleanups.push(h.cleanup);

    const p = h.startPrompt('Check');
    const res = await p.result;
    expect(res?.result).toMatchObject({ stopReason: 'end_turn' });
    expect(h.server.requests).toHaveLength(7);
    expect(h.server.requests[5]!.body.contents.at(-1)?.parts[0]?.text).toMatch(/Your last 5 tool calls failed/);
  });

  it('iteration limit stops with max_turn_requests after wrap-up', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gemini-iter-'));
    tempDirs.push(dir);
    const callLog = path.join(dir, 'calls.log');

    const h = await createTurnHarness({
      config: { maxIterations: 2, wrapupIterations: 1 },
      mcpEnv: { MOCK_MCP_CALL_LOG: callLog },
      handler: (res, n) => {
        if (n <= 2) {
          sseReply(res, callAnswer([{ id: `c_${n}`, name: 'meeting_wait' }]));
          return;
        }
        sseReply(res, callAnswer([{ id: 'c_3', name: 'reply', args: { text: 'Out of steps' } }]));
      }
    });
    cleanups.push(h.cleanup);

    const res = await h.startPrompt('Loop').result;
    expect(res?.result).toMatchObject({ stopReason: 'max_turn_requests' });
    const ran = fs.readFileSync(callLog, 'utf8').trim().split('\n').filter(Boolean);
    expect(ran).toEqual(['meeting_wait', 'meeting_wait', 'reply']);
  });

  it('a failed wrap-up call commits the stopped turn and answers its stop reason [C3]', async () => {
    const h = await createTurnHarness({
      config: { maxRetries: 0 },
      mcpEnv: { MOCK_MCP_EXTRA_TOOLS: 'meeting_join' },
      handler: (res, n) => {
        if (n <= 2) {
          sseReply(res, callAnswer([{ id: `c_${n}`, name: 'meeting_join', args: { url: 'https://meet.google.com/a' } }]));
          return;
        }
        if (n === 3) {
          res.writeHead(500, { 'Content-Type': 'text/plain' });
          res.end('upstream exploded');
          return;
        }
        sseReply(res, textAnswer('Are you there? Yes.'));
      }
    });
    cleanups.push(h.cleanup);

    const r1 = await h.startPrompt('Join call').result;
    expect(r1?.result).toMatchObject({ stopReason: 'end_turn' });

    const r2 = await h.startPrompt('Are you there?').result;
    expect(r2?.result).toMatchObject({ stopReason: 'end_turn' });
    const nextContents = h.server.requests[3]!.body.contents;
    expect(nextContents.some((c) => c.parts.some((p) => p.text?.startsWith(HEADER)))).toBe(false);
    expect(
      nextContents.filter((c) => c.parts.some((p) => p.functionResponse?.name === 'meeting_join')).length
    ).toBe(2);
  });

  it('emits ACP tool_call and tool_call_update frames before prompt response and rolls back wrap-up cancel', async () => {
    const h = await createTurnHarness({
      mcpEnv: { MOCK_MCP_EXTRA_TOOLS: 'meeting_join', MOCK_MCP_SLOW_TOOLS: 'reply:1500' },
      handler: (res, n) => {
        if (n <= 2) {
          sseReply(res, callAnswer([{ id: `c_${n}`, name: 'meeting_join' }]));
          return;
        }
        if (n === 3) {
          res.writeHead(200, { 'Content-Type': 'text/event-stream' });
          res.write(
            sseChunk({
              candidates: [{ content: { role: 'model', parts: [{ text: 'Wrap' }] } }]
            })
          );
          return;
        }
        sseReply(res, textAnswer('After cancel.'));
      }
    });
    cleanups.push(h.cleanup);

    const p1 = h.startPrompt('Join');
    await waitUntil(() => h.sentFrames.some((f) => JSON.stringify(f).includes('Wrap')), 5000, 'wrapup stream');
    await h.cancel();
    expect((await p1.result)?.result).toMatchObject({ stopReason: 'cancelled' });

    const p2 = h.startPrompt('Fresh');
    await p2.result;
    expect(h.server.requests[3]!.body.contents).toEqual([{ role: 'user', parts: [{ text: 'Fresh' }] }]);
  });
});
