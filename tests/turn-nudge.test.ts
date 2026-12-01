import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { TelemetryPort, TurnSpanPort } from '../src/ports.js';
import { callAnswer, createTurnHarness, sseReply, textAnswer } from './helpers/mock-gemini.js';

const EVENT_ID = 'ab'.repeat(32);
const CHANNEL = '9c226580-3ba8-49cf-b5fe-25e9efaf838e';
const BUZZ_PROMPT = [
  '[Context]',
  'Scope: channel',
  `Channel: eval-canary (#${CHANNEL})`,
  '[Buzz event: @mention]',
  `Event ID: ${EVENT_ID}`,
  `Channel: eval-canary (#${CHANNEL})`,
  'Kind: 9',
  `From: Elio (npub: npub1test, hex: ${'cd'.repeat(32)})`,
  'Content: @Twin please triage two findings'
].join('\n');
const NUDGE_HEADER = '[gemini-agent-acp: nothing posted]';
const ANSWER = 'Verdict: finding 1 is ok.';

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

describe('reply nudge (ACP_REPLY_NUDGES)', () => {
  it('nudges a Buzz turn ending in unposted text so the agent posts, and records reply nudges on turnSpan', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gemini-nudge-'));
    tempDirs.push(dir);
    const callLog = path.join(dir, 'calls.log');

    const recordReplyNudges = vi.fn();
    const turnSpan: TurnSpanPort = {
      startLlmSpan: () => ({
        recordRequest: () => undefined,
        recordAnswer: () => undefined,
        setAttributes: () => undefined,
        end: () => undefined
      }),
      startToolSpan: () => undefined,
      endToolSpan: () => undefined,
      recordSteer: () => undefined,
      recordWrapup: () => undefined,
      recordReplyNudges,
      end: () => undefined
    };
    const telemetry: TelemetryPort = {
      startTurnSpan: () => turnSpan,
      backgroundFlush: async () => undefined,
      shutdown: async () => undefined
    };

    const h = await createTurnHarness({
      mcpEnv: { MOCK_MCP_CALL_LOG: callLog },
      telemetry,
      handler: (res, n) => {
        if (n === 1) {
          sseReply(res, textAnswer(ANSWER));
          return;
        }
        if (n === 2) {
          sseReply(res, callAnswer([{ id: 'c2', name: 'reply', args: { reply_to: EVENT_ID, text: ANSWER } }]));
          return;
        }
        sseReply(res, textAnswer('Posted.'));
      }
    });
    cleanups.push(h.cleanup);

    const res = await h.startPrompt(BUZZ_PROMPT).result;
    expect(res?.result).toMatchObject({ stopReason: 'end_turn' });
    expect(h.server.requests).toHaveLength(3);
    expect(h.server.requests[1]!.body.contents.at(-1)?.parts[0]?.text?.startsWith(NUDGE_HEADER)).toBe(true);
    expect(fs.readFileSync(callLog, 'utf8').trim()).toBe('reply');
    expect(recordReplyNudges).toHaveBeenCalledWith(1);
  });

  it('does not nudge when already posted, when non-Buzz prompt, when answer empty, or at iteration limit', async () => {
    const hPosted = await createTurnHarness({
      handler: (res, n) =>
        sseReply(res, n === 1 ? callAnswer([{ id: 'c1', name: 'reply', args: { text: ANSWER } }]) : textAnswer('Done'))
    });
    cleanups.push(hPosted.cleanup);
    await hPosted.startPrompt(BUZZ_PROMPT).result;
    expect(hPosted.server.requests).toHaveLength(2);

    const hNonBuzz = await createTurnHarness({
      handler: (res) => sseReply(res, textAnswer('Plain reply'))
    });
    cleanups.push(hNonBuzz.cleanup);
    await hNonBuzz.startPrompt('Hello friend').result;
    expect(hNonBuzz.server.requests).toHaveLength(1);

    const hEmpty = await createTurnHarness({
      handler: (res) => sseReply(res, textAnswer(''))
    });
    cleanups.push(hEmpty.cleanup);
    await hEmpty.startPrompt(BUZZ_PROMPT).result;
    expect(hEmpty.server.requests).toHaveLength(1);

    const hLimit = await createTurnHarness({
      config: { maxIterations: 1, replyNudges: 1 },
      handler: (res) => sseReply(res, textAnswer(ANSWER))
    });
    cleanups.push(hLimit.cleanup);
    await hLimit.startPrompt(BUZZ_PROMPT).result;
    expect(hLimit.server.requests).toHaveLength(1);
  });

  it('honors ACP_REPLY_NUDGES=2 when model refuses to post across retries', async () => {
    const h = await createTurnHarness({
      config: { replyNudges: 2 },
      handler: (res) => sseReply(res, textAnswer(ANSWER))
    });
    cleanups.push(h.cleanup);

    const res = await h.startPrompt(BUZZ_PROMPT).result;
    expect(res?.result).toMatchObject({ stopReason: 'end_turn' });
    expect(h.server.requests).toHaveLength(3);
  });
});
