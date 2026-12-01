import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { MetricsPort, RunRecord } from '../src/ports.js';
import { orderCalls } from '../src/turn/tools.js';
import { callAnswer, createTurnHarness, sseReply, textAnswer } from './helpers/mock-gemini.js';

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

describe('turn recovery, tool ordering, thinking adjustment, and compaction', () => {
  it('a meeting_speak after a lookup runs immediately before the earliest lookup; responses keep call order [M10]', async () => {
    const lookups = new Set(['knowledge_search', 'knowledge_show', 'knowledge_evidence']);
    expect(orderCalls(['knowledge_search', 'knowledge_search', 'meeting_speak'], lookups)).toEqual([2, 0, 1]);
    expect(orderCalls(['meeting_screen_show', 'meeting_speak'], lookups)).toEqual([0, 1]);
    expect(orderCalls(['meeting_screen_show', 'knowledge_search', 'meeting_speak'], lookups)).toEqual([0, 2, 1]);
    expect(orderCalls(['knowledge_search', 'meeting_speak', 'meeting_wait'], lookups)).toEqual([1, 0, 2]);

    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gemini-order-'));
    tempDirs.push(dir);
    const callLog = path.join(dir, 'calls.log');
    const toolsJson = JSON.stringify([
      { name: 'knowledge_search', description: 'search', inputSchema: { type: 'object', properties: {} } },
      { name: 'meeting_speak', description: 'speak', inputSchema: { type: 'object', properties: {} } }
    ]);

    const h = await createTurnHarness({
      mcpEnv: { MOCK_MCP_TOOLS_JSON: toolsJson, MOCK_MCP_CALL_LOG: callLog },
      handler: (res, n) => {
        if (n === 1) {
          sseReply(
            res,
            callAnswer([
              { id: 'c_search', name: 'knowledge_search', args: { q: 'hi' } },
              { id: 'c_speak', name: 'meeting_speak', args: { text: 'Wait a sec' } }
            ])
          );
          return;
        }
        sseReply(res, textAnswer('Done.'));
      }
    });
    cleanups.push(h.cleanup);

    const res = await h.startPrompt('check').result;
    expect(res?.result).toMatchObject({ stopReason: 'end_turn' });
    const ran = fs.readFileSync(callLog, 'utf8').trim().split('\n').filter(Boolean);
    expect(ran).toEqual(['meeting_speak', 'knowledge_search']);

    const frParts = h.server.requests[1]!.body.contents[2]!.parts;
    expect(frParts.map((p) => p.functionResponse?.name)).toEqual(['knowledge_search', 'meeting_speak']);
  });

  it('one malformed answer in a long turn is retried on the fallback, then corrected, and the loop goes on [M3]', async () => {
    const h = await createTurnHarness({
      defaultModel: 'p',
      availableModels: ['p', 'f'],
      config: { fallbackModel: 'f', maxIterations: 40 },
      handler: (res, n) => {
        if (n === 20 || n === 21) {
          sseReply(res, [{ candidates: [{ finishReason: 'MALFORMED_FUNCTION_CALL' }] }], n === 20 ? 'p' : 'f');
          return;
        }
        if (n < 30) {
          sseReply(res, callAnswer([{ id: `c_${n}`, name: 'meeting_wait' }]), 'p');
          return;
        }
        sseReply(res, textAnswer('Finished long meeting.'), 'p');
      }
    });
    cleanups.push(h.cleanup);

    const res = await h.startPrompt('Start meeting').result;
    expect(res?.result).toMatchObject({ stopReason: 'end_turn' });
    expect(h.server.requests.map((r) => r.model).slice(19, 22)).toEqual(['p', 'f', 'p']);
    const lastUserText = h.server.requests[21]!.body.contents.at(-1)?.parts[0]?.text ?? '';
    expect(lastUserText).toMatch(/^\[gemini-agent-acp: your last answer was MALFORMED_FUNCTION_CALL/);
  });

  it('SAFETY on the first call rolls back and answers refusal; PUP_LIMITED_DISABLED is -32000 [M3]', async () => {
    const hSafety = await createTurnHarness({
      handler: (res, n) => {
        if (n === 1) {
          sseReply(res, [{ candidates: [{ finishReason: 'SAFETY' }] }]);
          return;
        }
        sseReply(res, textAnswer('Clean after refusal.'));
      }
    });
    cleanups.push(hSafety.cleanup);

    const rSafety = await hSafety.startPrompt('blocked').result;
    expect(rSafety?.result).toMatchObject({ stopReason: 'refusal' });
    await hSafety.startPrompt('normal').result;
    expect(hSafety.server.requests[1]!.body.contents).toEqual([{ role: 'user', parts: [{ text: 'normal' }] }]);

    const hPup = await createTurnHarness({
      handler: (res) => sseReply(res, [{ candidates: [{ finishReason: 'PUP_LIMITED_DISABLED' }] }])
    });
    cleanups.push(hPup.cleanup);

    const rPup = await hPup.startPrompt('hi').result;
    expect(rPup?.error).toEqual({ code: -32000, message: 'gemini: account limited (PUP_LIMITED_DISABLED)' });
  });

  it('exhausted 503 mid-turn commits completed steps and returns -32000 (or max_turn_requests if already posted)', async () => {
    const hUnposted = await createTurnHarness({
      config: { maxRetries: 1 },
      handler: (res, n) => {
        if (n === 1) {
          sseReply(res, callAnswer([{ id: 'c1', name: 'meeting_wait' }]));
          return;
        }
        if (n <= 3) {
          res.writeHead(503, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: { code: 503, message: 'temporarily unavailable', status: 'UNAVAILABLE' } }));
          return;
        }
        sseReply(res, textAnswer('Back online.'));
      }
    });
    cleanups.push(hUnposted.cleanup);

    const r1 = await hUnposted.startPrompt('step 1').result;
    expect(r1?.error).toMatchObject({ code: -32000 });
    await hUnposted.startPrompt('retry prompt').result;
    // Completed meeting_wait step was committed, not rolled back!
    expect(
      hUnposted.server.requests.at(-1)!.body.contents.some((c) => c.parts.some((p) => p.functionResponse?.name === 'meeting_wait'))
    ).toBe(true);

    const hPosted = await createTurnHarness({
      config: { maxRetries: 0 },
      handler: (res, n) => {
        if (n === 1) {
          sseReply(res, callAnswer([{ id: 'c1', name: 'reply', args: { text: 'posted' } }]));
          return;
        }
        res.writeHead(503, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: { code: 503, message: 'unavailable', status: 'UNAVAILABLE' } }));
      }
    });
    cleanups.push(hPosted.cleanup);

    const rPosted = await hPosted.startPrompt('post then crash').result;
    expect(rPosted?.result).toMatchObject({ stopReason: 'max_turn_requests' });
  });

  it('an unsupported thinking level is retried at once one level down, not counted as a retry [M2]', async () => {
    const records: RunRecord[] = [];
    const metrics: MetricsPort = {
      recordRun: (r) => records.push(r),
      recordToolDropped: vi.fn(),
      shutdown: async () => undefined
    };

    const h = await createTurnHarness({
      metrics,
      config: {
        maxRetries: 0, // Still retries! Unsupported thinking level does NOT consume GEMINI_MAX_RETRIES.
        thinking: { primary: { thinkingLevel: 'XHIGH', includeThoughts: true }, fallback: null }
      },
      handler: (res, n, req) => {
        if (n === 1) {
          expect(req.body.generationConfig?.thinkingConfig).toEqual({ thinkingLevel: 'XHIGH', includeThoughts: true });
          res.writeHead(400, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              error: { code: 400, message: 'Thinking level XHIGH is not supported for this model.', status: 'INVALID_ARGUMENT' }
            })
          );
          return;
        }
        expect(req.body.generationConfig?.thinkingConfig).toEqual({ thinkingLevel: 'HIGH', includeThoughts: true });
        sseReply(res, textAnswer('Worked at HIGH.'), 'gemini-4-argon-served');
      }
    });
    cleanups.push(h.cleanup);

    const res = await h.startPrompt('think').result;
    expect(res?.result).toMatchObject({ stopReason: 'end_turn' });
    expect(h.server.requests).toHaveLength(2);
    expect(records.at(-1)?.servedModel).toBe('gemini-4-argon-served');

    // Subsequent prompt remembers HIGH immediately without hitting 400 again.
    await h.startPrompt('next').result;
    expect(h.server.requests[2]!.body.generationConfig?.thinkingConfig).toEqual({
      thinkingLevel: 'HIGH',
      includeThoughts: true
    });
  });

  it('handles MAX_TOKENS/CONTINUATION with truncated calls (synthetic error) and thoughts-only (corrective notice)', async () => {
    const h = await createTurnHarness({
      handler: (res, n) => {
        if (n === 1) {
          sseReply(res, callAnswer([{ id: 'c1', name: 'meeting_wait', signature: '' }], 'MAX_TOKENS'));
          return;
        }
        if (n === 2) {
          sseReply(res, [{ candidates: [{ content: { role: 'model', parts: [{ thought: true, text: 'ponder' }] }, finishReason: 'CONTINUATION' }] }]);
          return;
        }
        sseReply(res, textAnswer('Completed cleanly.'));
      }
    });
    cleanups.push(h.cleanup);

    const res = await h.startPrompt('go').result;
    expect(res?.result).toMatchObject({ stopReason: 'end_turn' });
    expect(h.server.requests).toHaveLength(3);
    expect(h.server.requests[1]!.body.contents[1]!.parts[0]!.thoughtSignature).toBe('skip_thought_signature_validator');
    expect(h.server.requests[1]!.body.contents[2]!.parts[0]!.functionResponse?.response).toMatchObject({
      error: expect.stringContaining('truncated')
    });
    expect(h.server.requests[2]!.body.contents.at(-1)?.parts[0]?.text).toMatch(/^\[gemini-agent-acp: your last answer was CONTINUATION/);
  });

  it('the window cuts the stored history between steps of one turn [C2]', async () => {
    const h = await createTurnHarness({
      config: { maxHistoryUnits: 2 },
      handler: (res, n) => {
        // N = 2, S = max(2, floor(2/2)) = 2 -> cuts when units > 4 (i.e. at 5 units down to 2 units).
        if (n <= 5) {
          sseReply(res, callAnswer([{ id: `c_${n}`, name: 'meeting_wait' }]));
          return;
        }
        sseReply(res, textAnswer('Compacted done.'));
      }
    });
    cleanups.push(h.cleanup);

    const res = await h.startPrompt('long call').result;
    expect(res?.result).toMatchObject({ stopReason: 'end_turn' });
    // Before request 6 (after 5 steps completed), history had 5 units > 2 + 2 = 4, so it compacted to 2 units (anchor unit 1 + latest unit 5 => 1 user prompt + 4 model/fr turns = 5 contents).
    expect(h.server.requests[5]!.body.contents).toHaveLength(5);
  });

  it('preserves session thinking_level and default override when switching active model to GEMINI_FALLBACK_MODEL', async () => {
    const h = await createTurnHarness({
      defaultModel: 'gemini-3.8-flash',
      availableModels: ['gemini-3.8-flash', 'gemini-4-hydrogen'],
      config: {
        fallbackModel: 'gemini-4-hydrogen',
        thinking: {
          primary: { thinkingLevel: 'LOW', includeThoughts: false },
          fallback: { thinkingLevel: 'HIGH', includeThoughts: false }
        }
      },
      handler: (res) => sseReply(res, textAnswer('ok'), 'gemini-4-hydrogen')
    });
    cleanups.push(h.cleanup);

    await h.router.handle({
      jsonrpc: '2.0',
      id: 901,
      method: 'session/set_model',
      params: { sessionId: 'test-session', modelId: 'gemini-4-hydrogen' }
    });
    await h.router.handle({
      jsonrpc: '2.0',
      id: 902,
      method: 'session/set_config_option',
      params: { sessionId: 'test-session', configId: 'thinking_level', value: 'MEDIUM' }
    });
    await h.startPrompt('use medium').result;
    expect(h.server.requests[0]!.model).toBe('gemini-4-hydrogen');
    expect(h.server.requests[0]!.body.generationConfig?.thinkingConfig).toEqual({ thinkingLevel: 'MEDIUM' });

    await h.router.handle({
      jsonrpc: '2.0',
      id: 903,
      method: 'session/set_config_option',
      params: { sessionId: 'test-session', configId: 'thinking_level', value: 'default' }
    });
    await h.startPrompt('use model default').result;
    expect(h.server.requests[1]!.body.generationConfig?.thinkingConfig).toBeUndefined();
  });

  it('stops after one corrective retry on repeated thoughts-only MAX_TOKENS/CONTINUATION instead of looping to maxIterations', async () => {
    const h = await createTurnHarness({
      config: { maxIterations: 20 },
      handler: (res) => {
        sseReply(res, [
          { candidates: [{ content: { role: 'model', parts: [{ thought: true, text: 'thinking' }] }, finishReason: 'MAX_TOKENS' }] }
        ]);
      }
    });
    cleanups.push(h.cleanup);

    const res = await h.startPrompt('ponder forever').result;
    expect(res?.result).toMatchObject({ stopReason: 'max_tokens' });
    expect(h.server.requests).toHaveLength(2);
  });

  it('drops unanswered wrap-up notice from session history if wrap-up ends in thoughts-only MAX_TOKENS', async () => {
    const h = await createTurnHarness({
      config: { maxIterations: 1, wrapupIterations: 1 },
      handler: (res, n) => {
        if (n === 1) {
          sseReply(res, callAnswer([{ id: 'c1', name: 'meeting_wait' }]));
          return;
        }
        if (n === 2) {
          sseReply(res, [{ candidates: [{ content: { role: 'model', parts: [{ thought: true, text: 'thinking' }] }, finishReason: 'MAX_TOKENS' }] }]);
          return;
        }
        sseReply(res, textAnswer('Next turn works.'));
      }
    });
    cleanups.push(h.cleanup);

    const r1 = await h.startPrompt('step limit').result;
    expect(r1?.result).toMatchObject({ stopReason: 'max_turn_requests' });

    const r2 = await h.startPrompt('next').result;
    expect(r2?.result).toMatchObject({ stopReason: 'end_turn' });
    const historyTexts = h.server.requests[2]!.body.contents.flatMap((c) => c.parts.map((p) => p.text ?? ''));
    expect(historyTexts.some((t) => t.includes('this turn is being stopped'))).toBe(false);
  });
});
