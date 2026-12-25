/**
 * Buzz 1.x: nobody sees what the agent writes, and its turns name no event id, so a mention answered only in
 * text is asked to be posted with its send tool (src/buzz-app.ts). The prompts have the shape of
 * block/buzz-app 147bc99 (src/bundled/claude-code/prompt.ts, turnPrompt); the fake server behaves as its
 * tool server does.
 */

import { afterEach, describe, expect, it } from 'vitest';
import type { LoopConfig } from '../src/turn/model-call.js';
import { SEND_TOOL, startHttpMcpServer } from './helpers/http-mcp.js';
import { callAnswer, createTurnHarness, sseReply, textAnswer, type GeminiHandler } from './helpers/mock-gemini.js';

const NUDGE_HEADER = '[gemini-agent-acp: nothing posted]';
const CONTEXT = [
  '<context>',
  'Scope: thread',
  'Session scope: thread',
  'Channel: eval (#9c226580-3ba8-49cf-b5fe-25e9efaf838e)',
  '</context>'
].join('\n');
const MENTION = [
  CONTEXT,
  '<mention>\nThis turn delivers a mention or DM to you: the message right after this section. If it asked you ' +
    'something, you MUST reply with `send`.\n</mention>',
  `<buzz-event>\n${JSON.stringify({ id: 'ab'.repeat(32), content: '@Twin is the SIT run green?' })}\n</buzz-event>`
].join('\n\n');
// A plugin's wake has no mention, whatever its text holds. A session's first prompt may follow Buzz's system
// prompt, which names the tags in its text.
const WAKE = [
  'Only a mention or DM delivered to you asks you for something: the message right after a `<mention>` ' +
    'section, before its `<buzz-event>`.',
  CONTEXT,
  `<plugin-wake plugin="github">\nText:\nCI finished. Event ID: ${'ef'.repeat(32)}\n</plugin-wake>`
].join('\n\n');
const GIVEN_AGAIN = `${MENTION}\n\nNote: Your turn on this message stopped before it finished, because the app reloaded.`;
const STANDALONE = '<context>\nScope: standalone\nAgent: twin\n</context>\n\nCheck the build.';
const TOOLS = ['send', 'reply_in_subthread', 'edit', 'react'].map((name) => ({ ...SEND_TOOL, name }));

const cleanups: Array<() => Promise<void>> = [];

afterEach(async () => {
  for (const fn of cleanups.splice(0).reverse()) {
    await fn();
  }
});

/** A turn harness whose session has the tools of an HTTP MCP server, as Buzz 1.x hands them over. */
async function withBuzz(handler: GeminiHandler, config: Partial<LoopConfig> = {}, name = 'buzz') {
  const server = await startHttpMcpServer({ tools: TOOLS });
  cleanups.push(() => server.close());
  const h = await createTurnHarness({
    handler,
    config,
    mcpServers: [{ type: 'http', name, url: server.url, headers: server.headers }]
  });
  cleanups.push(h.cleanup);
  const nudges = (n: number): number =>
    h.server.requests[n]!.body.contents.filter((c) => c.parts[0]?.text?.startsWith(NUDGE_HEADER)).length;
  const posts = (): number => server.requests.filter((r) => r.rpcMethod === 'tools/call').length;
  return { ...h, nudges, posts };
}

const post = (name: string) => callAnswer([{ id: 'c1', name, args: { channel: 'eval', content: 'Green.' } }]);

describe('reply nudge under Buzz 1.x', () => {
  it('asks a mention answered only in text once to post it, and it posts', async () => {
    const h = await withBuzz((res, n) =>
      sseReply(res, n === 1 ? textAnswer('Green.') : n === 2 ? post('send') : textAnswer('Posted.'))
    );

    const res = await h.startPrompt(MENTION).result;

    expect(res?.result).toMatchObject({ stopReason: 'end_turn' });
    expect(h.server.requests).toHaveLength(3);
    const asked = h.server.requests[1]!.body.contents.at(-1)?.parts[0]?.text;
    expect(asked?.startsWith(NUDGE_HEADER)).toBe(true);
    expect(asked).toContain('If it needs no reply, stop without posting');
    expect(h.posts()).toBe(1);
  });

  it('does not ask a turn that posted with send, reply_in_subthread or edit', async () => {
    const posting = ['send', 'reply_in_subthread', 'edit'];
    const h = await withBuzz((res, n) =>
      sseReply(res, n % 2 === 1 ? post(posting[(n - 1) / 2]!) : textAnswer('Posted in the thread.'))
    );

    for (let i = 0; i < posting.length; i += 1) {
      await h.startPrompt(MENTION).result;
    }

    expect(h.server.requests).toHaveLength(6);
    expect(h.posts()).toBe(3);
    expect(h.nudges(5)).toBe(0);
  });

  it('asks once, however high ACP_REPLY_NUDGES is: a react posts nothing, and the turn may end so', async () => {
    const h = await withBuzz(
      (res, n) => sseReply(res, n === 1 ? post('react') : textAnswer('No reply needed.')),
      { replyNudges: 3 }
    );

    const res = await h.startPrompt(MENTION).result;

    expect(res?.result).toMatchObject({ stopReason: 'end_turn' });
    expect(h.server.requests).toHaveLength(3);
    expect(h.nudges(2)).toBe(1);
  });

  it('asks only a turn that waits for an answer', async () => {
    const h = await withBuzz((res) => sseReply(res, textAnswer('All good.')));

    for (const prompt of [WAKE, GIVEN_AGAIN, STANDALONE, 'Hello, what can you do?']) {
      await h.startPrompt(prompt).result;
    }

    expect(h.server.requests).toHaveLength(4);
    expect(h.nudges(3)).toBe(0);
  });

  it("does not ask without Buzz's own send tool", async () => {
    const h = await withBuzz((res) => sseReply(res, textAnswer('Green.')), {}, 'tasks');

    await h.startPrompt(MENTION).result;

    expect(h.server.requests).toHaveLength(1);
  });

  it('ends the wrap-up of a stopped turn at its send, so it is not posted twice', async () => {
    const h = await withBuzz(
      (res, n) =>
        sseReply(res, n === 1 ? callAnswer([{ id: 'c1', name: 'thread_read' }]) : n === 2 ? post('send') : textAnswer('Sent.')),
      { maxIterations: 1 }
    );

    const res = await h.startPrompt(MENTION).result;

    expect(res?.result).toMatchObject({ stopReason: 'max_turn_requests' });
    expect(h.server.requests).toHaveLength(2);
    expect(h.posts()).toBe(1);
  });

  it('still answers a model failure after a send as an error', async () => {
    const h = await withBuzz(
      (res, n) => {
        if (n === 1) {
          sseReply(res, post('send'));
          return;
        }
        res.writeHead(503, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: { code: 503, message: 'unavailable', status: 'UNAVAILABLE' } }));
      },
      { maxRetries: 0 }
    );

    const res = await h.startPrompt(MENTION).result;

    expect(res?.error).toMatchObject({ code: -32000 });
    expect(h.posts()).toBe(1);
  });
});
