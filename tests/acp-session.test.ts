import { describe, expect, it } from 'vitest';
import { SessionState } from '../src/acp/session.js';
import { TurnUsage } from '../src/acp/usage.js';

function makeSession(): SessionState {
  return new SessionState({
    id: 'sess-1',
    model: 'gemini-3.8-flash',
    thinkingLevel: 'LOW',
    systemInstruction: 'You are helpful.'
  });
}

describe('SessionState', () => {
  it('commits when not cancelled and throws on commit after cancelRequested [C4]', () => {
    const s = makeSession();
    s.contents.push({ role: 'user', parts: [{ text: 'hi' }] });
    s.currentPromptIndex = 0;
    s.takeSnapshot();

    s.contents.push({ role: 'model', parts: [{ text: 'hello' }] });
    s.commit();
    expect(s.contents).toHaveLength(2);

    s.takeSnapshot();
    s.contents.push({ role: 'user', parts: [{ text: 'more' }] });
    s.currentPromptIndex = 2;
    s.cancelRequested = true;
    expect(() => s.commit()).toThrow(/cancel/i);
  });

  it('rollback restores contents & currentPromptIndex snapshot, aborts controller, and clears pendingSteers', () => {
    const s = makeSession();
    s.contents.push(
      { role: 'user', parts: [{ text: 'turn 1' }] },
      { role: 'model', parts: [{ text: 'done 1' }] }
    );
    s.currentPromptIndex = 0;
    s.takeSnapshot();

    const controller = new AbortController();
    s.abortController = controller;
    s.contents.push({ role: 'user', parts: [{ text: 'turn 2' }] });
    s.currentPromptIndex = 2;
    s.pendingSteers.push('steer 1');

    s.rollback();

    expect(controller.signal.aborted).toBe(true);
    expect(s.abortController).toBeNull();
    expect(s.pendingSteers).toEqual([]);
    expect(s.currentPromptIndex).toBe(0);
    expect(s.contents).toEqual([
      { role: 'user', parts: [{ text: 'turn 1' }] },
      { role: 'model', parts: [{ text: 'done 1' }] }
    ]);
  });

  it('flushSteers appends queued steers as user turns in order and clears the queue', () => {
    const s = makeSession();
    s.contents.push({ role: 'user', parts: [{ text: 'initial' }] });
    expect(s.flushSteers()).toBe(0);

    s.pendingSteers.push('first steer', 'second steer');
    const flushed = s.flushSteers();
    expect(flushed).toBe(2);
    expect(s.pendingSteers).toEqual([]);
    expect(s.contents.slice(1)).toEqual([
      { role: 'user', parts: [{ text: 'first steer' }] },
      { role: 'user', parts: [{ text: 'second steer' }] }
    ]);
  });
});

describe('TurnUsage', () => {
  it('maps a turn to ACP usage, per turn, output including thoughts [m5]', () => {
    const u = new TurnUsage();
    u.add({
      promptTokenCount: 6299,
      cachedContentTokenCount: 4292,
      candidatesTokenCount: 50,
      thoughtsTokenCount: 402,
      totalTokenCount: 6751
    });
    expect(u.toAcp()).toEqual({
      inputTokens: 2007,
      cachedReadTokens: 4292,
      outputTokens: 452,
      thoughtTokens: 402,
      totalTokens: 6751
    });
  });

  it('sums multiple model calls across one turn and clamps cached > prompt defensively', () => {
    const u = new TurnUsage();
    u.add({
      promptTokenCount: 1000,
      cachedContentTokenCount: 400,
      candidatesTokenCount: 50,
      thoughtsTokenCount: 10
    });
    u.add({
      promptTokenCount: 200,
      cachedContentTokenCount: 300, // clamp non-cached input to 0
      candidatesTokenCount: 25,
      thoughtsTokenCount: 5
    });
    expect(u.toAcp()).toEqual({
      inputTokens: 600,
      cachedReadTokens: 700,
      outputTokens: 90,
      thoughtTokens: 15,
      totalTokens: 1390
    });
  });
});
