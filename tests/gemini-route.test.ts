import { describe, expect, it } from 'vitest';
import {
  FALLBACK_COOLDOWN_MS,
  FALLBACK_MIN_FIRST_EVENT_MS,
  MAX_FALLBACK_COOLDOWN_MS,
  ModelRouter,
  ModelRouterRegistry,
  ThinkingMemory,
} from '../src/gemini/route.js';

const P = 'gemini-3.8-flash';
const F = 'gemini-4-hydrogen';

describe('ModelRouter & ModelRouterRegistry (ported from model-route.ts) [C5]', () => {
  it('uses 60 s initial cooldown, doubles up to 10 min, and 60 s min fallback first-event timeout', () => {
    expect(FALLBACK_COOLDOWN_MS).toBe(60_000);
    expect(MAX_FALLBACK_COOLDOWN_MS).toBe(600_000);
    expect(FALLBACK_MIN_FIRST_EVENT_MS).toBe(60_000);
  });

  it('routes everything to primary when no fallback is set', () => {
    const router = new ModelRouter(P, null);
    expect(router.route(0, null)).toEqual({ model: P, fallback: null });
    expect(router.noteFailover(P, 0)).toBe(0);
    expect(router.route(1, P, 'stall')).toEqual({ model: P, fallback: null });
  });

  it('routes failed primary attempts to fallback and respects cooldown window', () => {
    const router = new ModelRouter(P, F);
    expect(router.noteFailover(P, 1_000)).toBe(60_000);
    expect(router.route(1_000, P, 'stall')).toEqual({ model: F, fallback: 'stall' });
    expect(router.route(1_000 + 59_999, null)).toEqual({ model: F, fallback: 'cooldown' });
    expect(router.route(1_000 + 60_000, null)).toEqual({ model: P, fallback: null });
  });

  it('doubles consecutive failover cooldowns up to 600 s and honors longer 429 retryDelayMs', () => {
    const router = new ModelRouter(P, F);
    const seq: number[] = [];
    for (let t = 0; seq.length < 6; t += 1_000_000) {
      seq.push(router.noteFailover(P, t));
    }
    expect(seq).toEqual([60_000, 120_000, 240_000, 480_000, 600_000, 600_000]);

    const r2 = new ModelRouter(P, F);
    expect(r2.noteFailover(P, 1_000, 180_000)).toBe(180_000);
    expect(r2.route(100_000, null)).toEqual({ model: F, fallback: 'cooldown' });
    expect(r2.route(181_000, null)).toEqual({ model: P, fallback: null });
  });

  it('ends cooldown when primary answers, ignores fallback answer', () => {
    const router = new ModelRouter(P, F);
    router.noteFailover(P, 0);
    router.noteFailover(P, 70_000);
    expect(router.noteAnswer(F)).toBe(false);
    expect(router.route(80_000, null)).toEqual({ model: F, fallback: 'cooldown' });
    expect(router.noteAnswer(P)).toBe(true);
    expect(router.route(80_001, null)).toEqual({ model: P, fallback: null });
    expect(router.noteAnswer(P)).toBe(false);
    expect(router.noteFailover(P, 90_000)).toBe(60_000);
  });

  it('a failure on the fallback sends the next attempt back to the primary, as the reference [C5]', () => {
    const r = new ModelRouter('p', 'f');
    expect(r.route(0, 'p', 'stall')).toEqual({ model: 'f', fallback: 'stall' });
    expect(r.route(0, 'f', 'quota')).toEqual({ model: 'p', fallback: null });
  });

  it('disableFallback disables fallback for the process and ends primary cooldown', () => {
    const r = new ModelRouter('p', 'f');
    r.noteFailover('p', 0);
    r.disableFallback();
    expect(r.route(1_000, null)).toEqual({ model: 'p', fallback: null });
    expect(r.route(1_000, 'p', 'quota')).toEqual({ model: 'p', fallback: null });
  });

  it('enforces at least 60 s first-event timeout on fallback', () => {
    const r = new ModelRouter(P, F);
    expect(r.firstEventTimeoutMs({ model: F, fallback: 'stall' }, 15_000)).toBe(60_000);
    expect(r.firstEventTimeoutMs({ model: F, fallback: 'cooldown' }, 300_000)).toBe(300_000);
    expect(r.firstEventTimeoutMs({ model: P, fallback: null }, 15_000)).toBe(15_000);
  });

  it('ModelRouterRegistry deduplicates pairs and nullifies same-model fallback', () => {
    const reg = new ModelRouterRegistry();
    const same = reg.forModels('p', 'p');
    expect(same.fallback).toBeNull();
    expect(same.route(0, 'p', 'stall')).toEqual({ model: 'p', fallback: null });
    expect(reg.forModels('p', 'f')).toBe(reg.forModels('p', 'f'));
  });
});

describe('ThinkingMemory [M2]', () => {
  it('steps an unsupported level once and remembers it per model', () => {
    const m = new ThinkingMemory();
    expect(m.noteUnsupported('gemini-4-argon', 'XHIGH')).toBe('HIGH');
    expect(m.levelFor('gemini-4-argon', 'XHIGH')).toBe('HIGH');
    expect(m.noteUnsupported('gemini-3.8-flash', 'MINIMAL')).toBe('LOW');
    expect(m.levelFor('gemini-3.8-flash', 'MINIMAL')).toBe('LOW');
    expect(m.levelFor('gemini-4-neon', 'XHIGH')).toBe('XHIGH');
    expect(m.levelFor('gemini-4-argon', undefined)).toBeUndefined();
  });
});
