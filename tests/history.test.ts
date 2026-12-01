import { describe, expect, it } from 'vitest';
import {
  compactHistory,
  requestShape,
  toFunctionResponseObject,
  validateContents
} from '../src/gemini/history.js';
import type { GeminiContent } from '../src/types.js';

function u(text = 'prompt'): GeminiContent {
  return { role: 'user', parts: [{ text }] };
}

function mText(text = 'answer'): GeminiContent {
  return { role: 'model', parts: [{ text }] };
}

function fc(names: string[] = ['tool_a'], opts: { signed?: boolean } = {}): GeminiContent {
  const signed = opts.signed ?? true;
  return {
    role: 'model',
    parts: names.map((name, idx) => ({
      functionCall: { id: `id_${name}_${idx}`, name, args: {} },
      ...(idx === 0 && signed ? { thoughtSignature: 'SIG' } : {})
    }))
  };
}

function fr(names: string[] = ['tool_a']): GeminiContent {
  return {
    role: 'user',
    parts: names.map((name, idx) => ({
      functionResponse: { id: `id_${name}_${idx}`, name, response: { result: 'ok' } }
    }))
  };
}

describe('toFunctionResponseObject', () => {
  it('maps error, plain object JSON, and plain text / arrays appropriately', () => {
    expect(toFunctionResponseObject({ text: 'boom', isError: true })).toEqual({ error: 'boom' });
    expect(toFunctionResponseObject({ text: '{"a":1}', isError: false, json: { a: 1 } })).toEqual({ a: 1 });
    expect(toFunctionResponseObject({ text: '{"b":2}', isError: false })).toEqual({ b: 2 });
    expect(toFunctionResponseObject({ text: 'plain output', isError: false })).toEqual({ result: 'plain output' });
    expect(toFunctionResponseObject({ text: '[1,2]', isError: false, json: [1, 2] })).toEqual({ result: '[1,2]' });
    expect(toFunctionResponseObject({ text: '42', isError: false, json: 42 })).toEqual({ result: '42' });
  });
});

describe('validateContents & requestShape', () => {
  it.each([
    ['a response turn first', [fr()], /response turn comes immediately after a function call turn/],
    ['a call turn first', [fc(), fr()], /first turn/],
    ['two call turns in a row', [u(), fc(), fc(), fr()], /two model turns/],
    ['a call without its response', [u(), fc(['a', 'b']), fr(['a'])], /responses/],
    ['an unsigned first call', [u(), fc(['a'], { signed: false }), fr(['a'])], /signature/]
  ])('validateContents refuses %s [M5]', (_, contents, problem) => {
    expect(validateContents(contents)).toEqual({ ok: false, problem: expect.stringMatching(problem) });
  });

  it('refuses mismatched response names/ids and trailing unanswered calls', () => {
    expect(validateContents([u(), fc(['a']), fr(['b'])])).toEqual({
      ok: false,
      problem: expect.stringMatching(/match/i)
    });
    expect(validateContents([u(), fc(['a']), u('not response')])).toEqual({
      ok: false,
      problem: expect.stringMatching(/response/)
    });
    expect(validateContents([u(), fc(['a'])])).toEqual({
      ok: false,
      problem: expect.stringMatching(/response/)
    });
  });

  it('accepts several user turns in a row (steers, notices) and parallel calls signed on first call only', () => {
    expect(validateContents([u(), fc(), fr(), u('steer'), u('notice')])).toEqual({ ok: true });
    expect(validateContents([u(), fc(['search', 'speak']), fr(['search', 'speak'])])).toEqual({ ok: true });
  });

  it('formats requestShape using only roles and part kinds without leaking prompt text', () => {
    const secret = 'TOP_SECRET_PROMPT_VALUE';
    const shape = requestShape([
      u(secret),
      { role: 'model', parts: [{ thought: true, text: 'secret thought' }, { functionCall: { name: 'x' }, thoughtSignature: 'SIG' }] },
      fr(['x']),
      mText('secret reply')
    ]);
    expect(shape).not.toContain(secret);
    expect(shape).not.toContain('secret');
    expect(shape).toContain('user[text]');
    expect(shape).toContain('model[thought,fc(sig)]');
    expect(shape).toContain('user[fr]');
  });
});

describe('compactHistory', () => {
  it('preserves episode anchors, cuts only when exceeding N + S, and preserves prefix between cuts [C2]', () => {
    const mkUnit = (label: string): [GeminiContent, GeminiContent] => [fc([label]), fr([label])];
    // Session starts with prior turn: P0 a1 a2
    const p0 = u('P0');
    const [a1m, a1u] = mkUnit('a1');
    const [a2m, a2u] = mkUnit('a2');
    const p = u('P');
    const contents: GeminiContent[] = [p0, a1m, a1u, a2m, a2u, p];
    let promptIdx = 5;

    const unitTags = (list: readonly GeminiContent[]): string[] =>
      list.map((c) => {
        const first = c.parts[0];
        if (!first) {
          return '?';
        }
        if (first.text !== undefined) {
          return first.text;
        }
        if (first.functionCall !== undefined) {
          return `${first.functionCall.name}_m`;
        }
        if (first.functionResponse !== undefined) {
          return `${first.functionResponse.name}_u`;
        }
        return '?';
      });

    // Add b1..b4 -> total 6 units (a1, a2, b1..b4) <= N+S (4 + 2 = 6): nothing cut
    for (const label of ['b1', 'b2', 'b3', 'b4']) {
      contents.push(...mkUnit(label));
      const r = compactHistory(contents, promptIdx, 4);
      expect(r.removed).toBe(0);
      promptIdx = r.currentPromptIndex;
      expect(contents[promptIdx]).toBe(p);
      expect(validateContents(contents)).toEqual({ ok: true });
    }

    // Add b5 -> 7 units > 6: cut to N = 4 units; a1 a2 b2 go and P0 with them -> P b1 b3 b4 b5
    contents.push(...mkUnit('b5'));
    const cut1 = compactHistory(contents, promptIdx, 4);
    expect(cut1.removed).toBeGreaterThan(0);
    promptIdx = cut1.currentPromptIndex;
    expect(contents[promptIdx]).toBe(p);
    expect(unitTags(contents)).toEqual(['P', 'b1_m', 'b1_u', 'b3_m', 'b3_u', 'b4_m', 'b4_u', 'b5_m', 'b5_u']);
    expect(validateContents(contents)).toEqual({ ok: true });
    const prefixAfterB5 = [...contents];

    // Add b6 and b7 -> only append; requests after b6 and b7 start identically with P b1 b3 b4 b5
    contents.push(...mkUnit('b6'));
    const cutB6 = compactHistory(contents, promptIdx, 4);
    expect(cutB6.removed).toBe(0);
    promptIdx = cutB6.currentPromptIndex;
    expect(contents.slice(0, prefixAfterB5.length)).toEqual(prefixAfterB5);
    expect(validateContents(contents)).toEqual({ ok: true });

    contents.push(...mkUnit('b7'));
    const cutB7 = compactHistory(contents, promptIdx, 4);
    expect(cutB7.removed).toBe(0);
    promptIdx = cutB7.currentPromptIndex;
    expect(contents.slice(0, prefixAfterB5.length)).toEqual(prefixAfterB5);
    expect(validateContents(contents)).toEqual({ ok: true });

    // Add b8 -> 7 units > 6: cut b3 b4 b5 -> P b1 b6 b7 b8
    contents.push(...mkUnit('b8'));
    const cut2 = compactHistory(contents, promptIdx, 4);
    expect(cut2.removed).toBeGreaterThan(0);
    promptIdx = cut2.currentPromptIndex;
    expect(contents[promptIdx]).toBe(p);
    expect(unitTags(contents)).toEqual(['P', 'b1_m', 'b1_u', 'b6_m', 'b6_u', 'b7_m', 'b7_u', 'b8_m', 'b8_u']);
    expect(validateContents(contents)).toEqual({ ok: true });
  });

  it('keeps an earlier episode prompt while any of its units survive and shifts currentPromptIndex', () => {
    const p0 = u('P0');
    const a1m = fc(['a1']);
    const a1u = fr(['a1']);
    const a2m = fc(['a2']);
    const a2u = fr(['a2']);
    const p1 = u('P1');
    const contents: GeminiContent[] = [
      p0,
      a1m,
      a1u,
      a2m,
      a2u,
      p1,
      fc(['b1']),
      fr(['b1']),
      fc(['b2']),
      fr(['b2']),
      fc(['b3']),
      fr(['b3']),
      fc(['b4']),
      fr(['b4']),
      fc(['b5']),
      fr(['b5'])
    ];
    // 7 units total; N = 4 -> remove 3 oldest non-anchor units: a1, a2, b2 -> P0 is ALSO removed -> P1 stays at index 0.
    const r = compactHistory(contents, 5, 4);
    expect(r.currentPromptIndex).toBe(0);
    expect(contents[r.currentPromptIndex]).toBe(p1);
    expect(validateContents(contents)).toEqual({ ok: true });

    // Case where one prior unit survives: oldest 3 of 4 prior units removed -> a4 and P0 survive!
    const p0b = u('P0');
    const p1b = u('P1');
    const contentsSurvive: GeminiContent[] = [
      p0b,
      fc(['a1']),
      fr(['a1']),
      fc(['a2']),
      fr(['a2']),
      fc(['a3']),
      fr(['a3']),
      fc(['a4']),
      fr(['a4']),
      p1b,
      fc(['b1']),
      fr(['b1']),
      fc(['b2']),
      fr(['b2']),
      fc(['b3']),
      fr(['b3'])
    ];
    const r2 = compactHistory(contentsSurvive, 9, 4);
    expect(contentsSurvive[0]).toBe(p0b);
    expect(contentsSurvive[r2.currentPromptIndex]).toBe(p1b);
    expect(r2.currentPromptIndex).toBe(3); // P0, a4_m, a4_u, P1
    expect(validateContents(contentsSurvive)).toEqual({ ok: true });
  });
});
