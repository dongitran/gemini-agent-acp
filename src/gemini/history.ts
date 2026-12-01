/**
 * history.ts — FunctionResponse coercion, structural validation, redacted shape logging,
 * and episode-anchor-preserving in-place history window compaction.
 */

import type { McpToolResult } from '../mcp-client.js';
import type {
  GeminiContent,
  GeminiFunctionCall,
  GeminiFunctionResponse,
  GeminiPart
} from '../types.js';

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    return false;
  }
  const proto = Object.getPrototypeOf(value) as unknown;
  return proto === Object.prototype || proto === null;
}

function tryParseJson(text: string): unknown {
  if (text.trim() === '') {
    return undefined;
  }
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return undefined;
  }
}

/** Converts an MCP result into the plain object expected by Gemini `functionResponse.response`. */
export function toFunctionResponseObject(r: McpToolResult): Record<string, unknown> {
  if (r.isError) {
    return { error: r.text };
  }
  if (isPlainObject(r.json)) {
    return r.json;
  }
  if (r.json === undefined) {
    const parsed = tryParseJson(r.text);
    if (isPlainObject(parsed)) {
      return parsed;
    }
  }
  return { result: r.text };
}

interface ExtractedTurn {
  calls: Array<{ call: GeminiFunctionCall; signed: boolean }>;
  responses: GeminiFunctionResponse[];
  hasTextOrOther: boolean;
}

function inspectParts(parts: readonly GeminiPart[]): ExtractedTurn {
  const calls: Array<{ call: GeminiFunctionCall; signed: boolean }> = [];
  const responses: GeminiFunctionResponse[] = [];
  let hasTextOrOther = false;

  for (const part of parts) {
    if (part.functionCall !== undefined) {
      const signed = typeof part.thoughtSignature === 'string' && part.thoughtSignature.length > 0;
      calls.push({ call: part.functionCall, signed });
    } else if (part.functionResponse !== undefined) {
      responses.push(part.functionResponse);
    } else {
      hasTextOrOther = true;
    }
  }

  return { calls, responses, hasTextOrOther };
}

/** Validates Gemini conversation turn alternation, matched call/response pairs, and first-call signatures. */
export function validateContents(
  contents: readonly GeminiContent[]
): { ok: true } | { ok: false; problem: string } {
  if (contents.length === 0) {
    return { ok: false, problem: 'contents is empty; first turn must have role user' };
  }

  let prevRole: 'user' | 'model' | null = null;
  let prevCalls: Array<{ call: GeminiFunctionCall; signed: boolean }> = [];

  for (let i = 0; i < contents.length; i += 1) {
    const turn = contents[i];
    if (!turn) {
      continue;
    }
    if (turn.parts.length === 0) {
      return { ok: false, problem: `turn ${i.toString()} has no parts` };
    }

    const { calls, responses, hasTextOrOther } = inspectParts(turn.parts);

    if (i === 0 && turn.role !== 'user') {
      return { ok: false, problem: 'first turn must have role user' };
    }

    if (turn.role === 'model') {
      if (prevRole === 'model') {
        return { ok: false, problem: `two model turns in a row at index ${i.toString()}` };
      }
      if (responses.length > 0) {
        return { ok: false, problem: `model turn at index ${i.toString()} cannot contain functionResponse` };
      }
      if (calls.length > 0 && calls[0]?.signed !== true) {
        return {
          ok: false,
          problem: `first function call at index ${i.toString()} is missing thought signature (thoughtSignature)`
        };
      }
      prevRole = 'model';
      prevCalls = calls;
      continue;
    }

    // turn.role === 'user'
    if (calls.length > 0) {
      return { ok: false, problem: `user turn at index ${i.toString()} cannot contain functionCall` };
    }

    if (responses.length > 0) {
      if (prevRole !== 'model' || prevCalls.length === 0) {
        return {
          ok: false,
          problem: 'a function response turn comes immediately after a function call turn'
        };
      }
      if (hasTextOrOther) {
        return {
          ok: false,
          problem: `response turn at index ${i.toString()} mixes functionResponse with other parts`
        };
      }
      if (responses.length !== prevCalls.length) {
        return {
          ok: false,
          problem: `expected ${prevCalls.length.toString()} function responses at index ${i.toString()}, got ${responses.length.toString()}`
        };
      }
      for (let j = 0; j < prevCalls.length; j += 1) {
        const expected = prevCalls[j]?.call;
        const actual = responses[j];
        if (!expected || !actual) {
          return { ok: false, problem: `missing function response at index ${i.toString()}` };
        }
        if (expected.name !== actual.name || (expected.id !== undefined && expected.id !== actual.id)) {
          return {
            ok: false,
            problem: `function responses at index ${i.toString()} do not match function calls`
          };
        }
      }
    } else if (prevRole === 'model' && prevCalls.length > 0) {
      return {
        ok: false,
        problem: `function call turn at index ${(i - 1).toString()} must be followed by function responses`
      };
    }

    prevRole = 'user';
    prevCalls = [];
  }

  if (prevRole === 'model' && prevCalls.length > 0) {
    return {
      ok: false,
      problem: `function call turn at index ${(contents.length - 1).toString()} is missing function responses`
    };
  }

  return { ok: true };
}

function partKindLabel(part: GeminiPart): string {
  if (part.thought === true) {
    return 'thought';
  }
  if (part.text !== undefined) {
    return 'text';
  }
  if (part.functionCall !== undefined) {
    return part.thoughtSignature ? 'fc(sig)' : 'fc';
  }
  if (part.functionResponse !== undefined) {
    return 'fr';
  }
  return 'unknown';
}

/** Summarizes roles and part kinds without leaking prompt/tool/thought content. */
export function requestShape(contents: readonly GeminiContent[]): string {
  return contents
    .map((turn) => `${turn.role}[${turn.parts.map(partKindLabel).join(',')}]`)
    .join(' -> ');
}

interface HistoryUnit {
  items: GeminiContent[];
  anchor: boolean;
}

interface HistoryEpisode {
  leading: GeminiContent[];
  units: HistoryUnit[];
  isCurrent: boolean;
}

function hasFunctionCall(turn: GeminiContent): boolean {
  return turn.parts.some((p) => p.functionCall !== undefined);
}

function isAdapterNotice(turn: GeminiContent): boolean {
  const first = turn.parts[0];
  return (
    first !== undefined &&
    typeof first.text === 'string' &&
    !(first.thought ?? false) &&
    first.text.startsWith('[gemini-agent-acp:')
  );
}

function parseUnitsInEpisode(
  slice: readonly GeminiContent[],
  startIndex: number,
  isCurrent: boolean
): HistoryUnit[] {
  const units: HistoryUnit[] = [];
  let i = startIndex;
  while (i < slice.length) {
    const head = slice[i];
    if (head?.role !== 'model') {
      break;
    }
    const items: GeminiContent[] = [head];
    i += 1;
    while (i < slice.length && slice[i]?.role === 'user') {
      const nextTurn = slice[i];
      if (nextTurn) {
        items.push(nextTurn);
      }
      i += 1;
    }
    units.push({
      items,
      anchor: isCurrent && units.length === 0
    });
  }
  return units;
}

function parsePriorEpisodes(slice: readonly GeminiContent[]): HistoryEpisode[] {
  if (slice.length === 0) {
    return [];
  }
  const episodes: HistoryEpisode[] = [];
  let i = 0;

  while (i < slice.length) {
    const leading: GeminiContent[] = [];
    while (i < slice.length && slice[i]?.role === 'user') {
      const u = slice[i];
      if (u) {
        leading.push(u);
      }
      i += 1;
    }

    const units: HistoryUnit[] = [];
    while (i < slice.length && slice[i]?.role === 'model') {
      const modelTurn = slice[i];
      if (!modelTurn) {
        break;
      }
      const items: GeminiContent[] = [modelTurn];
      i += 1;

      const trailingUsersStart = i;
      while (i < slice.length && slice[i]?.role === 'user') {
        i += 1;
      }
      const trailingUsers = slice.slice(trailingUsersStart, i);

      // When a text-only model turn completed and user text precedes another model turn before
      // currentPromptIndex, treat those user turns as the next prior episode's leading prompt.
      const moreModelsRemain = i < slice.length;
      const firstTrailing = trailingUsers[0];
      if (
        !hasFunctionCall(modelTurn) &&
        moreModelsRemain &&
        firstTrailing !== undefined &&
        !isAdapterNotice(firstTrailing)
      ) {
        units.push({ items, anchor: false });
        episodes.push({ leading, units, isCurrent: false });
        i = trailingUsersStart;
        break;
      }

      items.push(...trailingUsers);
      units.push({ items, anchor: false });
    }

    if (leading.length > 0 || units.length > 0) {
      const lastEp = episodes.at(-1);
      if (!lastEp || lastEp.leading !== leading) {
        episodes.push({ leading, units, isCurrent: false });
      }
    }
  }

  return episodes;
}

/**
 * In-place history compaction preserving episode boundaries and the current episode's anchors
 * (`leading` prompt turns at `currentPromptIndex` plus its first model step).
 */
export function compactHistory(
  contents: GeminiContent[],
  currentPromptIndex: number,
  maxUnits: number
): { removed: number; currentPromptIndex: number } {
  const beforeLen = contents.length;
  const boundedPromptIdx = Math.max(0, Math.min(currentPromptIndex, contents.length));
  const priorSlice = contents.slice(0, boundedPromptIdx);
  const currentSlice = contents.slice(boundedPromptIdx);

  const priorEpisodes = parsePriorEpisodes(priorSlice);
  let curLeadEnd = 0;
  while (curLeadEnd < currentSlice.length && currentSlice[curLeadEnd]?.role === 'user') {
    curLeadEnd += 1;
  }
  const currentEpisode: HistoryEpisode = {
    leading: currentSlice.slice(0, curLeadEnd),
    units: parseUnitsInEpisode(currentSlice, curLeadEnd, true),
    isCurrent: true
  };

  const episodes = [...priorEpisodes, currentEpisode];
  const totalUnits = episodes.reduce((sum, ep) => sum + ep.units.length, 0);
  const effectiveMax = Math.max(1, Math.floor(maxUnits));
  const slack = Math.max(2, Math.floor(effectiveMax / 2));

  if (totalUnits <= effectiveMax + slack) {
    return { removed: 0, currentPromptIndex: boundedPromptIdx };
  }

  let remainingUnits = totalUnits;
  for (const ep of episodes) {
    if (remainingUnits <= effectiveMax) {
      break;
    }
    const keptUnits: HistoryUnit[] = [];
    for (const unit of ep.units) {
      if (!unit.anchor && remainingUnits > effectiveMax) {
        remainingUnits -= 1;
      } else {
        keptUnits.push(unit);
      }
    }
    ep.units = keptUnits;
  }

  const nextContents: GeminiContent[] = [];
  let newPromptIndex = 0;

  for (const ep of episodes) {
    if (ep.isCurrent) {
      newPromptIndex = nextContents.length;
      nextContents.push(...ep.leading);
      for (const unit of ep.units) {
        nextContents.push(...unit.items);
      }
      continue;
    }

    if (ep.units.length === 0) {
      continue;
    }
    nextContents.push(...ep.leading);
    for (const unit of ep.units) {
      nextContents.push(...unit.items);
    }
  }

  const removed = beforeLen - nextContents.length;
  contents.splice(0, contents.length, ...nextContents);
  return { removed, currentPromptIndex: newPromptIndex };
}
