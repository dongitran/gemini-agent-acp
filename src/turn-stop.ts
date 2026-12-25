/**
 * turn-stop.ts — Pure circuit breaker, stop descriptors, and adapter-to-model notices
 * (`wrapupNotice`, `replyNudgeNotice`, `mentionNudgeNotice`, `correctiveNotice`).
 */

/** Number of identical consecutive errors from one tool before stopping the turn. */
export const BREAKER_THRESHOLD = 2;

/** Number of consecutive tool errors across any tools/messages before stopping the turn. */
export const BREAKER_ERRORS_IN_A_ROW = 5;

export type BreakerRule = 'repeat' | 'errors_in_a_row';

export interface FailedCall {
  readonly name: string;
  readonly args: string;
}

function sortJsonKeys(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(sortJsonKeys);
  }
  if (value !== null && typeof value === 'object') {
    const entries = Object.entries(value).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
    return Object.fromEntries(entries.map(([k, v]) => [k, sortJsonKeys(v)]));
  }
  return value;
}

/**
 * Canonicalizes tool arguments (raw JSON string or object) by sorting object keys while
 * preserving array order. Non-JSON strings compare trimmed as-is.
 */
export function canonicalArgs(raw: string | Record<string, unknown>): string {
  if (typeof raw !== 'string') {
    return JSON.stringify(sortJsonKeys(raw));
  }
  const text = raw.trim();
  if (text === '') {
    return '{}';
  }
  try {
    return JSON.stringify(sortJsonKeys(JSON.parse(text) as unknown));
  } catch {
    return text;
  }
}

function addOnce(calls: FailedCall[], call: FailedCall): void {
  if (!calls.some((known) => known.name === call.name && known.args === call.args)) {
    calls.push(call);
  }
}

/**
 * Tracks consecutive tool errors to detect both repeat identical failures on one tool
 * and sustained failure streaks across any tools.
 */
export class ToolErrorBreaker {
  private tool: string | null = null;
  private error: string | null = null;
  private count = 0;
  private calls: FailedCall[] = [];
  private errors = 0;
  private failed: FailedCall[] = [];
  private tripped: BreakerRule | null = null;

  /** Records one tool invocation result (`error` null/empty indicates success). */
  record(toolName: string, args: string | Record<string, unknown>, error: string | null): boolean {
    if (!error) {
      this.tool = null;
      this.error = null;
      this.count = 0;
      this.calls = [];
      this.errors = 0;
      this.failed = [];
      this.tripped = null;
      return false;
    }
    if (toolName === this.tool && error === this.error) {
      this.count += 1;
    } else {
      this.tool = toolName;
      this.error = error;
      this.count = 1;
      this.calls = [];
    }
    this.errors += 1;
    const call = { name: toolName, args: canonicalArgs(args) };
    addOnce(this.calls, call);
    addOnce(this.failed, call);
    if (this.count >= BREAKER_THRESHOLD) {
      this.tripped = 'repeat';
    } else if (this.errors >= BREAKER_ERRORS_IN_A_ROW) {
      this.tripped = 'errors_in_a_row';
    }
    return this.tripped !== null;
  }

  get rule(): BreakerRule | null {
    return this.tripped;
  }

  get lastError(): string | null {
    return this.error;
  }

  get streakCalls(): readonly FailedCall[] {
    return this.calls;
  }

  get streakTools(): readonly string[] {
    return [...new Set(this.calls.map((call) => call.name))];
  }

  get failedCalls(): readonly FailedCall[] {
    return this.failed;
  }
}

export type TurnStop =
  | {
      readonly reason: 'circuit_breaker';
      readonly rule: BreakerRule;
      readonly tools: readonly string[];
      readonly calls: readonly FailedCall[];
      readonly error: string;
    }
  | { readonly reason: 'iteration_limit'; readonly limit: number };

/** Builds the `TurnStop` snapshot from a tripped `ToolErrorBreaker`. */
export function breakerStop(breaker: ToolErrorBreaker): TurnStop {
  const rule = breaker.rule ?? 'repeat';
  const calls = rule === 'errors_in_a_row' ? breaker.failedCalls : breaker.streakCalls;
  return {
    reason: 'circuit_breaker',
    rule,
    tools: [...new Set(calls.map((call) => call.name))],
    calls: [...calls],
    error: breaker.lastError ?? ''
  };
}

export function describeBreakerRule(rule: BreakerRule | null | undefined): string {
  return rule === 'errors_in_a_row'
    ? `${BREAKER_ERRORS_IN_A_ROW.toString()} tool errors in a row`
    : `${BREAKER_THRESHOLD.toString()} identical tool errors in a row`;
}

const MODEL_OUTPUT_TOOL = '__model_output__';

export function describeTurnStop(stop: TurnStop): string {
  if (stop.reason === 'iteration_limit') {
    return `iteration limit: all ${stop.limit.toString()} model calls of the turn were used (ACP_MAX_ITERATIONS)`;
  }
  const names = stop.tools.map((t) => (t === MODEL_OUTPUT_TOOL ? 'model output' : t));
  const from = names.length > 0 ? names.join(', ') : 'a tool';
  return `circuit breaker: ${describeBreakerRule(stop.rule)} from ${from}`;
}

export function stopReasonOf(stop: TurnStop): 'end_turn' | 'max_turn_requests' {
  return stop.reason === 'iteration_limit' ? 'max_turn_requests' : 'end_turn';
}

export function stopMessageOf(stop: TurnStop): string {
  return stop.reason === 'iteration_limit'
    ? `Turn stopped after ${stop.limit.toString()} model iterations (ACP_MAX_ITERATIONS). Send a new message to continue.`
    : 'Turn execution stopped because repetitive tool errors occurred.';
}

/** Returns true when a wrap-up tool call repeats a call that tripped the breaker. */
export function isRepeatOfFailedCall(
  stop: TurnStop,
  name: string,
  args: string | Record<string, unknown>
): boolean {
  if (stop.reason !== 'circuit_breaker') {
    return false;
  }
  const key = canonicalArgs(args);
  return stop.calls.some((call) => call.name === name && call.args === key);
}

export const WRAPUP_NOTICE_HEADER = '[gemini-agent-acp: this turn is being stopped]';

const SAFE_TOOL_NAME = /^[A-Za-z0-9_.:-]{1,64}$/;

const SEND_IT =
  'Send it the way you normally answer them (for example with your reply tool, or out loud if you are in a call). ' +
  'Do not start any other work. After that message, stop.';

function quoted(names: readonly string[]): string {
  const list = names.map((name) => `\`${name}\``);
  return list.length <= 2 ? list.join(' and ') : `${list.slice(0, -1).join(', ')} and ${list.at(-1) ?? ''}`;
}

function breakerSentence(stop: Extract<TurnStop, { reason: 'circuit_breaker' }>): string {
  const realTools = stop.tools.filter((name) => name !== MODEL_OUTPUT_TOOL);
  if (realTools.length === 0 && stop.tools.includes(MODEL_OUTPUT_TOOL)) {
    return (
      'Your last model outputs failed repeatedly without producing a usable response. ' +
      'The turn is being stopped, so respond directly without repeating that pattern.'
    );
  }
  const safe = realTools.filter((name) => SAFE_TOOL_NAME.test(name));
  const dontRepeat = 'The turn is being stopped, so do not repeat them: the same calls will not run again.';
  if (stop.rule === 'errors_in_a_row') {
    const which = safe.length > 0 ? ` (your ${quoted(safe)} calls)` : '';
    return (
      `Your last ${BREAKER_ERRORS_IN_A_ROW.toString()} tool calls failed${which}, one after another (see their ` +
      `results). ${dontRepeat}`
    );
  }
  const which = safe.length > 0 ? `Your ${quoted(safe)} calls` : 'Two of your tool calls';
  return `${which} returned the same error twice in a row (see their last results). ${dontRepeat}`;
}

/** User-role notice injected before the wrap-up call when the adapter stops a turn early. */
export function wrapupNotice(stop: TurnStop): string {
  if (stop.reason === 'iteration_limit') {
    return [
      WRAPUP_NOTICE_HEADER,
      `This turn has used all of its ${stop.limit.toString()} steps.`,
      'Before the turn ends, tell the person who asked you in one short message in the language of the conversation ' +
        'what you have done so far, what is still left, and that they can send a new message to continue.',
      SEND_IT
    ].join('\n');
  }
  return [
    WRAPUP_NOTICE_HEADER,
    breakerSentence(stop),
    'Before the turn ends, tell the person who asked you what happened, in one short message in the language of the ' +
      'conversation: what you could not do, the reason in plain words, and what they can do now (for example, try ' +
      'again in a few minutes).',
    SEND_IT
  ].join('\n');
}

export const REPLY_NUDGE_HEADER = '[gemini-agent-acp: nothing posted]';

/** User-role notice nudging a Buzz agent that wrote plain text without posting to the thread. */
export function replyNudgeNotice(): string {
  return [
    REPLY_NUDGE_HEADER,
    'You ended this turn with your answer in your own text output, which nobody sees: nothing was posted, so the ' +
      'person who wrote to you has no answer.',
    'Post that answer now the way you normally answer them (for example with your reply tool, in the thread of the ' +
      'message in [Context]). Do not start any other work. After posting it, stop.'
  ].join('\n');
}

/**
 * The same for a mention of Buzz 1.x (src/buzz-app.ts). Buzz asks for an answer only when the message asked
 * something or the turn has something to tell, so this one does not insist.
 */
export function mentionNudgeNotice(): string {
  return [
    REPLY_NUDGE_HEADER,
    'You ended this turn with text of your own, which nobody sees: you have posted no message.',
    'If the message asked you something, or your turn produced a result, a blocker or a question, post it now with your ' +
      'send tool, where the instructions of this turn say to, then stop. Do not start any other work. If it needs no ' +
      'reply, stop without posting.'
  ].join('\n');
}

/** Adapter-spoken corrective user notice after an empty/blocked/malformed model response on later steps. */
export function correctiveNotice(reason: string): string {
  const safeReason = reason.trim().replaceAll(/\s+/g, ' ').slice(0, 80) || 'rejected';
  return `[gemini-agent-acp: your last answer was ${safeReason}; answer differently or end the turn]`;
}

/** Synthetic error string returned for refused repeat tool calls during wrap-up. */
export function refusedToolError(name: string, rule: BreakerRule = 'repeat'): string {
  const tool = name.slice(0, 64);
  return rule === 'errors_in_a_row'
    ? `Tool ${tool} was not run: the same call already failed, and the turn is being stopped after ` +
        `${BREAKER_ERRORS_IN_A_ROW.toString()} tool errors in a row.`
    : `Tool ${tool} was not run: the same call already failed twice in a row, and the turn is being stopped.`;
}
