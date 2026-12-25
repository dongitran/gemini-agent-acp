/**
 * tools.ts — Sequential tool execution with `meeting_speak`-before-earliest-lookup ordering,
 * original-order response reconstruction, circuit-breaker recording, and ACP tool updates.
 */

import { postsBuzzMessage } from '../buzz-app.js';
import { toFunctionResponseObject } from '../gemini/history.js';
import { extractPostedEventId } from '../nostr.js';
import type { ToolErrorBreaker } from '../turn-stop.js';
import type { GeminiFunctionCall, GeminiPart } from '../types.js';
import { emitSessionUpdate, type TurnContext } from './model-call.js';

export class TurnCancelledError extends Error {
  constructor() {
    super('Turn was aborted by cancellation signal.');
    this.name = 'TurnCancelledError';
  }
}

/**
 * Computes execution order indices for a list of tool names: runs calls in original order except
 * any `meeting_speak` placed after a lookup tool (`lookupTools`) moves immediately before the
 * earliest lookup so `HoldTrigger` sees the speak first while preserving preceding non-lookup effects.
 */
export function orderCalls(names: readonly string[], lookupTools: ReadonlySet<string>): number[] {
  const earliestLookup = names.findIndex((name) => lookupTools.has(name));
  if (earliestLookup === -1) {
    return names.map((_, idx) => idx);
  }

  const movedSpeaks: number[] = [];
  for (let i = earliestLookup + 1; i < names.length; i += 1) {
    if (names[i] === 'meeting_speak') {
      movedSpeaks.push(i);
    }
  }
  if (movedSpeaks.length === 0) {
    return names.map((_, idx) => idx);
  }

  const movedSet = new Set(movedSpeaks);
  const order: number[] = [];
  for (let i = 0; i < earliestLookup; i += 1) {
    order.push(i);
  }
  order.push(...movedSpeaks);
  for (let i = earliestLookup; i < names.length; i += 1) {
    if (!movedSet.has(i)) {
      order.push(i);
    }
  }
  return order;
}

function throwIfCancelled(ctx: TurnContext): void {
  if (ctx.session.cancelRequested || ctx.signal.aborted) {
    throw new TurnCancelledError();
  }
}

function sendToolCallStarted(ctx: TurnContext, toolCallId: string, name: string): void {
  emitSessionUpdate(ctx, {
    sessionUpdate: 'tool_call',
    toolCallId,
    title: name.slice(0, 64),
    kind: 'other',
    status: 'in_progress'
  });
}

function sendToolCallFinished(ctx: TurnContext, toolCallId: string, failed: boolean): void {
  emitSessionUpdate(ctx, {
    sessionUpdate: 'tool_call_update',
    toolCallId,
    status: failed ? 'failed' : 'completed'
  });
}

/**
 * Executes one step's tool calls sequentially (reordered when `meeting_speak` follows a lookup),
 * checks cancel before every call and at the end, and appends `functionResponse` parts in call order.
 * `posted` says a result named a posted event id, `sent` that a posting tool of Buzz 1.x succeeded.
 */
export async function executeToolCalls(
  ctx: TurnContext,
  calls: GeminiFunctionCall[],
  breaker: ToolErrorBreaker,
  refuse?: (c: GeminiFunctionCall) => string | null
): Promise<{ tripped: boolean; executed: number; posted: boolean; sent: boolean }> {
  const execOrder = orderCalls(
    calls.map((c) => c.name),
    ctx.deps.config.lookupTools
  );
  const responsesByIndex: Array<Record<string, unknown> | undefined> = Array.from(
    { length: calls.length },
    () => undefined
  );

  let tripped = false;
  let executed = 0;
  let posted = false;
  let sent = false;

  for (const origIdx of execOrder) {
    throwIfCancelled(ctx);

    const call = calls[origIdx];
    if (!call) {
      continue;
    }
    const toolCallId = call.id ?? `call_${String(ctx.id)}_${origIdx.toString()}`;
    const args = call.args ?? {};

    const refusal = refuse?.(call) ?? null;
    if (refusal !== null) {
      sendToolCallStarted(ctx, toolCallId, call.name);
      ctx.turnSpan?.startToolSpan(toolCallId, call.name, args);
      ctx.turnSpan?.endToolSpan(toolCallId, JSON.stringify({ error: refusal }), true, call.name);
      sendToolCallFinished(ctx, toolCallId, true);
      responsesByIndex[origIdx] = { error: refusal };
      if (breaker.record(call.name, args, refusal)) {
        tripped = true;
        break;
      }
      continue;
    }

    sendToolCallStarted(ctx, toolCallId, call.name);
    ctx.turnSpan?.startToolSpan(toolCallId, call.name, args);
    const result = await ctx.mcp.callTool(call.name, args, ctx.signal);
    executed += 1;

    if (ctx.session.cancelRequested || ctx.signal.aborted) {
      ctx.turnSpan?.endToolSpan(toolCallId, result.text, true, call.name);
      throw new TurnCancelledError();
    }

    ctx.turnSpan?.endToolSpan(toolCallId, result.text, result.isError, call.name);
    sendToolCallFinished(ctx, toolCallId, result.isError);

    const responseObj = toFunctionResponseObject(result);
    responsesByIndex[origIdx] = responseObj;

    if (!result.isError && extractPostedEventId(result.text)) {
      posted = true;
    }
    // A Buzz 1.x post names no `event_id`: it is known by the tool that made it.
    if (!result.isError && postsBuzzMessage(ctx.session.mcp?.route(call.name))) {
      sent = true;
    }

    if (breaker.record(call.name, args, result.isError ? result.text : null)) {
      tripped = true;
      break;
    }
  }

  throwIfCancelled(ctx);

  const responseParts: GeminiPart[] = calls.map((call, idx) => ({
    functionResponse: {
      ...(call.id !== undefined ? { id: call.id } : {}),
      name: call.name,
      response: responsesByIndex[idx] ?? {
        error: 'Tool execution aborted: circuit breaker stopped execution before this tool could run.'
      }
    }
  }));

  ctx.session.contents.push({
    role: 'user',
    parts: responseParts
  });

  return { tripped, executed, posted, sent };
}
