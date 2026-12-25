/**
 * loop.ts — Multi-step turn loop with snapshot/commit/rollback, mid-turn steering flush,
 * finishReason & blockReason recovery, wrap-up calls, reply nudging, and history compaction.
 */

import type { AcpStopReason, TurnResult } from '../acp/router.js';
import type { SessionState } from '../acp/session.js';
import { TurnUsage, type AcpUsageSummary } from '../acp/usage.js';
import { awaitsBuzzReply, postsBuzzMessage } from '../buzz-app.js';
import { classifyGeminiError } from '../gemini/errors.js';
import { compactHistory } from '../gemini/history.js';
import { extractPostedEventId, parseNostrContext } from '../nostr.js';
import {
  ToolErrorBreaker,
  breakerStop,
  correctiveNotice,
  describeTurnStop,
  isRepeatOfFailedCall,
  mentionNudgeNotice,
  refusedToolError,
  replyNudgeNotice,
  stopMessageOf,
  stopReasonOf,
  wrapupNotice,
  type TurnStop
} from '../turn-stop.js';
import type { GeminiContent, GeminiFunctionCall, GeminiPart } from '../types.js';
import {
  HistoryInvalidError,
  callModel,
  emitSessionUpdate,
  type ModelAnswer,
  type TurnContext,
  type TurnDeps
} from './model-call.js';
import { TurnCancelledError, executeToolCalls } from './tools.js';

function throwIfCancelled(ctx: TurnContext): void {
  if (ctx.session.cancelRequested || ctx.signal.aborted) {
    throw new TurnCancelledError();
  }
}

function emitSteerSpans(ctx: TurnContext, delivered: boolean): void {
  for (const rec of ctx.session.consumeSteerRecords()) {
    ctx.turnSpan?.recordSteer({
      ...(rec.eventId !== undefined ? { eventId: rec.eventId } : {}),
      text: rec.text,
      delivered
    });
  }
}

function applyCompaction(ctx: TurnContext): void {
  const maxUnits = ctx.deps.config.maxHistoryUnits;
  if (maxUnits === null) {
    return;
  }
  const res = compactHistory(ctx.session.contents, ctx.session.currentPromptIndex, maxUnits);
  ctx.session.currentPromptIndex = res.currentPromptIndex;
}

/**
 * Requests one logical step, retrying once on the other configured model when candidate
 * finishReason is `blocked` or `malformed` without prior streamed visible text.
 */
async function stepModelCall(ctx: TurnContext, iteration: number): Promise<ModelAnswer> {
  const first = await callModel(ctx, iteration);
  const blockReason = first.accumulator.blockReason();
  const fallback = ctx.deps.config.fallbackModel;
  const shouldRetryOtherModel =
    blockReason === null &&
    (first.action === 'blocked' || first.action === 'malformed') &&
    !first.accumulator.streamedVisible() &&
    fallback !== null &&
    fallback !== ctx.session.model;

  if (!shouldRetryOtherModel) {
    return first;
  }

  const otherModel = first.model === ctx.session.model ? fallback : ctx.session.model;
  first.llmSpan?.end(first.accumulator.finishReason() ?? first.action);
  return callModel(ctx, iteration, { overrideModel: otherModel });
}

function appendTruncatedToolErrors(ctx: TurnContext, answer: ModelAnswer, calls: GeminiFunctionCall[]): void {
  const content = answer.accumulator.content();
  let signedFirst = false;
  for (const part of content.parts) {
    if (part.functionCall !== undefined && !signedFirst) {
      signedFirst = true;
      if (!part.thoughtSignature) {
        part.thoughtSignature = 'skip_thought_signature_validator';
      }
    }
  }
  ctx.session.contents.push(content);

  const responseParts: GeminiPart[] = calls.map((c) => ({
    functionResponse: {
      ...(c.id !== undefined ? { id: c.id } : {}),
      name: c.name,
      response: {
        error:
          'Tool execution truncated due to token limits. Do not execute partial command; please simplify or break down your request.'
      }
    }
  }));
  ctx.session.contents.push({ role: 'user', parts: responseParts });

  emitSessionUpdate(ctx, {
    sessionUpdate: 'agent_message_chunk',
    content: {
      type: 'text',
      text: '\n\n*(Notice: Output reached max token length. Incomplete tool parameters have been safeguarded.)*'
    }
  });
}

async function runWrapup(
  ctx: TurnContext,
  stop: TurnStop,
  iteration: number
): Promise<{ iterations: number; posted: boolean }> {
  const budget = ctx.deps.config.wrapupIterations;
  if (budget <= 0) {
    return { iterations: 0, posted: false };
  }

  const { session } = ctx;
  const refuse = (call: GeminiFunctionCall): string | null =>
    isRepeatOfFailedCall(stop, call.name, call.args ?? {})
      ? refusedToolError(call.name, stop.reason === 'circuit_breaker' ? stop.rule : 'repeat')
      : null;

  const noticeContent: GeminiContent = { role: 'user', parts: [{ text: wrapupNotice(stop) }] };
  session.flushSteers();
  session.contents.push(noticeContent);

  const breaker = new ToolErrorBreaker();
  let callsMade = 0;
  let posted = false;

  try {
    while (callsMade < budget) {
      throwIfCancelled(ctx);
      session.flushSteers();
      callsMade += 1;

      const answer = await callModel(ctx, iteration + callsMade, { wrapup: true });
      const blockReason = answer.accumulator.blockReason();
      if (
        blockReason !== null ||
        answer.action === 'blocked' ||
        answer.action === 'malformed' ||
        answer.action === 'account' ||
        answer.action === 'history_invalid'
      ) {
        const why = blockReason ?? answer.accumulator.finishReason() ?? answer.action;
        answer.llmSpan?.end(why);
        throw new Error(`Wrap-up terminated with ${why}`);
      }

      const fnCalls = answer.accumulator.calls();
      if (answer.action === 'truncated' && fnCalls.length > 0) {
        answer.llmSpan?.end('Tool execution truncated during wrap-up.');
        appendTruncatedToolErrors(ctx, answer, fnCalls);
        continue;
      }

      if (fnCalls.length === 0) {
        if (answer.accumulator.text().length > 0) {
          session.contents.push(answer.accumulator.content());
        } else {
          removeUnansweredNotice(session, noticeContent);
        }
        answer.llmSpan?.end();
        break;
      }

      session.contents.push(answer.accumulator.content());
      answer.llmSpan?.end();

      const res = await executeToolCalls(ctx, fnCalls, breaker, refuse);
      if (res.posted || res.sent) {
        // The person has been told: another call could only post twice.
        posted = true;
        break;
      }
      if (res.tripped) {
        break;
      }
    }
  } catch (err: unknown) {
    throwIfCancelled(ctx);
    const msg = err instanceof Error ? err.message : String(err);
    process.stderr.write(`[gemini-acp:WARN] Session ${session.id}: wrap-up failed (${msg}); committing stopped turn.\n`);
    removeUnansweredNotice(session, noticeContent);
  }

  return { iterations: callsMade, posted };
}

function removeUnansweredNotice(session: SessionState, noticeContent: GeminiContent): void {
  const at = session.contents.indexOf(noticeContent);
  if (at !== -1 && !session.contents.slice(at + 1).some((m) => m.role === 'model')) {
    session.contents.splice(at, 1);
  }
}

function endStoppedTurn(
  ctx: TurnContext,
  stop: TurnStop,
  wrapupIterations: number
): { stopReason: AcpStopReason; usage: AcpUsageSummary } {
  throwIfCancelled(ctx);
  ctx.session.flushSteers();
  applyCompaction(ctx);
  emitSteerSpans(ctx, true);
  ctx.session.commit();

  const content = stopMessageOf(stop);
  ctx.turnSpan?.recordWrapup(wrapupIterations);
  ctx.turnSpan?.end('ERROR', content, stop.reason, describeTurnStop(stop));
  void ctx.deps.telemetry?.backgroundFlush();

  return {
    stopReason: stopReasonOf(stop),
    usage: ctx.usage.toAcp()
  };
}

/** Tells the client which of the session's MCP servers this turn has to do without. */
function reportUnavailableServers(ctx: TurnContext): void {
  for (const { name, reason } of ctx.session.mcp?.unavailable ?? []) {
    emitSessionUpdate(ctx, {
      sessionUpdate: 'agent_message_chunk',
      content: { type: 'text', text: `*(Notice: MCP server "${name}" is unavailable: ${reason}.)*\n\n` }
    });
  }
}

/**
 * The message that asks a turn to post an answer it only wrote, and how many times it may be sent; null when
 * nothing is to be asked, since the client shows the text or nobody waits for it. Buzz 1.x is known by the
 * tools it gives the session, a turn of buzz-acp by the event id in its prompt.
 */
function replyNudge(ctx: TurnContext, promptText: string): { text: string; times: number } | null {
  const times = ctx.deps.config.replyNudges;
  if (ctx.tools.some((tool) => postsBuzzMessage(ctx.session.mcp?.route(tool.name)))) {
    // Buzz 1.x wants a reply only when the message asks something or the turn has something to tell, so this
    // is said once: what the model writes after it is its decision.
    return awaitsBuzzReply(promptText) ? { text: mentionNudgeNotice(), times: Math.min(times, 1) } : null;
  }
  return parseNostrContext(promptText).eventId ? { text: replyNudgeNotice(), times } : null;
}

/** Runs one full ACP `session/prompt` turn on `session`. */
export async function runTurn(
  session: SessionState,
  id: string | number,
  promptText: string,
  deps: TurnDeps
): Promise<TurnResult> {
  const signal = session.abortController?.signal ?? new AbortController().signal;
  session.takeSnapshot();
  session.currentPromptIndex = session.contents.length;
  session.contents.push({ role: 'user', parts: [{ text: promptText }] });

  const turnSpan = deps.telemetry?.startTurnSpan(session.id, promptText, session.model);
  const usage = new TurnUsage();

  const ctx: TurnContext = {
    session,
    id,
    signal,
    turnSpan,
    usage,
    tools: [],
    mcp: session.mcp ?? deps.mcp,
    deps
  };

  let iteration = 0;
  let completedSteps = 0;
  let posted = false;
  // A Buzz 1.x post: not asked for or made again, but a model failure after it is still answered as an error.
  let sent = false;
  let nudged = 0;
  let stop: TurnStop | null = null;
  let streamedVisibleInTurn = false;
  let thoughtsOnlyTruncatedOnce = false;
  const breaker = new ToolErrorBreaker();

  try {
    throwIfCancelled(ctx);
    ctx.tools = await ctx.mcp.getDeclarations(signal);
    if (ctx.mcp.droppedCount > 0) {
      turnSpan?.recordToolsDropped?.(ctx.mcp.droppedCount);
    }
    throwIfCancelled(ctx);
    reportUnavailableServers(ctx);
    const nudge = replyNudge(ctx, promptText);

    while (iteration < deps.config.maxIterations) {
      throwIfCancelled(ctx);
      if (completedSteps > 0) {
        applyCompaction(ctx);
      }
      session.flushSteers();

      iteration += 1;
      let answer: ModelAnswer;
      try {
        answer = await stepModelCall(ctx, iteration);
      } catch (callErr: unknown) {
        if (session.cancelRequested || signal.aborted) {
          throw callErr;
        }
        if (callErr instanceof HistoryInvalidError) {
          throw callErr;
        }
        const cls = classifyGeminiError(callErr);
        const msg = callErr instanceof Error ? callErr.message : String(callErr);
        const canCommitCompleted =
          completedSteps > 0 && cls.errorClass !== 'auth' && cls.errorClass !== 'account';

        if (!canCommitCompleted) {
          throw callErr;
        }

        throwIfCancelled(ctx);
        session.flushSteers();
        applyCompaction(ctx);
        emitSteerSpans(ctx, true);
        session.commit();

        if (posted) {
          turnSpan?.end('ERROR', undefined, 'model_exhausted', msg);
          void deps.telemetry?.backgroundFlush();
          return { stopReason: 'max_turn_requests', usage: usage.toAcp() };
        }
        turnSpan?.end('ERROR', undefined, cls.errorClass, msg);
        void deps.telemetry?.backgroundFlush();
        return { error: msg, errorClass: cls.errorClass };
      }

      if (answer.accumulator.streamedVisible()) {
        streamedVisibleInTurn = true;
      }

      const blockReason = answer.accumulator.blockReason();
      const finishReason = answer.accumulator.finishReason();

      if (answer.action === 'history_invalid') {
        answer.llmSpan?.end(finishReason ?? 'MISSING_THOUGHT_SIGNATURE');
        throw new HistoryInvalidError('Gemini returned MISSING_THOUGHT_SIGNATURE');
      }

      if (answer.action === 'account') {
        answer.llmSpan?.end('PUP_LIMITED_DISABLED');
        const msg = 'account limited (PUP_LIMITED_DISABLED)';
        if (completedSteps > 0 && posted) {
          throwIfCancelled(ctx);
          session.flushSteers();
          applyCompaction(ctx);
          emitSteerSpans(ctx, true);
          session.commit();
        } else {
          session.rollback();
          emitSteerSpans(ctx, false);
        }
        turnSpan?.end('ERROR', undefined, 'account', msg);
        void deps.telemetry?.backgroundFlush();
        return { error: msg, errorClass: 'account' };
      }

      if (blockReason !== null || answer.action === 'blocked' || answer.action === 'malformed') {
        const why = blockReason ?? finishReason ?? answer.action;
        answer.llmSpan?.end(why);

        if (completedSteps === 0) {
          if (blockReason !== null || answer.action === 'blocked') {
            if (!streamedVisibleInTurn) {
              emitSessionUpdate(ctx, {
                sessionUpdate: 'agent_message_chunk',
                content: { type: 'text', text: `I cannot fulfill this request (${why}).` }
              });
            }
            session.rollback();
            emitSteerSpans(ctx, false);
            turnSpan?.end('ERROR', undefined, 'refusal', why);
            void deps.telemetry?.backgroundFlush();
            return { stopReason: 'refusal', usage: usage.toAcp() };
          }
          throw new Error(`model finished with ${why}`);
        }

        session.contents.push({ role: 'user', parts: [{ text: correctiveNotice(why) }] });
        if (breaker.record('__model_output__', '{}', why)) {
          stop = breakerStop(breaker);
          break;
        }
        continue;
      }

      const calls = answer.accumulator.calls();
      const text = answer.accumulator.text();

      if (answer.action === 'truncated') {
        if (calls.length > 0) {
          thoughtsOnlyTruncatedOnce = false;
          answer.llmSpan?.end('Tool execution truncated due to token limits.');
          appendTruncatedToolErrors(ctx, answer, calls);
          completedSteps += 1;
          continue;
        }
        if (text.length > 0) {
          thoughtsOnlyTruncatedOnce = false;
          session.contents.push(answer.accumulator.content());
          answer.llmSpan?.end();
          throwIfCancelled(ctx);
          session.flushSteers();
          applyCompaction(ctx);
          emitSteerSpans(ctx, true);
          session.commit();
          turnSpan?.end('OK', text);
          void deps.telemetry?.backgroundFlush();
          return { stopReason: 'max_tokens', usage: usage.toAcp() };
        }
        // Thoughts only (or includeThoughts:false empty text with continuationToken): allow at most one corrective retry.
        answer.llmSpan?.end(finishReason ?? 'MAX_TOKENS');
        if (!thoughtsOnlyTruncatedOnce && iteration < deps.config.maxIterations) {
          thoughtsOnlyTruncatedOnce = true;
          session.contents.push({ role: 'user', parts: [{ text: correctiveNotice(finishReason ?? 'MAX_TOKENS') }] });
          continue;
        }
        throwIfCancelled(ctx);
        session.flushSteers();
        applyCompaction(ctx);
        emitSteerSpans(ctx, true);
        session.commit();
        turnSpan?.end('OK', '');
        void deps.telemetry?.backgroundFlush();
        return { stopReason: 'max_tokens', usage: usage.toAcp() };
      }

      // action === 'answer' (STOP or equivalent completed response)
      thoughtsOnlyTruncatedOnce = false;
      if (calls.length === 0) {
        if (answer.accumulator.hasVisibleOutputOrCalls() || answer.accumulator.thoughtText().length > 0) {
          session.contents.push(answer.accumulator.content());
        } else if (session.contents.at(-1)?.role === 'user') {
          session.contents.push({ role: 'model', parts: [{ text: '' }] });
        }
        answer.llmSpan?.end();

        if (session.pendingSteers.length > 0) {
          if (iteration < deps.config.maxIterations) {
            continue;
          }
          session.flushSteers();
        }

        if (
          nudge &&
          !posted &&
          !sent &&
          text.trim() !== '' &&
          nudged < nudge.times &&
          iteration < deps.config.maxIterations
        ) {
          nudged += 1;
          session.contents.push({ role: 'user', parts: [{ text: nudge.text }] });
          continue;
        }

        throwIfCancelled(ctx);
        session.flushSteers();
        applyCompaction(ctx);
        emitSteerSpans(ctx, true);
        if (nudged > 0) {
          turnSpan?.recordReplyNudges(nudged);
        }
        session.commit();
        turnSpan?.end('OK', text);
        void deps.telemetry?.backgroundFlush();
        return { stopReason: 'end_turn', usage: usage.toAcp() };
      }

      session.contents.push(answer.accumulator.content());
      answer.llmSpan?.end();

      const res = await executeToolCalls(ctx, calls, breaker);
      completedSteps += 1;
      posted ||= res.posted;
      sent ||= res.sent;
      if (extractPostedEventId(text)) {
        posted = true;
      }

      throwIfCancelled(ctx);
      if (res.tripped) {
        stop = breakerStop(breaker);
        break;
      }
    }

    throwIfCancelled(ctx);

    const stopped: TurnStop = stop ?? { reason: 'iteration_limit', limit: deps.config.maxIterations };
    if (stopped.reason === 'iteration_limit') {
      emitSessionUpdate(ctx, {
        sessionUpdate: 'agent_message_chunk',
        content: {
          type: 'text',
          text: `\n\n*(Notice: iteration limit of ${deps.config.maxIterations.toString()} reached; the turn was stopped.)*`
        }
      });
    }
    if (nudged > 0) {
      turnSpan?.recordReplyNudges(nudged);
    }

    const wrapup = await runWrapup(ctx, stopped, iteration);
    return endStoppedTurn(ctx, stopped, wrapup.iterations);
  } catch (err: unknown) {
    const cancelled = session.cancelRequested || signal.aborted || err instanceof TurnCancelledError;
    session.rollback();
    emitSteerSpans(ctx, false);

    if (cancelled) {
      turnSpan?.end('CANCELLED');
      void deps.telemetry?.backgroundFlush();
      return { stopReason: 'cancelled', usage: usage.toAcp() };
    }

    const msg = err instanceof Error ? err.message : String(err);
    const errCls = err instanceof HistoryInvalidError ? 'history_invalid' : classifyGeminiError(err).errorClass;
    turnSpan?.end('ERROR', undefined, errCls, msg);
    void deps.telemetry?.backgroundFlush();
    return { error: msg, errorClass: errCls };
  }
}
