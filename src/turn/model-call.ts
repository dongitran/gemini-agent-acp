/**
 * model-call.ts — Single-step Gemini model caller with history validation, per-attempt
 * metrics and spans, failover routing, retry backoff, and thinking-level step-down memory.
 */

import { setTimeout as sleep } from 'node:timers/promises';
import type { SessionState } from '../acp/session.js';
import type { TurnUsage } from '../acp/usage.js';
import { isWellFormedApiKey } from '../config.js';
import { buildRequest, streamGenerateContent } from '../gemini/client.js';
import {
  classifyGeminiError,
  MalformedApiKeyError,
  MissingApiKeyError,
  ModelHttpError,
  retryDelayMs,
  unsupportedThinkingLevel
} from '../gemini/errors.js';
import { requestShape, validateContents } from '../gemini/history.js';
import type { FailoverReason, ModelRouterRegistry, ThinkingMemory } from '../gemini/route.js';
import { finishActionOf, type FinishAction, type GeminiStreamAccumulator } from '../gemini/sse.js';
import type { McpClient, McpTools } from '../mcp-client.js';
import type { LlmSpanPort, MetricsPort, TelemetryPort, TurnSpanPort } from '../ports.js';
import type {
  ErrorClass,
  GeminiFunctionDeclaration,
  GeminiThinkingConfig,
  SafetySetting,
  ThinkingLevel
} from '../types.js';

const INPUT_TOKEN_LIMIT = 1_048_576;

export interface LoopConfig {
  baseUrl: string | null;
  baseUrlError?: string;
  apiVersion: string;
  apiKey: string | null;
  fallbackModel: string | null;
  thinking: { primary: GeminiThinkingConfig | null; fallback: GeminiThinkingConfig | null };
  temperature?: number;
  safetySettings?: SafetySetting[];
  store?: boolean;
  requestTimeoutMs: number;
  firstEventTimeoutMs: number;
  maxRetries: number;
  maxIterations: number;
  wrapupIterations: number;
  replyNudges: number;
  maxHistoryUnits: number | null;
  lookupTools: ReadonlySet<string>;
  account?: string;
  redact?: (s: string) => string;
}

export interface TurnDeps {
  mcp: McpClient;
  telemetry: TelemetryPort | null;
  metrics: MetricsPort | null;
  routers: ModelRouterRegistry;
  thinking: ThinkingMemory;
  config: LoopConfig;
  send?: (frame: object) => void;
}

export interface TurnContext {
  session: SessionState;
  id: string | number;
  signal: AbortSignal;
  turnSpan?: TurnSpanPort;
  usage: TurnUsage;
  tools: GeminiFunctionDeclaration[];
  /** The session's tools: its own MCP servers if it has any, else the shared client. */
  mcp: McpTools;
  deps: TurnDeps;
}

export interface ModelAnswer {
  accumulator: GeminiStreamAccumulator;
  model: string;
  action: FinishAction;
  llmSpan?: LlmSpanPort;
}

/** Thrown when conversation history violates Gemini's structural or signature invariants. */
export class HistoryInvalidError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'HistoryInvalidError';
  }
}

export function emitSessionUpdate(ctx: TurnContext, update: Record<string, unknown>): void {
  ctx.deps.send?.({
    jsonrpc: '2.0',
    method: 'session/update',
    params: {
      sessionId: ctx.session.id,
      update
    }
  });
}

function buildThinkingConfigForRoute(
  ctx: TurnContext,
  targetModel: string,
  isFallbackModel: boolean
): { config: GeminiThinkingConfig | null; configuredLevel?: ThinkingLevel; effectiveLevel?: ThinkingLevel } {
  const { thinking } = ctx.deps.config;
  const includeThoughts = Boolean(thinking.primary?.includeThoughts || thinking.fallback?.includeThoughts);

  let configuredLevel: ThinkingLevel | undefined;
  let budget: number | undefined;

  if (isFallbackModel) {
    configuredLevel = thinking.fallback?.thinkingLevel;
  } else {
    configuredLevel = ctx.session.thinkingLevelOverridden
      ? ctx.session.thinkingLevel
      : (ctx.session.thinkingLevel ?? thinking.primary?.thinkingLevel);
    if (!ctx.session.thinkingLevelOverridden && configuredLevel === undefined) {
      budget = thinking.primary?.thinkingBudget;
    }
  }

  const effectiveLevel =
    configuredLevel !== undefined ? ctx.deps.thinking.levelFor(targetModel, configuredLevel) : undefined;

  const out: GeminiThinkingConfig = {};
  if (effectiveLevel !== undefined) {
    out.thinkingLevel = effectiveLevel;
  } else if (budget !== undefined) {
    out.thinkingBudget = budget;
  }
  if (includeThoughts && (Object.keys(out).length > 0 || thinking.primary?.includeThoughts || thinking.fallback?.includeThoughts)) {
    out.includeThoughts = true;
  }

  return {
    config: Object.keys(out).length > 0 ? out : null,
    configuredLevel,
    effectiveLevel
  };
}

function finishErrorClass(action: FinishAction, blockReason: string | null): ErrorClass | undefined {
  if (blockReason !== null || action === 'blocked') {
    return 'refusal';
  }
  if (action === 'malformed') {
    return 'malformed_output';
  }
  if (action === 'account') {
    return 'account';
  }
  if (action === 'history_invalid') {
    return 'history_invalid';
  }
  return undefined;
}

/**
 * Executes one logical model call (including retries on pre-stream transient errors,
 * primary/fallback cooldown routing, and once-per-model thinking-level step-down).
 */
export async function callModel(
  ctx: TurnContext,
  iteration: number,
  opts?: { wrapup?: boolean; overrideModel?: string }
): Promise<ModelAnswer> {
  const { session, deps } = ctx;
  const { config } = deps;

  if (!config.apiKey) {
    throw new MissingApiKeyError();
  }
  if (!isWellFormedApiKey(config.apiKey)) {
    throw new MalformedApiKeyError();
  }
  if (config.baseUrl === null) {
    throw new Error(config.baseUrlError ?? 'GEMINI_BASE_URL is invalid');
  }

  const router = deps.routers.forModels(session.model, config.fallbackModel);
  const steppedDownModels = new Set<string>();
  const includeThoughts = Boolean(config.thinking.primary?.includeThoughts || config.thinking.fallback?.includeThoughts);

  let failedOn: string | null = null;
  let failReason: FailoverReason | undefined;
  let retry = 0;
  let thinkingAdjusted = false;

  for (;;) {
    if (ctx.signal.aborted || session.cancelRequested) {
      throw new DOMException('Turn cancelled', 'AbortError');
    }

    const validation = validateContents(session.contents);
    if (!validation.ok) {
      process.stderr.write(
        `[gemini-acp:ERROR] Invalid request history (${validation.problem}); shape: ${requestShape(session.contents)}\n`
      );
      throw new HistoryInvalidError(validation.problem);
    }

    const route: { model: string; fallback: string | null } = opts?.overrideModel
      ? {
          model: opts.overrideModel,
          fallback: opts.overrideModel !== session.model ? 'retry' : null
        }
      : router.route(Date.now(), failedOn, failReason);

    const isFallbackTarget = route.model !== session.model;
    const thinkingSel = buildThinkingConfigForRoute(ctx, route.model, isFallbackTarget);
    if (thinkingSel.configuredLevel !== undefined && thinkingSel.effectiveLevel !== thinkingSel.configuredLevel) {
      thinkingAdjusted = true;
    }

    const request = buildRequest({
      contents: structuredClone(session.contents),
      systemInstruction: session.systemInstruction ?? undefined,
      tools: ctx.tools,
      temperature: config.temperature,
      thinkingConfig: thinkingSel.config,
      safetySettings: config.safetySettings,
      store: config.store
    });

    const llmSpan = ctx.turnSpan?.startLlmSpan(route.model, {
      retry,
      fallback: typeof route.fallback === 'string' ? route.fallback : null
    });
    llmSpan?.recordRequest(request);
    if (opts?.wrapup) {
      llmSpan?.setAttributes({ 'gemini.wrapup': true });
    }

    const effectiveFirstEventTimeout = router.firstEventTimeoutMs(
      { model: route.model, fallback: route.fallback !== null ? 'cooldown' : null },
      config.firstEventTimeoutMs
    );

    let streamedToClient = false;
    const startedAt = Date.now();

    try {
      const { accumulator, stats } = await streamGenerateContent({
        baseUrl: config.baseUrl,
        baseUrlError: config.baseUrlError,
        apiVersion: config.apiVersion,
        model: route.model,
        apiKey: config.apiKey,
        request,
        requestTimeoutMs: config.requestTimeoutMs,
        firstEventTimeoutMs: effectiveFirstEventTimeout,
        signal: ctx.signal,
        redact: config.redact,
        onThoughtDelta: includeThoughts
          ? (delta) => {
              streamedToClient = true;
              emitSessionUpdate(ctx, {
                sessionUpdate: 'agent_thought_chunk',
                content: { type: 'text', text: delta }
              });
            }
          : undefined,
        onTextDelta: (delta) => {
          streamedToClient = true;
          emitSessionUpdate(ctx, {
            sessionUpdate: 'agent_message_chunk',
            content: { type: 'text', text: delta }
          });
        }
      });

      if (ctx.signal.aborted || session.cancelRequested) {
        llmSpan?.end('Turn aborted by client cancellation');
        deps.metrics?.recordRun({
          model: route.model,
          servedModel: accumulator.servedModel() ?? undefined,
          outcome: 'cancelled',
          durationMs: Date.now() - startedAt
        });
        throw new DOMException('Turn cancelled', 'AbortError');
      }

      const action = finishActionOf(accumulator.finishReason());
      const blockReason = accumulator.blockReason();
      const errCls = finishErrorClass(action, blockReason);
      const usage = accumulator.usage();

      deps.metrics?.recordRun({
        model: route.model,
        servedModel: accumulator.servedModel() ?? undefined,
        outcome: errCls === undefined ? 'ok' : 'error',
        ...(errCls !== undefined ? { errorClass: errCls } : {}),
        durationMs: Date.now() - startedAt,
        usage
      });

      const spanAttrs: Record<string, string | number | boolean> = {
        'gemini.requested_model': route.model,
        'gemini.iteration': iteration
      };
      if (stats.firstEventMs !== null) {
        spanAttrs['gemini.first_event_ms'] = stats.firstEventMs;
      }
      if (stats.end !== null) {
        spanAttrs['gemini.stream_end'] = stats.end;
      }
      if (thinkingAdjusted) {
        spanAttrs['gemini.thinking_adjusted'] = true;
      }
      if (accumulator.finishReason() !== null) {
        spanAttrs['gemini.finish_reason'] = accumulator.finishReason()!;
      }
      if (blockReason !== null) {
        spanAttrs['gemini.block_reason'] = blockReason;
      }
      llmSpan?.setAttributes(spanAttrs);

      llmSpan?.recordAnswer({
        content: accumulator.calls().length > 0 || accumulator.text() !== '' ? accumulator.content() : null,
        finishReason: accumulator.finishReason() ?? blockReason,
        usage,
        servedModel: accumulator.servedModel() ?? undefined
      });

      ctx.usage.add(usage);
      ctx.turnSpan?.recordUsage?.(usage);

      const used =
        (usage.promptTokenCount ?? 0) + (usage.candidatesTokenCount ?? 0) + (usage.thoughtsTokenCount ?? 0);
      emitSessionUpdate(ctx, {
        sessionUpdate: 'usage_update',
        used,
        size: INPUT_TOKEN_LIMIT
      });

      if (!opts?.overrideModel) {
        router.noteAnswer(route.model);
      }

      return { accumulator, model: route.model, action, llmSpan };
    } catch (err: unknown) {
      if (ctx.signal.aborted || session.cancelRequested) {
        llmSpan?.end('Turn cancelled');
        deps.metrics?.recordRun({
          model: route.model,
          outcome: 'cancelled',
          durationMs: Date.now() - startedAt
        });
        throw err;
      }

      const msg = err instanceof Error ? err.message : String(err);
      const cls =
        err instanceof HistoryInvalidError
          ? { errorClass: 'history_invalid' as const, retryable: false, failover: false }
          : classifyGeminiError(err);

      llmSpan?.end(msg);
      deps.metrics?.recordRun({
        model: route.model,
        outcome: 'error',
        errorClass: cls.errorClass,
        ...(cls.httpCode !== undefined ? { httpCode: cls.httpCode } : {}),
        durationMs: Date.now() - startedAt
      });

      if (cls.errorClass === 'history_invalid' && !(err instanceof HistoryInvalidError)) {
        process.stderr.write(
          `[gemini-acp:ERROR] Server rejected conversation history (${msg}); shape: ${requestShape(session.contents)}\n`
        );
      }

      // Unsupported thinking level steps down once per model without counting against GEMINI_MAX_RETRIES.
      const badLevel = unsupportedThinkingLevel(msg);
      if (cls.errorClass === 'model_config' && badLevel !== null && !streamedToClient && !steppedDownModels.has(route.model)) {
        steppedDownModels.add(route.model);
        deps.thinking.noteUnsupported(route.model, badLevel);
        thinkingAdjusted = true;
        process.stderr.write(
          `[gemini-acp:WARN] Stepping down unsupported thinking level ${badLevel} on ${route.model} and retrying.\n`
        );
        continue;
      }

      // Permanent model_config failure on fallback disables fallback for the process and ends primary cooldown.
      if (cls.errorClass === 'model_config' && isFallbackTarget && router.fallback !== null) {
        router.disableFallback();
        process.stderr.write(
          `[gemini-acp:WARN] Disabling fallback model ${route.model} after ${msg}; returning to ${router.primary}.\n`
        );
        if (!streamedToClient && !opts?.overrideModel) {
          failedOn = null;
          failReason = undefined;
          continue;
        }
      }

      if (!opts?.overrideModel && cls.failover) {
        const reason = cls.errorClass as FailoverReason;
        if (route.model === router.primary && router.fallback !== null) {
          const minCooldown =
            cls.errorClass === 'quota' && err instanceof ModelHttpError ? err.retryDelayMs : undefined;
          router.noteFailover(route.model, Date.now(), minCooldown);
          failedOn = route.model;
          failReason = reason;
        } else if (route.model === router.fallback) {
          failedOn = route.model;
          failReason = reason;
        } else {
          failedOn = null;
          failReason = undefined;
        }
      } else {
        failedOn = route.model === router.fallback && cls.retryable ? route.model : null;
        failReason = undefined;
      }

      if (streamedToClient || retry >= config.maxRetries || !cls.retryable) {
        throw err;
      }

      const nextRoute: { model: string; fallback: string | null } = opts?.overrideModel
        ? { model: route.model, fallback: null }
        : router.route(Date.now(), failedOn, failReason);

      const switchedModel = nextRoute.model !== route.model;
      let delayMs = 0;
      if (!switchedModel) {
        const retryAfter = err instanceof ModelHttpError ? err.retryDelayMs : undefined;
        delayMs =
          retryAfter !== undefined
            ? Math.max(retryDelayMs(retry + 1), Math.min(retryAfter, 60_000))
            : retryDelayMs(retry + 1);
      }

      retry += 1;
      if (delayMs > 0) {
        await sleep(delayMs, undefined, { signal: ctx.signal });
      }
    }
  }
}
