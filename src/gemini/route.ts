/**
 * route.ts — Failover routing between primary and fallback models (ported from deepseek model-route.ts)
 * and per-model unsupported thinking-level step-down memory.
 */
import type { ThinkingLevel } from '../types.js';

export const FALLBACK_COOLDOWN_MS = 60_000;
export const MAX_FALLBACK_COOLDOWN_MS = 600_000;
export const FALLBACK_MIN_FIRST_EVENT_MS = 60_000;

export type FailoverReason = 'stall' | 'quota' | 'unavailable';

export interface Route {
  model: string;
  fallback: FailoverReason | 'cooldown' | null;
}

/** Pure failover router for one `(primary, fallback)` pair. */
export class ModelRouter {
  readonly fallback: string | null;
  private cooldownMs = 0;
  private stalledUntil = 0;
  private fallbackDisabled = false;

  constructor(
    readonly primary: string,
    fallback: string | null,
  ) {
    this.fallback = fallback === primary ? null : fallback;
  }

  /** Chooses the model for an attempt at `now` given `failedOn` from an immediately preceding failed attempt. */
  route(now: number, failedOn: string | null, why?: FailoverReason): Route {
    if (this.fallback === null || this.fallbackDisabled || failedOn === this.fallback) {
      return { model: this.primary, fallback: null };
    }
    if (failedOn === this.primary) {
      return { model: this.fallback, fallback: why ?? 'stall' };
    }
    return now < this.stalledUntil ? { model: this.fallback, fallback: 'cooldown' } : { model: this.primary, fallback: null };
  }

  /** Records a failover-class failure on `model` at `now` (optionally extending cooldown to 429 `retryDelayMs`). */
  noteFailover(model: string, now: number, minCooldownMs?: number): number {
    if (this.fallback === null || this.fallbackDisabled || model !== this.primary) {
      return 0;
    }
    const doubled = this.cooldownMs > 0 ? Math.min(MAX_FALLBACK_COOLDOWN_MS, this.cooldownMs * 2) : FALLBACK_COOLDOWN_MS;
    this.cooldownMs = doubled;
    const effective = Math.max(doubled, minCooldownMs ?? 0);
    this.stalledUntil = now + effective;
    return effective;
  }

  /** Clears primary cooldown when an attempt on `primary` succeeds. */
  noteAnswer(model: string): boolean {
    if (model !== this.primary || (this.cooldownMs === 0 && this.stalledUntil === 0)) {
      return false;
    }
    this.cooldownMs = 0;
    this.stalledUntil = 0;
    return true;
  }

  /** Permanently disables the fallback for this process (e.g., on 404/unsupported model_config) and clears cooldown. */
  disableFallback(): void {
    this.fallbackDisabled = true;
    this.cooldownMs = 0;
    this.stalledUntil = 0;
  }

  /** Returns first-event deadline (ms): fallback attempts wait at least 60 s for cold caches. */
  firstEventTimeoutMs(route: Route, timeoutMs: number): number {
    return route.fallback === null ? timeoutMs : Math.max(timeoutMs, FALLBACK_MIN_FIRST_EVENT_MS);
  }
}

/** Shares `ModelRouter` instances per `(primary, fallback)` pair across sessions. */
export class ModelRouterRegistry {
  private readonly routers = new Map<string, ModelRouter>();

  forModels(primary: string, fallback: string | null): ModelRouter {
    const normalizedFallback = fallback === primary ? null : fallback;
    const key = `${primary}\0${normalizedFallback ?? ''}`;
    let existing = this.routers.get(key);
    if (!existing) {
      existing = new ModelRouter(primary, normalizedFallback);
      this.routers.set(key, existing);
    }
    return existing;
  }
}

const STEP_DOWN_MAP: Record<ThinkingLevel, ThinkingLevel> = {
  MINIMAL: 'LOW',
  LOW: 'MINIMAL',
  MEDIUM: 'LOW',
  HIGH: 'MEDIUM',
  XHIGH: 'HIGH',
};

/** Remembers once-stepped-down thinking levels per `(model, configuredLevel)` for the process lifetime. */
export class ThinkingMemory {
  private readonly overrides = new Map<string, ThinkingLevel>();

  levelFor(model: string, configured: ThinkingLevel | undefined): ThinkingLevel | undefined {
    if (configured === undefined) {
      return undefined;
    }
    return this.overrides.get(`${model}\0${configured}`) ?? configured;
  }

  noteUnsupported(model: string, level: ThinkingLevel): ThinkingLevel {
    const adjusted = STEP_DOWN_MAP[level];
    this.overrides.set(`${model}\0${level}`, adjusted);
    return adjusted;
  }
}
