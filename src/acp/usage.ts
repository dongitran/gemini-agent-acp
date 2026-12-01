/**
 * usage.ts — Per-turn token accounting formatted for ACP `PromptResponse.usage`.
 */

import type { GeminiUsageMetadata } from '../types.js';

export interface AcpUsageSummary {
  inputTokens: number;
  outputTokens: number;
  thoughtTokens: number;
  cachedReadTokens: number;
  totalTokens: number;
}

/** Sums Gemini `usageMetadata` across all model calls of a single turn. */
export class TurnUsage {
  private inputTokens = 0;
  private cachedReadTokens = 0;
  private candidatesTokens = 0;
  private thoughtTokens = 0;

  /** Adds one Gemini model call's final cumulative `usageMetadata`. */
  add(u: GeminiUsageMetadata): void {
    const prompt = u.promptTokenCount ?? 0;
    const cached = u.cachedContentTokenCount ?? 0;
    const candidates = u.candidatesTokenCount ?? 0;
    const thoughts = u.thoughtsTokenCount ?? 0;

    this.inputTokens += Math.max(0, prompt - cached);
    this.cachedReadTokens += cached;
    this.candidatesTokens += candidates;
    this.thoughtTokens += thoughts;
  }

  /** Returns ACP per-turn usage (outputTokens includes thoughtTokens). */
  toAcp(): AcpUsageSummary {
    const outputTokens = this.candidatesTokens + this.thoughtTokens;
    return {
      inputTokens: this.inputTokens,
      outputTokens,
      thoughtTokens: this.thoughtTokens,
      cachedReadTokens: this.cachedReadTokens,
      totalTokens: this.inputTokens + this.cachedReadTokens + outputTokens
    };
  }
}
