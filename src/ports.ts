import type {
  ErrorClass,
  GeminiContent,
  GeminiGenerateRequest,
  GeminiUsageMetadata,
} from './types.js';

/** Attempt-level run record published as OTLP metrics (when configured). */
export interface RunRecord {
  model: string;
  servedModel?: string;
  outcome: 'ok' | 'cancelled' | 'error';
  errorClass?: ErrorClass;
  httpCode?: number;
  durationMs: number;
  usage?: GeminiUsageMetadata;
}

/** OTLP cumulative metrics sink interface; null / no-op when OTLP metrics endpoint is unset. */
export interface MetricsPort {
  recordRun(r: RunRecord): void;
  recordToolDropped(tool: string): void;
  shutdown(): Promise<void>;
}

/** Per-attempt OpenInference LLM span port. */
export interface LlmSpanPort {
  recordRequest(req: GeminiGenerateRequest): void;
  recordAnswer(a: {
    content: GeminiContent | null;
    finishReason: string | null;
    usage?: GeminiUsageMetadata;
    servedModel?: string;
  }): void;
  setAttributes(a: Record<string, string | number | boolean>): void;
  end(error?: string): void;
}

/** Per-turn root OpenInference AGENT span port. */
export interface TurnSpanPort {
  startLlmSpan(model: string, attempt: { retry: number; fallback: string | null }): LlmSpanPort;
  startToolSpan(id: string, name: string, args: Record<string, unknown>): void;
  endToolSpan(id: string, output: string, isError: boolean, name: string): void;
  recordSteer(s: { eventId?: string; text: string; delivered: boolean }): void;
  recordWrapup(n: number): void;
  recordReplyNudges(n: number): void;
  recordUsage?(u: GeminiUsageMetadata): void;
  recordToolsDropped?(count: number): void;
  end(status: 'OK' | 'ERROR' | 'CANCELLED', output?: string, reason?: string, detail?: string): void;
}

/** Telemetry service factory port (OpenInference Arize Phoenix). */
export interface TelemetryPort {
  startTurnSpan(sessionId: string, promptText: string, model: string): TurnSpanPort | undefined;
  backgroundFlush(timeoutMs?: number): Promise<void>;
  shutdown(): Promise<void>;
}
