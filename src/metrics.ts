/**
 * metrics.ts — Cumulative OTLP run, latency, token, and dropped-tool metrics.
 * Off unless OTEL_EXPORTER_OTLP_METRICS_ENDPOINT is set; strictly fail-open.
 */

import { OTLPMetricExporter } from '@opentelemetry/exporter-metrics-otlp-proto';
import { emptyResource } from '@opentelemetry/resources';
import {
  AggregationType,
  MeterProvider,
  PeriodicExportingMetricReader,
  type MetricReader
} from '@opentelemetry/sdk-metrics';
import { DEFAULT_MODEL, parsePositiveInt, type Env } from './config.js';
import { PACKAGE_VERSION } from './package-info.js';
import type { MetricsPort, RunRecord } from './ports.js';

export interface MetricBaseLabels {
  agent: string;
  community: string;
  account: string;
}

export interface MetricsOptions {
  reader?: MetricReader;
}

const TOKEN_TYPES = ['input', 'cache_read', 'output', 'thinking'] as const;
const DURATION_BUCKETS = [1, 5, 15, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200];

let exportErrors = 0;

function logMetricError(err: unknown): void {
  exportErrors += 1;
  if (exportErrors === 1 || exportErrors % 100 === 0) {
    const msg = err instanceof Error ? err.message : String(err);
    process.stderr.write(`[gemini-acp:METRICS] Export failed (#${exportErrors.toString()}): ${msg}\n`);
  }
}

/** Reads fixed metric identity labels from env, never reading keys or secrets. */
export function metricLabels(env: Env = process.env): MetricBaseLabels {
  return {
    agent: env.AGENT_ID ?? '',
    community: env.AGENT_COMMUNITY ?? '',
    account: env.GEMINI_ACCOUNT ?? ''
  };
}

/** Initializes fail-open OTLP metrics; returns `null` when metrics endpoint is unset (unless test `reader` given). */
export function initMetrics(
  env: Env = process.env,
  options: MetricsOptions = {}
): (MetricsPort & { flush(timeoutMs?: number): Promise<void> }) | null {
  const endpoint = (env.OTEL_EXPORTER_OTLP_METRICS_ENDPOINT ?? '').trim();
  if (!endpoint && !options.reader) {
    return null;
  }

  try {
    let reader = options.reader;
    if (!reader) {
      const exporter = new OTLPMetricExporter({
        url: endpoint,
        timeoutMillis: parsePositiveInt(env.OTEL_EXPORTER_OTLP_METRICS_TIMEOUT ?? '') ?? 5000
      });
      const interval = parsePositiveInt(env.OTEL_METRIC_EXPORT_INTERVAL ?? '') ?? 15_000;
      const exportTimeout = Math.min(parsePositiveInt(env.OTEL_METRIC_EXPORT_TIMEOUT ?? '') ?? 5000, interval);
      reader = new PeriodicExportingMetricReader({
        exporter,
        exportIntervalMillis: interval,
        exportTimeoutMillis: exportTimeout
      });
    }

    const provider = new MeterProvider({
      resource: emptyResource(),
      readers: [reader],
      views: [
        {
          instrumentName: 'gemini_run_duration_seconds',
          aggregation: {
            type: AggregationType.EXPLICIT_BUCKET_HISTOGRAM,
            options: { boundaries: DURATION_BUCKETS }
          }
        }
      ]
    });

    const meter = provider.getMeter('gemini-agent-acp', PACKAGE_VERSION);
    const runs = meter.createCounter('gemini_runs_total', {
      description: 'Gemini model attempts by outcome, error class, and HTTP code'
    });
    const durations = meter.createHistogram('gemini_run_duration_seconds', {
      description: 'Duration of a Gemini model attempt',
      unit: 's'
    });
    const tokens = meter.createCounter('gemini_tokens_total', {
      description: 'Tokens reported by Gemini attempts by type'
    });
    const toolsDropped = meter.createCounter('gemini_tools_dropped_total', {
      description: 'MCP tool declarations dropped after failing schema validation'
    });

    const base = metricLabels(env);
    const seededModels = new Set<string>();

    const ensureSeeded = (model: string): void => {
      if (!model || seededModels.has(model)) {
        return;
      }
      seededModels.add(model);
      for (const type of TOKEN_TYPES) {
        tokens.add(0, { ...base, model, type });
      }
    };

    const initialModel = (env.GEMINI_MODEL ?? '').trim().replace(/^models\//, '') || DEFAULT_MODEL;
    ensureSeeded(initialModel);

    const flush = async (timeoutMs = 1500): Promise<void> => {
      let timer: NodeJS.Timeout | undefined;
      try {
        await Promise.race([
          provider.forceFlush().catch((err: unknown) => logMetricError(err)),
          new Promise<void>((resolve) => {
            timer = setTimeout(resolve, timeoutMs);
            timer.unref();
          })
        ]);
      } finally {
        if (timer) {
          clearTimeout(timer);
        }
      }
    };

    return {
      recordRun(r: RunRecord): void {
        try {
          const effectiveModel = r.servedModel ?? r.model;
          ensureSeeded(effectiveModel);
          runs.add(1, {
            ...base,
            model: effectiveModel,
            outcome: r.outcome,
            error_class: r.errorClass ?? '',
            http_code: r.httpCode !== undefined ? r.httpCode.toString() : ''
          });
          durations.record(Math.max(0, r.durationMs / 1000), {
            ...base,
            model: effectiveModel,
            outcome: r.outcome
          });

          if (r.usage) {
            const cached = r.usage.cachedContentTokenCount ?? 0;
            const input = Math.max(0, (r.usage.promptTokenCount ?? 0) - cached);
            const output = r.usage.candidatesTokenCount ?? 0;
            const thinking = r.usage.thoughtsTokenCount ?? 0;
            const amounts: Record<(typeof TOKEN_TYPES)[number], number> = {
              input,
              cache_read: cached,
              output,
              thinking
            };
            for (const type of TOKEN_TYPES) {
              if (amounts[type] > 0) {
                tokens.add(amounts[type], { ...base, model: effectiveModel, type });
              }
            }
          }
        } catch (err: unknown) {
          logMetricError(err);
        }
      },

      recordToolDropped(tool: string): void {
        try {
          toolsDropped.add(1, {
            agent: base.agent,
            community: base.community,
            tool
          });
        } catch (err: unknown) {
          logMetricError(err);
        }
      },

      flush,

      async shutdown(): Promise<void> {
        let timer: NodeJS.Timeout | undefined;
        try {
          await Promise.race([
            provider.shutdown().catch((err: unknown) => logMetricError(err)),
            new Promise<void>((resolve) => {
              timer = setTimeout(resolve, 1500);
              timer.unref();
            })
          ]);
        } catch (err: unknown) {
          logMetricError(err);
        } finally {
          if (timer) {
            clearTimeout(timer);
          }
        }
      }
    };
  } catch (err: unknown) {
    logMetricError(err);
    return null;
  }
}
