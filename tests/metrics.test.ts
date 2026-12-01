import { AggregationTemporality, InMemoryMetricExporter, PeriodicExportingMetricReader, type ResourceMetrics } from '@opentelemetry/sdk-metrics';
import { afterEach, describe, expect, it } from 'vitest';
import { initMetrics, metricLabels } from '../src/metrics.js';

function collect(
  exporter: InMemoryMetricExporter
): Map<string, Array<{ attributes: Record<string, unknown>; value: unknown }>> {
  const out = new Map<string, Array<{ attributes: Record<string, unknown>; value: unknown }>>();
  const batches: ResourceMetrics[] = exporter.getMetrics();
  const last = batches.at(-1);
  for (const scope of last?.scopeMetrics ?? []) {
    for (const metric of scope.metrics) {
      out.set(
        metric.descriptor.name,
        metric.dataPoints.map((dp) => ({ attributes: dp.attributes as Record<string, unknown>, value: dp.value }))
      );
    }
  }
  return out;
}

describe('metricLabels & initMetrics', () => {
  const saved = { ...process.env };
  afterEach(() => {
    process.env = { ...saved };
  });

  it('reads base labels from env and never exposes secrets', () => {
    const labels = metricLabels({
      AGENT_ID: 'elio-twin',
      AGENT_COMMUNITY: 'zeusadm',
      GEMINI_ACCOUNT: 'slot-1',
      GEMINI_API_KEY: 'AQ.secret_never_export'
    });
    expect(labels).toEqual({ agent: 'elio-twin', community: 'zeusadm', account: 'slot-1' });
    expect(JSON.stringify(labels)).not.toContain('AQ.secret');
  });

  it('returns null when OTEL_EXPORTER_OTLP_METRICS_ENDPOINT is unset', () => {
    expect(initMetrics({})).toBeNull();
  });

  it('seeds zero token series, records attempts using servedModel, tokens, durations, and dropped tools', async () => {
    const exporter = new InMemoryMetricExporter(AggregationTemporality.CUMULATIVE);
    const reader = new PeriodicExportingMetricReader({ exporter, exportIntervalMillis: 3_600_000 });
    const env = {
      AGENT_ID: 'elio-twin',
      AGENT_COMMUNITY: 'zeusadm',
      GEMINI_MODEL: 'gemini-3.8-flash',
      GEMINI_ACCOUNT: '1',
      OTEL_EXPORTER_OTLP_METRICS_ENDPOINT: 'http://unused.invalid/v1/metrics'
    };

    const m = initMetrics(env, { reader }) as NonNullable<ReturnType<typeof initMetrics>> & {
      flush: () => Promise<void>;
    };
    expect(m).not.toBeNull();

    await m.flush();
    const seeded = collect(exporter).get('gemini_tokens_total')!;
    expect(Object.fromEntries(seeded.map((d) => [d.attributes.type, d.value]))).toEqual({
      input: 0,
      cache_read: 0,
      output: 0,
      thinking: 0
    });

    m.recordRun({
      model: 'gemini-3.5-flash',
      servedModel: 'gemini-3.6-flash',
      outcome: 'ok',
      durationMs: 1200,
      usage: {
        promptTokenCount: 1000,
        cachedContentTokenCount: 400,
        candidatesTokenCount: 50,
        thoughtsTokenCount: 25
      }
    });
    m.recordRun({
      model: 'gemini-3.8-flash',
      outcome: 'error',
      errorClass: 'quota',
      httpCode: 429,
      durationMs: 500
    });
    m.recordToolDropped('bad_tool');

    await m.flush();
    const metrics = collect(exporter);

    expect(metrics.get('gemini_runs_total')).toEqual(
      expect.arrayContaining([
        {
          attributes: {
            agent: 'elio-twin',
            community: 'zeusadm',
            model: 'gemini-3.6-flash',
            account: '1',
            outcome: 'ok',
            error_class: '',
            http_code: ''
          },
          value: 1
        },
        {
          attributes: {
            agent: 'elio-twin',
            community: 'zeusadm',
            model: 'gemini-3.8-flash',
            account: '1',
            outcome: 'error',
            error_class: 'quota',
            http_code: '429'
          },
          value: 1
        }
      ])
    );

    const flash36Tokens = metrics
      .get('gemini_tokens_total')!
      .filter((d) => d.attributes.model === 'gemini-3.6-flash');
    expect(Object.fromEntries(flash36Tokens.map((d) => [d.attributes.type, d.value]))).toEqual({
      input: 600,
      cache_read: 400,
      output: 50,
      thinking: 25
    });

    const durations = metrics.get('gemini_run_duration_seconds')!;
    expect(durations.find((d) => d.attributes.model === 'gemini-3.6-flash')?.value).toMatchObject({
      count: 1,
      sum: 1.2
    });

    expect(metrics.get('gemini_tools_dropped_total')).toEqual([
      { attributes: { agent: 'elio-twin', community: 'zeusadm', tool: 'bad_tool' }, value: 1 }
    ]);

    await m.shutdown();
  });

  it('never throws into a turn when the OTLP metrics exporter is unreachable', async () => {
    const m = initMetrics({
      AGENT_ID: 't',
      AGENT_COMMUNITY: 'c',
      OTEL_EXPORTER_OTLP_METRICS_ENDPOINT: 'http://127.0.0.1:9/v1/metrics'
    }) as NonNullable<ReturnType<typeof initMetrics>> & { flush?: (ms?: number) => Promise<void> };
    expect(m).not.toBeNull();
    m.recordRun({ model: 'gemini-3.8-flash', outcome: 'error', errorClass: 'network', durationMs: 200 });
    m.recordToolDropped('x');
    await expect(m.flush?.(200) ?? Promise.resolve()).resolves.toBeUndefined();
    await expect(m.shutdown()).resolves.toBeUndefined();
  });

  it('validates GEMINI_MODEL before seeding zero token series', async () => {
    const exporter = new InMemoryMetricExporter(AggregationTemporality.CUMULATIVE);
    const reader = new PeriodicExportingMetricReader({ exporter, exportIntervalMillis: 3_600_000 });
    const m = initMetrics(
      {
        GEMINI_MODEL: '../bad/model',
        OTEL_EXPORTER_OTLP_METRICS_ENDPOINT: 'http://unused.invalid/v1/metrics'
      },
      { reader }
    ) as NonNullable<ReturnType<typeof initMetrics>> & { flush: () => Promise<void> };
    await m.flush();
    const seeded = collect(exporter).get('gemini_tokens_total')!;
    expect(seeded.every((d) => d.attributes.model === 'gemini-3.8-flash')).toBe(true);
    await m.shutdown();
  });
});
