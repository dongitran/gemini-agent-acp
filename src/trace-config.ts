/**
 * trace-config.ts — Resolves OpenTelemetry capture flags, span limits, and exporter timeouts.
 */

import { parsePositiveInt, type Env } from './config.js';

export const DEFAULT_LLM_MESSAGE_MAX_CHARS = 65_536;
export const DEFAULT_LLM_MESSAGES_MAX = 400;
export const DEFAULT_LLM_MESSAGES_MAX_TOTAL_CHARS = 524_288;
export const MIN_LLM_MESSAGES_MAX = 3;
export const MIN_LLM_MESSAGE_MAX_CHARS = 64;

export const PAYLOAD_MAX_CHARS = 8192;
export const PAYLOAD_TRUNCATION_MARKER = '... [TRUNCATED]';
export const TOOL_OUTPUT_MAX_RECORDED_CHARS = PAYLOAD_MAX_CHARS + PAYLOAD_TRUNCATION_MARKER.length;

const CAPTURE_ATTRIBUTE_COUNT_LIMIT = 4096;
const CAPTURE_EXPORT_TIMEOUT_MS = 10_000;
const CAPTURE_MAX_EXPORT_BATCH_SIZE = 32;

const LEGACY_ATTRIBUTE_VALUE_LENGTH_LIMIT = 8192;
const LEGACY_EXPORT_TIMEOUT_MS = 1500;
const LEGACY_MAX_EXPORT_BATCH_SIZE = 128;
const MAX_QUEUE_SIZE = 2048;
const SCHEDULED_DELAY_MS = 5000;

export type ToolOutputCapture = { mode: 'none' } | { mode: 'all' } | { mode: 'list'; patterns: string[] };

export interface SpanLimitSettings {
  attributeCountLimit?: number;
  attributeValueLengthLimit: number;
}

export interface ExporterSettings {
  timeoutMillis: number;
}

export interface BatchSettings {
  maxQueueSize: number;
  maxExportBatchSize: number;
  scheduledDelayMillis: number;
  exportTimeoutMillis: number;
}

export interface TraceSettings {
  captureLlmMessages: boolean;
  captureLlmToolSchemas: boolean;
  toolOutput: ToolOutputCapture;
  llmMessageMaxChars: number;
  llmMessagesMax: number;
  llmMessagesMaxTotalChars: number;
  spanLimits: SpanLimitSettings;
  exporter: ExporterSettings;
  batch: BatchSettings;
}

export interface TraceSettingsResolution {
  settings: TraceSettings;
  warnings: string[];
}

export function capturesAnything(settings: TraceSettings): boolean {
  return settings.captureLlmMessages || settings.toolOutput.mode !== 'none';
}

function resolveFlag(env: Env, name: string, warnings: string[]): boolean {
  const raw = (env[name] ?? '').trim();
  const value = raw.toLowerCase();
  if (value === 'true') {
    return true;
  }
  if (value !== '' && value !== 'false') {
    warnings.push(`Ignoring ${name}="${raw}": expected "true" or "false"; it stays off.`);
  }
  return false;
}

const TOOL_NAME_PATTERN = /^[a-z0-9_./*-]+$/;
const TOOL_OUTPUT_OFF = new Set(['', 'false', '0', 'no', 'off', 'none', 'disabled']);
const TOOL_OUTPUT_ON_LOOKALIKES = new Set(['1', 'yes', 'on', 'enabled', 'all']);

function resolveToolOutput(env: Env, warnings: string[]): ToolOutputCapture {
  const name = 'OTEL_CAPTURE_TOOL_OUTPUT';
  const raw = (env[name] ?? '').trim();
  const value = raw.toLowerCase();
  if (TOOL_OUTPUT_OFF.has(value)) {
    return { mode: 'none' };
  }
  if (value === 'true') {
    return { mode: 'all' };
  }
  if (TOOL_OUTPUT_ON_LOOKALIKES.has(value)) {
    warnings.push(`Ignoring ${name}="${raw}": write "true" to record every tool's output; no tool output is recorded.`);
    return { mode: 'none' };
  }
  const patterns = value.split(',').map((pattern) => pattern.trim());
  if (patterns.some((pattern) => !TOOL_NAME_PATTERN.test(pattern))) {
    warnings.push(
      `Ignoring ${name}="${raw}": expected "true", "false" or a comma-separated list of tool names with * wildcards ` +
        '(e.g. meeting_*,thread_read); no tool output is recorded.'
    );
    return { mode: 'none' };
  }
  return { mode: 'list', patterns };
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&');
}

export function toolOutputMatcher(capture: ToolOutputCapture): (toolName: string) => boolean {
  if (capture.mode === 'none') {
    return () => false;
  }
  if (capture.mode === 'all') {
    return () => true;
  }
  const regexes = capture.patterns.map(
    (pattern) => new RegExp(`^${pattern.split('*').map(escapeRegExp).join('.*')}$`, 'i')
  );
  return (toolName: string) => regexes.some((regex) => regex.test(toolName));
}

function resolveIntSetting(env: Env, name: string, fallback: number, warnings: string[], min = 1): number {
  const raw = (env[name] ?? '').trim();
  if (raw === '') {
    return fallback;
  }
  const value = parsePositiveInt(raw);
  if (value === null || value < min) {
    const expected = min > 1 ? `an integer of ${min.toString()} or more` : 'a positive integer';
    warnings.push(`Ignoring ${name}="${raw}": expected ${expected}; using ${fallback.toString()}.`);
    return fallback;
  }
  return value;
}

function firstPositiveInt(env: Env, names: readonly string[], fallback: number, warnings: string[]): number {
  for (const name of names) {
    const raw = (env[name] ?? '').trim();
    if (raw === '') {
      continue;
    }
    const value = parsePositiveInt(raw);
    if (value !== null) {
      return value;
    }
    warnings.push(`Ignoring ${name}="${raw}": expected a positive integer.`);
  }
  return fallback;
}

export function resolveTraceSettings(env: Env): TraceSettingsResolution {
  const warnings: string[] = [];
  const captureLlmMessages = resolveFlag(env, 'OTEL_CAPTURE_LLM_MESSAGES', warnings);
  let captureLlmToolSchemas = resolveFlag(env, 'OTEL_CAPTURE_LLM_TOOL_SCHEMAS', warnings);
  if (captureLlmToolSchemas && !captureLlmMessages) {
    warnings.push('OTEL_CAPTURE_LLM_TOOL_SCHEMAS=true has no effect without OTEL_CAPTURE_LLM_MESSAGES=true.');
    captureLlmToolSchemas = false;
  }
  const toolOutput = resolveToolOutput(env, warnings);
  const llmMessageMaxChars = resolveIntSetting(
    env,
    'OTEL_LLM_MESSAGE_MAX_CHARS',
    DEFAULT_LLM_MESSAGE_MAX_CHARS,
    warnings,
    MIN_LLM_MESSAGE_MAX_CHARS
  );
  const llmMessagesMax = resolveIntSetting(
    env,
    'OTEL_LLM_MESSAGES_MAX',
    DEFAULT_LLM_MESSAGES_MAX,
    warnings,
    MIN_LLM_MESSAGES_MAX
  );
  const llmMessagesMaxTotalChars = resolveIntSetting(
    env,
    'OTEL_LLM_MESSAGES_MAX_TOTAL_CHARS',
    DEFAULT_LLM_MESSAGES_MAX_TOTAL_CHARS,
    warnings
  );

  const settings: TraceSettings = {
    captureLlmMessages,
    captureLlmToolSchemas,
    toolOutput,
    llmMessageMaxChars,
    llmMessagesMax,
    llmMessagesMaxTotalChars,
    spanLimits: { attributeValueLengthLimit: LEGACY_ATTRIBUTE_VALUE_LENGTH_LIMIT },
    exporter: { timeoutMillis: LEGACY_EXPORT_TIMEOUT_MS },
    batch: {
      maxQueueSize: MAX_QUEUE_SIZE,
      maxExportBatchSize: LEGACY_MAX_EXPORT_BATCH_SIZE,
      scheduledDelayMillis: SCHEDULED_DELAY_MS,
      exportTimeoutMillis: LEGACY_EXPORT_TIMEOUT_MS
    }
  };

  if (!capturesAnything(settings)) {
    return { settings, warnings };
  }

  settings.spanLimits = {
    attributeCountLimit: firstPositiveInt(
      env,
      ['OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT', 'OTEL_ATTRIBUTE_COUNT_LIMIT'],
      CAPTURE_ATTRIBUTE_COUNT_LIMIT,
      warnings
    ),
    attributeValueLengthLimit: firstPositiveInt(
      env,
      ['OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT', 'OTEL_ATTRIBUTE_VALUE_LENGTH_LIMIT'],
      Math.max(LEGACY_ATTRIBUTE_VALUE_LENGTH_LIMIT, llmMessageMaxChars, TOOL_OUTPUT_MAX_RECORDED_CHARS),
      warnings
    )
  };
  const timeoutMillis = firstPositiveInt(
    env,
    ['OTEL_EXPORTER_OTLP_TRACES_TIMEOUT', 'OTEL_EXPORTER_OTLP_TIMEOUT'],
    CAPTURE_EXPORT_TIMEOUT_MS,
    warnings
  );
  settings.exporter = { timeoutMillis };
  settings.batch = {
    maxQueueSize: MAX_QUEUE_SIZE,
    maxExportBatchSize: CAPTURE_MAX_EXPORT_BATCH_SIZE,
    scheduledDelayMillis: SCHEDULED_DELAY_MS,
    exportTimeoutMillis: timeoutMillis
  };
  return { settings, warnings };
}

export function describeTraceSettings(settings: TraceSettings): string {
  const { toolOutput } = settings;
  const parts = [`llm_messages=${settings.captureLlmMessages ? 'on' : 'off'}`];
  if (settings.captureLlmMessages) {
    parts.push(`tool_schemas=${settings.captureLlmToolSchemas ? 'on' : 'off'}`);
  }
  parts.push(
    `tool_output=${toolOutput.mode === 'list' ? toolOutput.patterns.join(',') : toolOutput.mode === 'all' ? 'all' : 'off'}`
  );
  if (settings.captureLlmMessages) {
    parts.push(
      `message_max_chars=${settings.llmMessageMaxChars.toString()}`,
      `messages_max=${settings.llmMessagesMax.toString()}`,
      `messages_max_total_chars=${settings.llmMessagesMaxTotalChars.toString()}`
    );
  }
  if (capturesAnything(settings)) {
    parts.push(
      `attribute_count_limit=${String(settings.spanLimits.attributeCountLimit)}`,
      `attribute_value_length_limit=${settings.spanLimits.attributeValueLengthLimit.toString()}`,
      `export_timeout_ms=${settings.exporter.timeoutMillis.toString()}`,
      `export_batch=${settings.batch.maxExportBatchSize.toString()}`
    );
  }
  return parts.join(' ');
}
