import { describe, expect, it } from 'vitest';
import {
  DEFAULT_LLM_MESSAGES_MAX,
  DEFAULT_LLM_MESSAGES_MAX_TOTAL_CHARS,
  DEFAULT_LLM_MESSAGE_MAX_CHARS,
  PAYLOAD_MAX_CHARS,
  TOOL_OUTPUT_MAX_RECORDED_CHARS,
  capturesAnything,
  describeTraceSettings,
  resolveTraceSettings,
  toolOutputMatcher
} from '../src/trace-config.js';

describe('resolveTraceSettings', () => {
  it('defaults all capture flags to off with legacy SDK limits', () => {
    const { settings, warnings } = resolveTraceSettings({});
    expect(warnings).toEqual([]);
    expect(capturesAnything(settings)).toBe(false);
    expect(settings.captureLlmMessages).toBe(false);
    expect(settings.captureLlmToolSchemas).toBe(false);
    expect(settings.toolOutput).toEqual({ mode: 'none' });
    expect(settings.llmMessageMaxChars).toBe(DEFAULT_LLM_MESSAGE_MAX_CHARS);
    expect(settings.llmMessagesMax).toBe(DEFAULT_LLM_MESSAGES_MAX);
    expect(settings.llmMessagesMaxTotalChars).toBe(DEFAULT_LLM_MESSAGES_MAX_TOTAL_CHARS);
    expect(settings.spanLimits.attributeValueLengthLimit).toBe(PAYLOAD_MAX_CHARS);
    expect(settings.exporter.timeoutMillis).toBe(1500);
    expect(describeTraceSettings(settings)).toBe('llm_messages=off tool_output=off');
  });

  it('raises span limits and exporter timeout when capture is enabled', () => {
    const { settings, warnings } = resolveTraceSettings({
      OTEL_CAPTURE_LLM_MESSAGES: 'true',
      OTEL_CAPTURE_LLM_TOOL_SCHEMAS: 'true',
      OTEL_CAPTURE_TOOL_OUTPUT: 'meeting_*,reply'
    });
    expect(warnings).toEqual([]);
    expect(capturesAnything(settings)).toBe(true);
    expect(settings.captureLlmMessages).toBe(true);
    expect(settings.captureLlmToolSchemas).toBe(true);
    expect(settings.toolOutput).toEqual({ mode: 'list', patterns: ['meeting_*', 'reply'] });
    expect(settings.spanLimits.attributeCountLimit).toBe(4096);
    expect(settings.spanLimits.attributeValueLengthLimit).toBeGreaterThanOrEqual(TOOL_OUTPUT_MAX_RECORDED_CHARS);
    expect(settings.exporter.timeoutMillis).toBe(10_000);
    expect(settings.batch.maxExportBatchSize).toBe(32);

    const matcher = toolOutputMatcher(settings.toolOutput);
    expect(matcher('meeting_wait')).toBe(true);
    expect(matcher('REPLY')).toBe(true);
    expect(matcher('thread_read')).toBe(false);
  });

  it('ignores tool schemas without message capture and rejects lookalike/invalid values with warnings', () => {
    const { settings, warnings } = resolveTraceSettings({
      OTEL_CAPTURE_LLM_MESSAGES: 'invalid',
      OTEL_CAPTURE_LLM_TOOL_SCHEMAS: 'true',
      OTEL_CAPTURE_TOOL_OUTPUT: 'yes',
      OTEL_LLM_MESSAGE_MAX_CHARS: '10',
      OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT: 'bad'
    });
    expect(settings.captureLlmMessages).toBe(false);
    expect(settings.captureLlmToolSchemas).toBe(false);
    expect(settings.toolOutput).toEqual({ mode: 'none' });
    expect(warnings.length).toBeGreaterThanOrEqual(3);

    const badPattern = resolveTraceSettings({ OTEL_CAPTURE_TOOL_OUTPUT: 'foo;rm -rf /' });
    expect(badPattern.settings.toolOutput).toEqual({ mode: 'none' });
    expect(badPattern.warnings).toHaveLength(1);
  });
});
