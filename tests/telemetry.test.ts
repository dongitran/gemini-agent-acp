import { InMemorySpanExporter, SimpleSpanProcessor } from '@opentelemetry/sdk-trace-node';
import { afterEach, describe, expect, it } from 'vitest';
import { resolveTraceSettings } from '../src/trace-config.js';
import {
  _resetProcessSecretsCache,
  initTelemetry,
  redactSecrets,
  registerSecret,
  truncatePayload
} from '../src/telemetry.js';

const PROMPT_WITH_NOSTR = [
  '[Context]',
  'Scope: channel',
  'Channel: eval-canary (#9c226580-3ba8-49cf-b5fe-25e9efaf838e)',
  '[Buzz event: @mention]',
  'Thread root: 1111111111111111111111111111111111111111111111111111111111111111',
  'Event ID: 2222222222222222222222222222222222222222222222222222222222222222',
  'Channel: eval-canary (#9c226580-3ba8-49cf-b5fe-25e9efaf838e)',
  'Kind: 9',
  'parent=3333333333333333333333333333333333333333333333333333333333333333',
  'From: Elio (npub: npub1test, hex: 4444444444444444444444444444444444444444444444444444444444444444)',
  'Content: Check this release'
].join('\n');

afterEach(() => {
  _resetProcessSecretsCache();
});

describe('secret redaction & payload truncation', () => {
  it('redacts an AQ. key and an AIza key across the 32 KB cut [M6]', () => {
    const aq = `AQ.${'A'.repeat(50)}`;
    const aiza = `AIza${'B'.repeat(35)}`;
    const text = `${'x'.repeat(32_750)}${aq} ${aiza}`;
    const out = truncatePayload(redactSecrets(text), 32_768);
    expect(out).not.toMatch(/AQ\.A{8}|AIzaB{8}/);
  });

  it('redacts registered secrets (exact, base64, and partial cut prefixes) linearly', () => {
    const rawKey = 'my-ultra-secret-gemini-token-12345';
    registerSecret(rawKey);
    const b64 = Buffer.from(rawKey).toString('base64');

    expect(redactSecrets(`using ${rawKey} and ${b64}`)).toBe('using [REDACTED] and [REDACTED]');
    // Truncated trailing secret prefix >= 8 chars
    expect(redactSecrets(`leaked prefix ${rawKey.slice(0, 12)}`)).toBe('leaked prefix [REDACTED]');

    // Linear-time JWT run test (no catastrophic backtracking on 64KB of eyJ-)
    const t0 = Date.now();
    const evil = 'eyJ-'.repeat(16_000);
    const redactedEvil = redactSecrets(evil);
    expect(Date.now() - t0).toBeLessThan(300);
    expect(redactedEvil.length).toBeGreaterThan(0);
  });
});

describe('initTelemetry & OpenInference spans', () => {
  it('returns null when no OTEL traces endpoint is configured', () => {
    const savedTraces = process.env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT;
    const savedBase = process.env.OTEL_EXPORTER_OTLP_ENDPOINT;
    delete process.env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT;
    delete process.env.OTEL_EXPORTER_OTLP_ENDPOINT;
    try {
      expect(initTelemetry()).toBeNull();
    } finally {
      if (savedTraces !== undefined) {
        process.env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT = savedTraces;
      }
      if (savedBase !== undefined) {
        process.env.OTEL_EXPORTER_OTLP_ENDPOINT = savedBase;
      }
    }
  });

  it('names the model that answered [m4] and records Nostr, tokens, steers, dropped tools, and capture safely', async () => {
    const exporter = new InMemorySpanExporter();
    const { settings } = resolveTraceSettings({
      OTEL_CAPTURE_LLM_MESSAGES: 'true',
      OTEL_CAPTURE_LLM_TOOL_SCHEMAS: 'true',
      OTEL_CAPTURE_TOOL_OUTPUT: 'meeting_wait'
    });

    const telemetry = initTelemetry({
      spanProcessor: new SimpleSpanProcessor(exporter),
      trace: settings,
      secrets: ['SECRET_GEMINI_KEY_VALUE']
    });
    expect(telemetry).not.toBeNull();

    const turn = telemetry!.startTurnSpan('sess-1', PROMPT_WITH_NOSTR, 'gemini-3.5-flash');
    expect(turn).toBeDefined();

    const llm = turn!.startLlmSpan('gemini-3.5-flash', { retry: 1, fallback: 'stall' });
    llm.recordRequest({
      systemInstruction: { parts: [{ text: 'System persona SECRET_GEMINI_KEY_VALUE' }] },
      contents: [
        { role: 'user', parts: [{ text: 'First prompt' }] },
        {
          role: 'model',
          parts: [
            { thought: true, text: 'Secret thought' },
            { functionCall: { id: 'call_1', name: 'meeting_wait', args: { timeout: 5 } }, thoughtSignature: 'BLOB_SIG_SHOULD_NEVER_APPEAR' }
          ]
        },
        {
          role: 'user',
          parts: [
            { functionResponse: { id: 'call_1', name: 'meeting_wait', response: { event: 'addressed' } } }
          ]
        },
        { role: 'user', parts: [{ text: '[New message — arrived while you were working]\nHi' }] }
      ],
      tools: [
        {
          functionDeclarations: [
            {
              name: 'meeting_wait',
              description: 'Wait in meeting',
              parametersJsonSchema: { type: 'object', properties: {} }
            }
          ]
        }
      ],
      generationConfig: { temperature: 1.0, thinkingConfig: { thinkingLevel: 'LOW' } }
    });

    llm.recordAnswer({
      content: {
        role: 'model',
        parts: [
          { text: 'Answer done' },
          { functionCall: { id: 'call_2', name: 'reply', args: { text: 'ok' } }, thoughtSignature: 'BLOB_OUT_SIG' }
        ]
      },
      finishReason: 'STOP',
      usage: {
        promptTokenCount: 600,
        cachedContentTokenCount: 200,
        candidatesTokenCount: 40,
        thoughtsTokenCount: 60,
        totalTokenCount: 700
      },
      servedModel: 'gemini-3.6-flash'
    });
    turn!.recordUsage?.({
      promptTokenCount: 600,
      cachedContentTokenCount: 200,
      candidatesTokenCount: 40,
      thoughtsTokenCount: 60,
      totalTokenCount: 700
    });
    llm.end();

    // Second call adds to cumulative turn totals
    turn!.recordUsage?.({
      promptTokenCount: 100,
      cachedContentTokenCount: 50,
      candidatesTokenCount: 10,
      thoughtsTokenCount: 5,
      totalTokenCount: 115
    });

    turn!.startToolSpan('t1', 'meeting_wait', { token: 'SECRET_GEMINI_KEY_VALUE' });
    turn!.endToolSpan('t1', '{"event":"ok"}', false, 'meeting_wait');

    turn!.startToolSpan('t2', 'reply', { text: 'hi' });
    turn!.endToolSpan(
      't2',
      'posted (2 chars) · event_id 9999999999999999999999999999999999999999999999999999999999999999',
      false,
      'reply'
    );

    turn!.recordSteer({ eventId: '5555555555555555555555555555555555555555555555555555555555555555', text: 'Steer now', delivered: true });
    turn!.recordToolsDropped?.(2);
    turn!.recordWrapup(1);
    turn!.recordReplyNudges(1);
    turn!.end('OK', 'Final reply');

    await telemetry!.backgroundFlush();
    const spans = exporter.getFinishedSpans();

    const llmSpan = spans.find((s) => s.name === 'llm:gemini-3.5-flash')!;
    expect(llmSpan).toBeDefined();
    expect(llmSpan.attributes).toMatchObject({
      'llm.provider': 'gemini',
      'llm.model_name': 'gemini-3.6-flash',
      'gemini.requested_model': 'gemini-3.5-flash',
      'gemini.retry': 1,
      'gemini.fallback': true,
      'gemini.fallback_reason': 'stall',
      'llm.token_count.prompt': 600,
      'llm.token_count.prompt_details.cache_read': 200,
      'llm.token_count.completion': 100,
      'llm.token_count.completion_details.reasoning': 60
    });

    // Request capture check: system message first, single tool message for functionResponse with tool_call_id, no thoughtSignature!
    expect(llmSpan.attributes['llm.input_messages.0.message.role']).toBe('system');
    expect(llmSpan.attributes['llm.input_messages.0.message.content']).toBe('System persona [REDACTED]');
    expect(llmSpan.attributes['llm.input_messages.3.message.role']).toBe('tool');
    expect(llmSpan.attributes['llm.input_messages.3.message.tool_call_id']).toBe('call_1');
    expect(llmSpan.attributes['llm.input_messages.4.message.role']).toBe('user');
    expect(llmSpan.attributes['llm.tools.0.tool.name']).toBe('meeting_wait');
    expect(llmSpan.attributes['llm.tools.0.tool.json_schema']).toBeDefined();
    const spanDump = JSON.stringify(
      spans.map((s) => ({ name: s.name, attributes: s.attributes, events: s.events, status: s.status }))
    );
    expect(spanDump).not.toContain('BLOB_SIG_SHOULD_NEVER_APPEAR');
    expect(spanDump).not.toContain('BLOB_OUT_SIG');
    expect(spanDump).not.toContain('SECRET_GEMINI_KEY_VALUE');

    const root = spans.find((s) => s.name === 'agent_turn')!;
    expect(root.attributes).toMatchObject({
      'session.id': '1111111111111111111111111111111111111111111111111111111111111111',
      'nostr.thread_id': '1111111111111111111111111111111111111111111111111111111111111111',
      'nostr.thread_root_id': '1111111111111111111111111111111111111111111111111111111111111111',
      'nostr.posted_event_id': '9999999999999999999999999999999999999999999999999999999999999999',
      'gemini.tools_dropped': 2,
      'gemini.wrapup.iterations': 1,
      'gemini.reply_nudges': 1,
      'llm.token_count.prompt': 700,
      'llm.token_count.prompt_details.cache_read': 250,
      'llm.token_count.completion': 115,
      'llm.token_count.completion_details.reasoning': 65
    });

    const steerSpan = spans.find((s) => s.name === 'steer')!;
    expect(steerSpan.attributes['steer.delivered']).toBe(true);

    await telemetry!.shutdown();
  });

  it('keeps CANCELLED turns UNSET status and survives failing OTLP endpoints cleanly', async () => {
    const exporter = new InMemorySpanExporter();
    const telemetry = initTelemetry({ spanProcessor: new SimpleSpanProcessor(exporter) })!;
    const turn = telemetry.startTurnSpan('s2', 'hi', 'gemini-3.8-flash')!;
    turn.end('CANCELLED');
    await telemetry.backgroundFlush();
    const root = exporter.getFinishedSpans()[0]!;
    expect(root.status.code).toBe(0); // SpanStatusCode.UNSET
    expect(root.attributes['gemini.stop_reason']).toBe('cancelled');
    await telemetry.shutdown();

    const prevEndpoint = process.env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT;
    process.env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT = 'http://127.0.0.1:9/v1/traces';
    try {
      const deadTelemetry = initTelemetry();
      expect(deadTelemetry).not.toBeNull();
      const t = deadTelemetry!.startTurnSpan('s3', 'hi', 'gemini-3.8-flash');
      t?.end('OK', 'ok');
      await expect(deadTelemetry!.backgroundFlush(200)).resolves.toBeUndefined();
      await expect(deadTelemetry!.shutdown()).resolves.toBeUndefined();
    } finally {
      if (prevEndpoint === undefined) {
        delete process.env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT;
      } else {
        process.env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT = prevEndpoint;
      }
    }
  });

  it('trims trace endpoint env vars and falls back across blank overrides', async () => {
    const savedTraces = process.env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT;
    const savedOtlp = process.env.OTEL_EXPORTER_OTLP_ENDPOINT;
    try {
      process.env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT = '   ';
      process.env.OTEL_EXPORTER_OTLP_ENDPOINT = '';
      expect(initTelemetry()).toBeNull();

      process.env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT = '';
      process.env.OTEL_EXPORTER_OTLP_ENDPOINT = '  http://127.0.0.1:9/v1/traces  ';
      const active = initTelemetry();
      expect(active).not.toBeNull();
      await active?.shutdown();
    } finally {
      if (savedTraces === undefined) {
        delete process.env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT;
      } else {
        process.env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT = savedTraces;
      }
      if (savedOtlp === undefined) {
        delete process.env.OTEL_EXPORTER_OTLP_ENDPOINT;
      } else {
        process.env.OTEL_EXPORTER_OTLP_ENDPOINT = savedOtlp;
      }
    }
  });
});
