/**
 * telemetry.ts — OpenInference tracing for Gemini ACP turns with linear-time pre-cut secret redaction,
 * safe Gemini request/output message capture (stripping thoughtSignature blobs), and Nostr linking.
 */

import { context, SpanStatusCode, trace, type Attributes, type Span } from '@opentelemetry/api';
import { OTLPTraceExporter } from '@opentelemetry/exporter-trace-otlp-proto';
import { resourceFromAttributes } from '@opentelemetry/resources';
import { BatchSpanProcessor, NodeTracerProvider, type SpanProcessor } from '@opentelemetry/sdk-trace-node';
import { ATTR_SERVICE_NAME } from '@opentelemetry/semantic-conventions';
import {
  POSTED_OUTPUT_PATTERN,
  extractPostedEventId,
  parseNostrContext,
  type NostrMetadata
} from './nostr.js';
import { PACKAGE_VERSION } from './package-info.js';
import type { LlmSpanPort, TelemetryPort, TurnSpanPort } from './ports.js';
import {
  PAYLOAD_MAX_CHARS,
  PAYLOAD_TRUNCATION_MARKER,
  resolveTraceSettings,
  toolOutputMatcher,
  type TraceSettings
} from './trace-config.js';
import type { GeminiContent, GeminiFunctionDeclaration, GeminiGenerateRequest, GeminiUsageMetadata } from './types.js';

export { POSTED_OUTPUT_PATTERN, extractPostedEventId, parseNostrContext, type NostrMetadata };

// ============================================================================
// 1. LINEAR-TIME SECRET REDACTION & TRUNCATION
// ============================================================================

const PREFIXED_PATTERNS = [
  /AIza[0-9A-Za-z_-]{20,}/g,
  /AQ\.[A-Za-z0-9_-]{40,}/g,
  /nsec1[0-9a-z]{58}/gi,
  /sk-[a-zA-Z0-9_.-]{20,64}/g,
  /sk-ant-[a-zA-Z0-9_.-]+/g,
  /\bgl(?:pat|rt|dt|ptt|cbt|oas)-[0-9a-zA-Z_-]+/g,
  /\bgh[pousr]_[0-9a-zA-Z]{36}\b/g,
  /ya29\.[0-9a-zA-Z_-]+/g,
  /1\/\/[0-9a-zA-Z_-]+/g
];

const JWT_OR_RUN = /(\beyJ[a-zA-Z0-9_-]{10,}\.eyJ[a-zA-Z0-9_-]{10,}\.[a-zA-Z0-9_-]+)|\beyJ[a-zA-Z0-9_-]*/g;
const REDACT_PRE_SLICE = 32_768;
const MIN_SECRET_PREFIX = 8;

const explicitSecrets = new Set<string>();
let cachedProcessSecrets: string[] | null = null;

export function _resetProcessSecretsCache(): void {
  cachedProcessSecrets = null;
  explicitSecrets.clear();
}

/** Registers a secret (plus its base64 form) for exact and cut-prefix redaction across spans. */
export function registerSecret(secret: string | undefined | null): void {
  if (!secret || typeof secret !== 'string' || secret.length < MIN_SECRET_PREFIX) {
    return;
  }
  explicitSecrets.add(secret);
  try {
    const b64 = Buffer.from(secret).toString('base64');
    if (b64.length >= MIN_SECRET_PREFIX) {
      explicitSecrets.add(b64);
    }
  } catch {
    // Ignored
  }
  cachedProcessSecrets = null;
}

function getProcessSecrets(): string[] {
  if (cachedProcessSecrets !== null) {
    return cachedProcessSecrets;
  }
  const secrets = new Set<string>(explicitSecrets);
  const sensitiveKeys = [
    'GEMINI_API_KEY',
    'GOOGLE_API_KEY',
    'DEEPSEEK_API_KEY',
    'BUZZ_PRIVATE_KEY',
    'GITLAB_TOKEN',
    'PHOENIX_API_KEY',
    'AGY_OAUTH_TOKEN_B64',
    'CLAUDE_CODE_OAUTH_TOKEN',
    'ANTHROPIC_API_KEY',
    'MEETING_GATE_TOKEN',
    'MAIL_GATE_TOKEN'
  ];

  for (const key of sensitiveKeys) {
    const val = process.env[key];
    if (val && typeof val === 'string' && val.length >= MIN_SECRET_PREFIX) {
      secrets.add(val);
      try {
        const b64 = Buffer.from(val).toString('base64');
        if (b64.length >= MIN_SECRET_PREFIX) {
          secrets.add(b64);
        }
      } catch {
        // Ignored
      }
    }
  }

  cachedProcessSecrets = Array.from(secrets).sort((a, b) => b.length - a.length);
  return cachedProcessSecrets;
}

function redactText(input: string): string {
  let text = input;
  for (const secret of getProcessSecrets()) {
    if (text.includes(secret)) {
      text = text.split(secret).join('[REDACTED]');
    }
  }
  for (const pattern of PREFIXED_PATTERNS) {
    text = text.replace(pattern, '[REDACTED]');
  }
  return text.replace(JWT_OR_RUN, (match: string, jwt: string | undefined) => (jwt === undefined ? match : '[REDACTED]'));
}

function redactCutSecret(text: string): string {
  if (text.length < MIN_SECRET_PREFIX) {
    return text;
  }
  const last = text.charCodeAt(text.length - 1);
  for (const secret of getProcessSecrets()) {
    for (let k = Math.min(secret.length - 1, text.length); k >= MIN_SECRET_PREFIX; k -= 1) {
      if (secret.charCodeAt(k - 1) === last && text.endsWith(secret.slice(0, k))) {
        return `${text.slice(0, text.length - k)}[REDACTED]`;
      }
    }
  }
  return text;
}

/** Truncates text cleanly without splitting UTF-16 surrogate pairs. */
export function truncatePayload(text: string, maxLen = PAYLOAD_MAX_CHARS): string {
  if (!text) {
    return '';
  }
  if (text.length <= maxLen) {
    return text;
  }
  let keep = maxLen;
  const last = text.charCodeAt(keep - 1);
  if (keep > 0 && last >= 0xd800 && last <= 0xdbff) {
    keep -= 1;
  }
  return `${text.slice(0, keep)}${PAYLOAD_TRUNCATION_MARKER}`;
}

/**
 * Redacts the FULL serialized input first (linear-time patterns + exact + cut-prefix secrets) BEFORE
 * applying the 32 KB pre-cut so secrets straddling byte 32,768 never leak prefixes.
 */
export function redactSecrets(input: unknown): string {
  if (input === null || input === undefined) {
    return '';
  }
  const raw = typeof input === 'string' ? input : JSON.stringify(input);
  const redacted = redactCutSecret(redactText(raw));
  if (redacted.length <= REDACT_PRE_SLICE) {
    return redacted;
  }
  let keep = REDACT_PRE_SLICE;
  const last = redacted.charCodeAt(keep - 1);
  if (keep > 0 && last >= 0xd800 && last <= 0xdbff) {
    keep -= 1;
  }
  return `${redacted.slice(0, keep)}... [PRE_TRUNCATED]`;
}

function captureText(raw: string, maxChars: number): string {
  const redacted = redactCutSecret(redactText(raw));
  if (redacted.length <= maxChars) {
    return redacted;
  }
  const markerLen = `…[truncated ${redacted.length.toString()} chars]`.length;
  let keep = Math.max(0, maxChars - markerLen);
  const last = redacted.charCodeAt(keep - 1);
  if (keep > 0 && last >= 0xd800 && last <= 0xdbff) {
    keep -= 1;
  }
  return `${redacted.slice(0, keep)}…[truncated ${(redacted.length - keep).toString()} chars]`;
}

function isJsonText(text: string): boolean {
  const start = text.trimStart()[0];
  if (start !== '{' && start !== '[') {
    return false;
  }
  try {
    JSON.parse(text);
    return true;
  } catch {
    return false;
  }
}

export function computeOutputBytes(output: unknown): number {
  if (output === null || output === undefined) {
    return 0;
  }
  if (typeof output === 'string') {
    return Buffer.byteLength(output, 'utf8');
  }
  if (Buffer.isBuffer(output)) {
    return output.length;
  }
  try {
    return Buffer.byteLength(JSON.stringify(output), 'utf8');
  } catch {
    return 0;
  }
}

// ============================================================================
// 2. GEMINI MESSAGE CAPTURE (OTEL_CAPTURE_LLM_MESSAGES)
// ============================================================================

const OMITTED_FOR_SIZE = '…[omitted for size]';
const RESERVED_LLM_ATTRIBUTES = 64;
const REQUEST_SUMMARY_ATTRIBUTES = 4;

interface CapturedToolCall {
  id?: string;
  name?: string;
  args?: string;
}

interface CapturedMessage {
  role: string;
  content?: string;
  toolCallId?: string;
  toolCalls: CapturedToolCall[];
}

function convertContentToCapturedRaw(turn: GeminiContent): Array<{
  role: string;
  content?: string;
  toolCallId?: string;
  toolCalls: Array<{ id?: string; name?: string; args?: string }>;
}> {
  if (turn.role === 'user') {
    const out: Array<{
      role: string;
      content?: string;
      toolCallId?: string;
      toolCalls: Array<{ id?: string; name?: string; args?: string }>;
    }> = [];
    const textChunks: string[] = [];

    for (const part of turn.parts) {
      if (part.functionResponse !== undefined) {
        if (textChunks.length > 0) {
          out.push({ role: 'user', content: textChunks.join('\n'), toolCalls: [] });
          textChunks.length = 0;
        }
        const fr = part.functionResponse;
        out.push({
          role: 'tool',
          content: JSON.stringify(fr.response),
          toolCallId: fr.id ?? fr.name,
          toolCalls: []
        });
      } else if (typeof part.text === 'string' && part.thought !== true) {
        textChunks.push(part.text);
      }
    }

    if (textChunks.length > 0 || out.length === 0) {
      out.push({ role: 'user', content: textChunks.join('\n'), toolCalls: [] });
    }
    return out;
  }

  // model turn -> assistant message, omitting thoughtSignature blobs completely
  const visibleTexts: string[] = [];
  const toolCalls: Array<{ id?: string; name?: string; args?: string }> = [];
  for (const part of turn.parts) {
    if (part.functionCall !== undefined) {
      const fc = part.functionCall;
      toolCalls.push({
        ...(fc.id !== undefined ? { id: fc.id } : {}),
        name: fc.name,
        args: JSON.stringify(fc.args ?? {})
      });
    } else if (typeof part.text === 'string' && part.thought !== true) {
      visibleTexts.push(part.text);
    }
  }
  const joined = visibleTexts.join('');
  return [
    {
      role: 'assistant',
      ...(joined !== '' || toolCalls.length === 0 ? { content: joined } : {}),
      toolCalls
    }
  ];
}

function attributeCountOf(msg: {
  role: string;
  content?: string;
  toolCallId?: string;
  toolCalls: Array<{ id?: string; name?: string; args?: string }>;
}): number {
  let count = 1 + (msg.content !== undefined ? 1 : 0) + (msg.toolCallId !== undefined ? 1 : 0);
  for (const tc of msg.toolCalls) {
    count += (tc.id !== undefined ? 1 : 0) + (tc.name !== undefined ? 1 : 0) + (tc.args !== undefined ? 1 : 0);
  }
  return count;
}

function redactCapturedMessage(
  rawMsg: {
    role: string;
    content?: string;
    toolCallId?: string;
    toolCalls: Array<{ id?: string; name?: string; args?: string }>;
  },
  record: (raw: string) => string
): CapturedMessage {
  return {
    role: rawMsg.role,
    ...(rawMsg.content !== undefined ? { content: record(rawMsg.content) } : {}),
    ...(rawMsg.toolCallId !== undefined ? { toolCallId: record(rawMsg.toolCallId) } : {}),
    toolCalls: rawMsg.toolCalls.map((tc) => ({
      ...(tc.id !== undefined ? { id: record(tc.id) } : {}),
      ...(tc.name !== undefined ? { name: record(tc.name) } : {}),
      ...(tc.args !== undefined ? { args: record(tc.args) } : {})
    }))
  };
}

function capturedSize(m: CapturedMessage): number {
  return m.toolCalls.reduce((sum, tc) => sum + (tc.args?.length ?? 0), m.content?.length ?? 0);
}

function omitForSize(m: CapturedMessage): boolean {
  let cut = false;
  if (m.content !== undefined && m.content.length > OMITTED_FOR_SIZE.length) {
    m.content = OMITTED_FOR_SIZE;
    cut = true;
  }
  for (const tc of m.toolCalls) {
    if (tc.args !== undefined && tc.args.length > OMITTED_FOR_SIZE.length) {
      tc.args = OMITTED_FOR_SIZE;
      cut = true;
    }
  }
  return cut;
}

function setMessageAttributes(attributes: Attributes, prefix: string, msg: CapturedMessage): void {
  attributes[`${prefix}.message.role`] = msg.role;
  if (msg.content !== undefined) {
    attributes[`${prefix}.message.content`] = msg.content;
  }
  if (msg.toolCallId !== undefined) {
    attributes[`${prefix}.message.tool_call_id`] = msg.toolCallId;
  }
  msg.toolCalls.forEach((tc, j) => {
    const at = `${prefix}.message.tool_calls.${j.toString()}.tool_call`;
    if (tc.id !== undefined) {
      attributes[`${at}.id`] = tc.id;
    }
    if (tc.name !== undefined) {
      attributes[`${at}.function.name`] = tc.name;
    }
    if (tc.args !== undefined) {
      attributes[`${at}.function.arguments`] = tc.args;
    }
  });
}

function llmRequestAttributes(
  req: GeminiGenerateRequest,
  settings: TraceSettings,
  record: (raw: string) => string
): Attributes {
  const parameters = {
    generationConfig: req.generationConfig,
    ...(req.safetySettings !== undefined ? { safetySettings: req.safetySettings } : {}),
    ...(req.store !== undefined ? { store: req.store } : {})
  };
  const attributes: Attributes = {
    'llm.invocation_parameters': record(JSON.stringify(parameters))
  };

  const rawMessages: Array<{
    role: string;
    content?: string;
    toolCallId?: string;
    toolCalls: Array<{ id?: string; name?: string; args?: string }>;
  }> = [];

  if (req.systemInstruction?.parts) {
    const sysText = req.systemInstruction.parts.map((p) => p.text).join('\n');
    if (sysText !== '') {
      rawMessages.push({ role: 'system', content: sysText, toolCalls: [] });
    }
  }
  for (const turn of req.contents) {
    rawMessages.push(...convertContentToCapturedRaw(turn));
  }

  attributes['llm.input_messages_total'] = rawMessages.length;

  const toolDecls: readonly GeminiFunctionDeclaration[] = req.tools?.[0]?.functionDeclarations ?? [];
  let free = Math.max(
    0,
    (settings.spanLimits.attributeCountLimit ?? 128) - RESERVED_LLM_ATTRIBUTES - REQUEST_SUMMARY_ATTRIBUTES
  );
  const perTool = settings.captureLlmToolSchemas ? 3 : 1;
  const toolCount = Math.min(toolDecls.length, Math.floor(free / perTool));
  free -= toolCount * perTool;

  const max = settings.llmMessagesMax;
  let kept = rawMessages.map((_, i) => i);
  if (rawMessages.length > max) {
    kept = [0, 1, ...kept.slice(rawMessages.length - (max - 2))];
  }
  let attrCount = kept.reduce((n, i) => n + attributeCountOf(rawMessages[i]!), 0);
  while (attrCount > free && kept.length > 0) {
    const at = kept.length > 3 ? 2 : kept.length === 3 ? 1 : 0;
    const removedIdx = kept[at];
    if (removedIdx !== undefined) {
      attrCount -= attributeCountOf(rawMessages[removedIdx]!);
    }
    kept.splice(at, 1);
  }

  const captured = kept.map((i) => redactCapturedMessage(rawMessages[i]!, record));
  let size = captured.reduce((n, m) => n + capturedSize(m), 0);
  let trimmed = 0;
  for (let i = 2; i < captured.length - 4 && size > settings.llmMessagesMaxTotalChars; i += 1) {
    const msg = captured[i]!;
    const before = capturedSize(msg);
    if (omitForSize(msg)) {
      size -= before - capturedSize(msg);
      trimmed += 1;
    }
  }

  if (rawMessages.length > kept.length) {
    attributes['llm.input_messages_omitted'] = rawMessages.length - kept.length;
  }
  if (trimmed > 0) {
    attributes['llm.input_messages_trimmed'] = trimmed;
  }
  captured.forEach((msg, i) => {
    setMessageAttributes(attributes, `llm.input_messages.${i.toString()}`, msg);
  });

  toolDecls.slice(0, toolCount).forEach((decl, k) => {
    const at = `llm.tools.${k.toString()}.tool`;
    attributes[`${at}.name`] = record(decl.name);
    if (settings.captureLlmToolSchemas) {
      attributes[`${at}.description`] = record(decl.description);
      attributes[`${at}.json_schema`] = record(JSON.stringify(decl));
    }
  });

  return attributes;
}

// ============================================================================
// 3. TELEMETRY SERVICE INITIALIZATION
// ============================================================================

let captureErrorCount = 0;
let exportErrorCount = 0;

function logCaptureError(err: unknown): void {
  captureErrorCount += 1;
  if (captureErrorCount === 1 || captureErrorCount % 100 === 0) {
    const msg = err instanceof Error ? err.message : String(err);
    process.stderr.write(`[gemini-acp:TELEMETRY] Message capture failed (#${captureErrorCount.toString()}): ${msg}\n`);
  }
}

function logExportError(err: unknown): void {
  exportErrorCount += 1;
  if (exportErrorCount === 1 || exportErrorCount % 100 === 0) {
    const msg = err instanceof Error ? err.message : String(err);
    process.stderr.write(`[gemini-acp:TELEMETRY] Trace export failed (#${exportErrorCount.toString()}): ${msg}\n`);
  }
}

export interface TelemetryOptions {
  secrets?: string[];
  trace?: TraceSettings;
  spanProcessor?: SpanProcessor;
}

/** Initializes fail-open OpenInference OTLP tracing; returns `null` when no OTLP endpoint or test processor is set. */
export function initTelemetry(options?: TelemetryOptions): TelemetryPort | null {
  if (options?.secrets) {
    for (const s of options.secrets) {
      registerSecret(s);
    }
  }

  const tracesEndpoint =
    (process.env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT ?? '').trim() ||
    (process.env.OTEL_EXPORTER_OTLP_ENDPOINT ?? '').trim();
  const injectedProcessor = options?.spanProcessor;
  if (!tracesEndpoint && !injectedProcessor) {
    return null;
  }

  try {
    const settings = options?.trace ?? resolveTraceSettings(process.env).settings;
    const serviceName = process.env.OTEL_SERVICE_NAME ?? 'gemini-agent';
    const projectName = process.env.PHOENIX_PROJECT_NAME ?? 'default';
    const apiKey = process.env.PHOENIX_API_KEY;

    const headers: Record<string, string> = {
      'x-project-name': projectName
    };
    if (apiKey) {
      headers.Authorization = `Bearer ${apiKey}`;
    }

    const spanProcessor =
      injectedProcessor ??
      new BatchSpanProcessor(
        new OTLPTraceExporter({
          url: tracesEndpoint,
          headers,
          timeoutMillis: settings.exporter.timeoutMillis
        }),
        { ...settings.batch }
      );

    const resource = resourceFromAttributes({
      [ATTR_SERVICE_NAME]: serviceName,
      'openinference.project.name': projectName
    });

    const provider = new NodeTracerProvider({
      resource,
      spanProcessors: [spanProcessor],
      spanLimits: { ...settings.spanLimits }
    });

    if (!injectedProcessor) {
      provider.register();
    }

    const tracer = provider.getTracer('gemini-agent-acp', PACKAGE_VERSION);
    const capturesToolOutput = toolOutputMatcher(settings.toolOutput);
    let inFlightFlush: Promise<void> | null = null;

    return {
      startTurnSpan(sessionId: string, promptText: string, model: string): TurnSpanPort {
        const nostrMeta = parseNostrContext(promptText);
        let promptForSpan = promptText;
        if (promptText.includes('\n') && promptText.includes('Event ID:')) {
          const eventBlock = promptText.split(/\n{2,}/).find((b) => b.includes('Event ID:'));
          if (eventBlock) {
            promptForSpan = eventBlock;
          }
        }
        const sanitizedPrompt = truncatePayload(redactSecrets(promptForSpan), 8192);
        const resolvedSessionId = nostrMeta.threadRootId ?? sessionId;

        const rootSpan = tracer.startSpan('agent_turn', {
          attributes: {
            'openinference.span.kind': 'AGENT',
            'session.id': resolvedSessionId,
            'user.id': nostrMeta.senderPubkey ?? 'anonymous',
            'agent.name': serviceName,
            'input.value': sanitizedPrompt,
            'input.mime_type': 'text/plain',
            ...(nostrMeta.threadRootId
              ? {
                  'nostr.thread_id': nostrMeta.threadRootId,
                  'nostr.thread_root_id': nostrMeta.threadRootId
                }
              : {}),
            ...(nostrMeta.eventId ? { 'nostr.event_id': nostrMeta.eventId } : {}),
            ...(nostrMeta.channelId ? { 'nostr.channel_id': nostrMeta.channelId } : {}),
            ...(nostrMeta.channelName ? { 'nostr.channel_name': nostrMeta.channelName } : {}),
            ...(nostrMeta.replyToId
              ? { 'nostr.reply_to_id': nostrMeta.replyToId, 'nostr.reply_to': nostrMeta.replyToId }
              : {}),
            ...(nostrMeta.senderName ? { 'nostr.sender_name': nostrMeta.senderName } : {}),
            ...(nostrMeta.senderPubkey ? { 'nostr.sender_pubkey': nostrMeta.senderPubkey } : {}),
            ...(process.env.AGENT_ID ? { 'agent.id': process.env.AGENT_ID } : {}),
            ...(process.env.AGENT_COMMUNITY ? { 'agent.community': process.env.AGENT_COMMUNITY } : {})
          }
        });

        const rootContext = trace.setSpan(context.active(), rootSpan);
        const activeToolSpans = new Map<string, { span: Span; toolName: string }>();
        const activeLlmSpans = new Set<Span>();
        let hasEnded = false;

        let totalPrompt = 0;
        let totalCacheRead = 0;
        let totalCompletion = 0;
        let totalReasoning = 0;
        let capturedStrings = new Map<string, string>();

        return {
          startLlmSpan(llmModel: string, attempt: { retry: number; fallback: string | null }): LlmSpanPort {
            const requested = llmModel || model;
            const llmSpan = tracer.startSpan(
              `llm:${requested}`,
              {
                attributes: {
                  'openinference.span.kind': 'LLM',
                  'session.id': resolvedSessionId,
                  'llm.provider': 'gemini',
                  'llm.model_name': requested,
                  'gemini.requested_model': requested,
                  'input.value': sanitizedPrompt,
                  'input.mime_type': 'text/plain',
                  ...(attempt.retry > 0 ? { 'gemini.retry': attempt.retry } : {}),
                  ...(attempt.fallback
                    ? { 'gemini.fallback': true, 'gemini.fallback_reason': attempt.fallback }
                    : {})
                }
              },
              rootContext
            );

            activeLlmSpans.add(llmSpan);
            let requestRecorded = false;
            let answerRecorded = false;

            return {
              recordRequest(req: GeminiGenerateRequest): void {
                if (!settings.captureLlmMessages || requestRecorded || !llmSpan.isRecording()) {
                  return;
                }
                requestRecorded = true;
                try {
                  const previous = capturedStrings;
                  const current = new Map<string, string>();
                  const record = (raw: string): string => {
                    let val = current.get(raw) ?? previous.get(raw);
                    if (val === undefined) {
                      val = captureText(raw, settings.llmMessageMaxChars);
                    }
                    current.set(raw, val);
                    return val;
                  };
                  llmSpan.setAttributes(llmRequestAttributes(req, settings, record));
                  capturedStrings = current;
                } catch (err: unknown) {
                  logCaptureError(err);
                }
              },

              recordAnswer(a: {
                content: GeminiContent | null;
                finishReason: string | null;
                usage?: GeminiUsageMetadata;
                servedModel?: string;
              }): void {
                if (!llmSpan.isRecording()) {
                  return;
                }
                if (a.servedModel) {
                  llmSpan.setAttribute('llm.model_name', a.servedModel);
                }
                if (a.finishReason) {
                  llmSpan.setAttribute('gemini.finish_reason', a.finishReason);
                }
                if (a.usage) {
                  const prompt = a.usage.promptTokenCount ?? 0;
                  const cached = a.usage.cachedContentTokenCount ?? 0;
                  const candidates = a.usage.candidatesTokenCount ?? 0;
                  const thoughts = a.usage.thoughtsTokenCount ?? 0;
                  const completion = candidates + thoughts;
                  llmSpan.setAttributes({
                    'llm.token_count.prompt': prompt,
                    'llm.token_count.completion': completion,
                    'llm.token_count.total': a.usage.totalTokenCount ?? prompt + completion,
                    ...(cached > 0 ? { 'llm.token_count.prompt_details.cache_read': cached } : {}),
                    ...(thoughts > 0 ? { 'llm.token_count.completion_details.reasoning': thoughts } : {})
                  });
                }
                if (settings.captureLlmMessages && a.content && !answerRecorded) {
                  answerRecorded = true;
                  try {
                    const converted = convertContentToCapturedRaw(a.content)[0];
                    if (converted) {
                      const captured = redactCapturedMessage(converted, (raw) =>
                        captureText(raw, settings.llmMessageMaxChars)
                      );
                      const attrs: Attributes = {};
                      setMessageAttributes(attrs, 'llm.output_messages.0', captured);
                      if (captured.content !== undefined && captured.content !== '') {
                        attrs['output.value'] = truncatePayload(redactSecrets(captured.content), 8192);
                        attrs['output.mime_type'] = 'text/plain';
                      }
                      llmSpan.setAttributes(attrs);
                    }
                  } catch (err: unknown) {
                    logCaptureError(err);
                  }
                }
              },

              setAttributes(attrs: Record<string, string | number | boolean>): void {
                if (!llmSpan.isRecording()) {
                  return;
                }
                const sanitized: Attributes = {};
                for (const [k, v] of Object.entries(attrs)) {
                  sanitized[k] = typeof v === 'string' ? redactSecrets(v) : v;
                }
                llmSpan.setAttributes(sanitized);
              },

              end(error?: string): void {
                activeLlmSpans.delete(llmSpan);
                if (error) {
                  const safeErr = truncatePayload(redactSecrets(error), 1024);
                  llmSpan.setStatus({ code: SpanStatusCode.ERROR, message: safeErr });
                  llmSpan.setAttribute('error.message', safeErr);
                } else {
                  llmSpan.setStatus({ code: SpanStatusCode.OK });
                }
                llmSpan.end();
              }
            };
          },

          startToolSpan(id: string, name: string, args: Record<string, unknown>): void {
            if (activeToolSpans.has(id)) {
              return;
            }
            const sanitizedParams = truncatePayload(redactSecrets(args), 8192);
            const toolSpan = tracer.startSpan(
              `tool:${name}`,
              {
                attributes: {
                  'openinference.span.kind': 'TOOL',
                  'session.id': resolvedSessionId,
                  'tool.name': name,
                  'tool.call_id': id,
                  'tool.parameters': sanitizedParams,
                  'input.value': sanitizedParams,
                  'input.mime_type': 'application/json'
                }
              },
              rootContext
            );
            activeToolSpans.set(id, { span: toolSpan, toolName: name });
          },

          endToolSpan(id: string, output: string, isError: boolean, name: string): void {
            const entry = activeToolSpans.get(id);
            if (!entry) {
              if (name) {
                rootSpan.addEvent('unmapped_tool_result', { 'tool.call_id': id, 'tool.name': name });
              }
              return;
            }
            const { span: toolSpan } = entry;
            toolSpan.setAttribute('tool.output_bytes', computeOutputBytes(output));

            let hasPostedId = false;
            if (!isError) {
              const postedId = extractPostedEventId(output);
              if (postedId) {
                hasPostedId = true;
                toolSpan.setAttribute('nostr.posted_event_id', postedId);
                rootSpan.setAttribute('nostr.posted_event_id', postedId);
                const sanitizedOut = truncatePayload(redactSecrets(output), 8192);
                toolSpan.setAttribute('output.value', sanitizedOut);
                toolSpan.setAttribute('tool.output', sanitizedOut);
                toolSpan.setAttribute('output.mime_type', 'text/plain');
              }
            }

            if (capturesToolOutput(entry.toolName) && !hasPostedId) {
              const sanitizedOut = truncatePayload(redactSecrets(output), 8192);
              toolSpan.setAttribute('output.value', sanitizedOut);
              toolSpan.setAttribute('output.mime_type', isJsonText(sanitizedOut) ? 'application/json' : 'text/plain');
            }

            toolSpan.setAttribute('tool.is_error', isError);
            if (isError) {
              toolSpan.setStatus({ code: SpanStatusCode.ERROR, message: 'tool_execution_failed' });
            } else {
              toolSpan.setStatus({ code: SpanStatusCode.OK });
            }
            toolSpan.end();
            activeToolSpans.delete(id);
          },

          recordSteer(s: { eventId?: string; text: string; delivered: boolean }): void {
            const sanitizedText = truncatePayload(redactSecrets(s.text), 8192);
            const steerSpan = tracer.startSpan(
              'steer',
              {
                attributes: {
                  'openinference.span.kind': 'CHAIN',
                  'session.id': resolvedSessionId,
                  ...(s.eventId ? { 'nostr.event_id': s.eventId.toLowerCase() } : {}),
                  'input.value': sanitizedText,
                  'input.mime_type': 'text/plain',
                  'steer.priority': 'now',
                  'steer.delivered': s.delivered,
                  'steer.end_reason': s.delivered ? 'echo' : 'rollback'
                }
              },
              rootContext
            );
            steerSpan.setStatus({ code: SpanStatusCode.OK });
            steerSpan.end();

            rootSpan.addEvent('steer', {
              ...(s.eventId ? { 'nostr.event_id': s.eventId.toLowerCase() } : {}),
              'input.value': sanitizedText,
              'steer.priority': 'now',
              'steer.delivered': s.delivered
            });
          },

          recordWrapup(n: number): void {
            rootSpan.setAttribute('gemini.wrapup.iterations', n);
          },

          recordReplyNudges(n: number): void {
            rootSpan.setAttribute('gemini.reply_nudges', n);
          },

          recordUsage(u: GeminiUsageMetadata): void {
            const prompt = u.promptTokenCount ?? 0;
            const cached = u.cachedContentTokenCount ?? 0;
            const candidates = u.candidatesTokenCount ?? 0;
            const thoughts = u.thoughtsTokenCount ?? 0;

            totalPrompt += prompt;
            totalCacheRead += cached;
            totalCompletion += candidates + thoughts;
            totalReasoning += thoughts;

            rootSpan.setAttributes({
              'llm.token_count.prompt': totalPrompt,
              'llm.token_count.completion': totalCompletion,
              'llm.token_count.total': totalPrompt + totalCompletion,
              ...(totalCacheRead > 0 ? { 'llm.token_count.prompt_details.cache_read': totalCacheRead } : {}),
              ...(totalReasoning > 0 ? { 'llm.token_count.completion_details.reasoning': totalReasoning } : {})
            });
          },

          recordToolsDropped(count: number): void {
            rootSpan.setAttribute('gemini.tools_dropped', count);
          },

          end(status: 'OK' | 'ERROR' | 'CANCELLED', output?: string, reason?: string, detail?: string): void {
            if (hasEnded) {
              return;
            }
            hasEnded = true;

            for (const { span: orphanTool } of activeToolSpans.values()) {
              orphanTool.setStatus({ code: SpanStatusCode.ERROR, message: 'orphaned_at_turn_end' });
              orphanTool.setAttribute('error.message', 'orphaned_at_turn_end');
              orphanTool.setAttribute('tool.is_error', true);
              orphanTool.end();
            }
            activeToolSpans.clear();

            for (const orphanLlm of activeLlmSpans) {
              orphanLlm.setStatus({ code: SpanStatusCode.ERROR, message: 'orphaned_at_turn_end' });
              orphanLlm.end();
            }
            activeLlmSpans.clear();

            if (status === 'OK' && output) {
              const sanitizedOut = truncatePayload(redactSecrets(output), 8192);
              rootSpan.setAttribute('output.value', sanitizedOut);
              rootSpan.setAttribute('output.mime_type', 'text/plain');
            }

            if (status === 'CANCELLED') {
              rootSpan.setAttribute('gemini.stop_reason', 'cancelled');
            } else if (status === 'ERROR') {
              const safeErr = truncatePayload(redactSecrets(detail ?? reason ?? output ?? 'turn_failed'), 1024);
              rootSpan.setStatus({ code: SpanStatusCode.ERROR, message: safeErr });
              if (reason) {
                rootSpan.setAttribute('error.kind', reason);
              }
              rootSpan.setAttribute('error.message', safeErr);
            } else {
              rootSpan.setStatus({ code: SpanStatusCode.OK });
            }

            rootSpan.end();
          }
        };
      },

      backgroundFlush(timeoutMs = 1500): Promise<void> {
        if (inFlightFlush) {
          return inFlightFlush;
        }
        let timer: NodeJS.Timeout | undefined;
        const timeoutPromise = new Promise<void>((resolve) => {
          timer = setTimeout(resolve, timeoutMs);
          timer.unref();
        });
        inFlightFlush = Promise.race([
          provider.forceFlush().catch((err: unknown) => logExportError(err)),
          timeoutPromise
        ]).finally(() => {
          if (timer) {
            clearTimeout(timer);
          }
          inFlightFlush = null;
        });
        return inFlightFlush;
      },

      async shutdown(): Promise<void> {
        try {
          await Promise.race([
            provider.shutdown(),
            new Promise<void>((resolve) => {
              const t = setTimeout(resolve, 1500);
              t.unref();
            })
          ]);
        } catch (err: unknown) {
          logExportError(err);
        }
      }
    };
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    process.stderr.write(`[gemini-acp:TELEMETRY] Failed to initialize OpenTelemetry SDK (fail-open): ${msg}\n`);
    return null;
  }
}
