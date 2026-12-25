#!/usr/bin/env node
/**
 * index.ts — CLI entrypoint for gemini-agent-acp.
 * Boot order:
 *   1. --version / -v early exit (zero I/O beyond package.json)
 *   2. Stdio hygiene (redirect console.* to stderr so stdout is pure NDJSON)
 *   3. resolveApiKey + registerSecret + purgeGeminiSecrets
 *   4. Resolve config & emit single non-secret [config] line
 *   5. Initialize telemetry, metrics, the shared McpClient (with batched countTokens check), AcpRouter
 *   6. Process stdin NDJSON; wait for running prompts on EOF; bounded cancel+exit on SIGTERM/SIGINT
 */

import { existsSync, readFileSync } from 'node:fs';
import readline from 'node:readline';
import { setTimeout as sleep } from 'node:timers/promises';
import { format } from 'node:util';
import { AcpRouter } from './acp/router.js';
import {
  isWellFormedApiKey,
  purgeGeminiSecrets,
  resolveApiKey,
  resolveApiVersion,
  resolveAvailableModels,
  resolveBaseUrl,
  resolveFallbackModel,
  resolveFirstEventTimeoutMs,
  resolveIterationLimit,
  resolveLookupTools,
  resolveMaxHistoryTurns,
  resolveMaxRetries,
  resolveMcpServerConfig,
  resolveModel,
  resolveReplyNudges,
  resolveRequestTimeoutMs,
  resolveSafetySettings,
  resolveStore,
  resolveTemperature,
  resolveThinking,
  resolveToolTimeoutMs,
  resolveWrapupIterations
} from './config.js';
import { countTokens } from './gemini/client.js';
import { MalformedApiKeyError } from './gemini/errors.js';
import { ModelRouterRegistry, ThinkingMemory } from './gemini/route.js';
import { McpClient, type McpClientOptions } from './mcp-client.js';
import { initMetrics } from './metrics.js';
import { PACKAGE_VERSION } from './package-info.js';
import { openSessionMcp } from './session-mcp.js';
import { initTelemetry, redactSecrets, registerSecret } from './telemetry.js';
import { describeTraceSettings, resolveTraceSettings } from './trace-config.js';
import { runTurn } from './turn/loop.js';
import type { LoopConfig, TurnDeps } from './turn/model-call.js';

// 1. Handle --version / -v before reading secrets, telemetry, or MCP.
if (process.argv.includes('--version') || process.argv.includes('-v')) {
  process.stdout.write(`${PACKAGE_VERSION}\n`);
  process.exit(0);
}

// 2. Stdio hygiene: reserve stdout strictly for ACP JSON-RPC NDJSON frames.
const originalStdoutWrite = process.stdout.write.bind(process.stdout);
const originalStderrWrite = process.stderr.write.bind(process.stderr);

// eslint-disable-next-line no-console
console.log = (...args: unknown[]) => {
  originalStderrWrite(`[gemini-acp:INFO] ${format(...args)}\n`);
};
// eslint-disable-next-line no-console
console.info = console.log;
console.warn = (...args: unknown[]) => {
  originalStderrWrite(`[gemini-acp:WARN] ${format(...args)}\n`);
};
console.error = (...args: unknown[]) => {
  originalStderrWrite(`[gemini-acp:ERROR] ${format(...args)}\n`);
};

// 3. Load and register secrets before purging env or initializing exporters/subprocesses.
const {
  key: geminiApiKey,
  secrets: registeredSecrets,
  warnings: keyFileReadWarnings
} = resolveApiKey(process.env);
for (const secret of registeredSecrets) {
  registerSecret(secret);
}
purgeGeminiSecrets(process.env);

// 4. Resolve documented settings (preserved across purge).
const baseUrlRes = resolveBaseUrl(process.env);
const apiVersionRes = resolveApiVersion(process.env);
const modelRes = resolveModel(process.env);
const fallbackRes = resolveFallbackModel(process.env, modelRes.model);
const availableModels = resolveAvailableModels(process.env, modelRes.model, fallbackRes.model);
const temperatureRes = resolveTemperature(process.env);
const thinkingRes = resolveThinking(process.env);
const safetyRes = resolveSafetySettings(process.env);
const storeRes = resolveStore(process.env);
const iterRes = resolveIterationLimit(process.env, modelRes.model);
const reqTimeoutRes = resolveRequestTimeoutMs(process.env);
const firstEventRes = resolveFirstEventTimeoutMs(process.env);
const toolTimeoutRes = resolveToolTimeoutMs(process.env);
const maxRetriesRes = resolveMaxRetries(process.env);
const wrapupRes = resolveWrapupIterations(process.env);
const nudgesRes = resolveReplyNudges(process.env);
const historyRes = resolveMaxHistoryTurns(process.env);
const mcpConfigRes = resolveMcpServerConfig(process.env);
const lookupTools = resolveLookupTools(process.env);
const traceRes = resolveTraceSettings(process.env);

for (const warning of [
  ...keyFileReadWarnings,
  ...baseUrlRes.warnings,
  ...apiVersionRes.warnings,
  ...modelRes.warnings,
  ...fallbackRes.warnings,
  ...temperatureRes.warnings,
  ...thinkingRes.warnings,
  ...safetyRes.warnings,
  ...storeRes.warnings,
  ...iterRes.warnings,
  ...reqTimeoutRes.warnings,
  ...firstEventRes.warnings,
  ...toolTimeoutRes.warnings,
  ...maxRetriesRes.warnings,
  ...wrapupRes.warnings,
  ...nudgesRes.warnings,
  ...historyRes.warnings,
  ...mcpConfigRes.warnings
]) {
  console.warn(redactSecrets(warning));
}

if (!geminiApiKey) {
  console.warn('GEMINI_API_KEY is not set. Model calls will refuse until GEMINI_API_KEY or GOOGLE_API_KEY is provided.');
} else if (!isWellFormedApiKey(geminiApiKey)) {
  console.warn(new MalformedApiKeyError().message);
}
if (baseUrlRes.baseUrl === null) {
  console.error(`${redactSecrets(baseUrlRes.error)} Model calls will refuse until GEMINI_BASE_URL is valid.`);
}

// 5. Initialize observability, MCP client, and ACP router.
const telemetry = initTelemetry({
  secrets: registeredSecrets,
  trace: traceRes.settings
});
const metrics = initMetrics(process.env);

const primaryThinkingLabel = thinkingRes.primary?.thinkingLevel ?? 'default';
const fallbackThinkingLabel = thinkingRes.fallback?.thinkingLevel ?? 'default';
console.info(
  redactSecrets(
    `[config] version=${PACKAGE_VERSION} model=${modelRes.model} fallback_model=${fallbackRes.model ?? 'none'} ` +
      `thinking=${primaryThinkingLabel} fallback_thinking=${fallbackThinkingLabel} ` +
      `include_thoughts=${String(thinkingRes.includeThoughts)} max_iterations=${iterRes.limit.toString()} ` +
      `request_timeout_ms=${reqTimeoutRes.timeoutMs.toString()} first_event_timeout_ms=${firstEventRes.timeoutMs.toString()} ` +
      `max_retries=${maxRetriesRes.retries.toString()} wrapup_iterations=${wrapupRes.iterations.toString()} ` +
      `reply_nudges=${nudgesRes.nudges.toString()} max_history_turns=${historyRes.maxUnits?.toString() ?? 'unbounded'} ` +
      `tool_timeout_ms=${toolTimeoutRes.timeoutMs.toString()}`
  )
);

if (telemetry) {
  for (const w of traceRes.warnings) {
    console.warn(redactSecrets(w));
  }
  console.info(redactSecrets(`[config] tracing ${describeTraceSettings(traceRes.settings)}`));
}

const sendFrame = (frame: object): void => {
  originalStdoutWrite(`${JSON.stringify(frame)}\n`);
};

// Shared by the ACP_MCP_COMMAND client and the HTTP servers a session asks for.
const mcpOptions: McpClientOptions = {
  toolTimeoutMs: toolTimeoutRes.timeoutMs,
  checkDeclarations: async (batch) => {
    if (baseUrlRes.baseUrl === null || !geminiApiKey || !isWellFormedApiKey(geminiApiKey)) {
      return { ok: true };
    }
    return countTokens({
      baseUrl: baseUrlRes.baseUrl,
      apiVersion: apiVersionRes.apiVersion,
      model: modelRes.model,
      apiKey: geminiApiKey,
      declarations: batch,
      redact: redactSecrets
    });
  },
  onDropped: (name) => {
    metrics?.recordToolDropped(name);
  }
};
const mcp = new McpClient(mcpConfigRes.command, mcpConfigRes.args, mcpOptions);

mcp.init().catch((err: unknown) => {
  const msg = err instanceof Error ? err.message : String(err);
  console.warn(redactSecrets(`MCP initial connection failed: ${msg}. Will retry when tools are needed.`));
});

const routers = new ModelRouterRegistry();
const thinking = new ThinkingMemory();

const loopConfig: LoopConfig = {
  baseUrl: baseUrlRes.baseUrl,
  baseUrlError: baseUrlRes.baseUrl === null ? baseUrlRes.error : undefined,
  apiVersion: apiVersionRes.apiVersion,
  apiKey: geminiApiKey,
  fallbackModel: fallbackRes.model,
  thinking: {
    primary: thinkingRes.primary,
    fallback: thinkingRes.fallback
  },
  ...(temperatureRes.temperature !== undefined ? { temperature: temperatureRes.temperature } : {}),
  ...(safetyRes.settings && safetyRes.settings.length > 0 ? { safetySettings: safetyRes.settings } : {}),
  ...(storeRes.store !== undefined ? { store: storeRes.store } : {}),
  requestTimeoutMs: reqTimeoutRes.timeoutMs,
  firstEventTimeoutMs: firstEventRes.timeoutMs,
  maxRetries: maxRetriesRes.retries,
  maxIterations: iterRes.limit,
  wrapupIterations: wrapupRes.iterations,
  replyNudges: nudgesRes.nudges,
  maxHistoryUnits: historyRes.maxUnits,
  lookupTools,
  account: process.env.GEMINI_ACCOUNT ?? '',
  redact: redactSecrets
};

const turnDeps: TurnDeps = {
  mcp,
  telemetry,
  metrics,
  routers,
  thinking,
  config: loopConfig,
  send: sendFrame
};

function readSystemPromptFile(): string | null {
  const filePath = process.env.ACP_SYSTEM_PROMPT_FILE ?? process.env.BUZZ_ACP_SYSTEM_PROMPT_FILE ?? './system-prompt.md';
  if (!existsSync(filePath)) {
    return null;
  }
  try {
    return readFileSync(filePath, 'utf8');
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    console.warn(redactSecrets(`Could not read system prompt file ${filePath}: ${msg}`));
    return null;
  }
}

const router = new AcpRouter({
  send: sendFrame,
  runTurn: (session, id, promptText) => runTurn(session, id, promptText, turnDeps),
  readSystemPromptFile,
  openMcp: (request) => openSessionMcp(request, mcp, mcpOptions),
  availableModels,
  defaultModel: modelRes.model,
  defaultThinkingLevel: thinkingRes.primary?.thinkingLevel,
  version: PACKAGE_VERSION
});

// 6. Process stdin NDJSON frames; drain running prompts on EOF; bounded cancel on signal.
const rl = readline.createInterface({
  input: process.stdin,
  terminal: false
});

const inFlightHandlers = new Set<Promise<void>>();
let eofDraining = false;
let signalShuttingDown = false;

rl.on('line', (line: string) => {
  const trimmed = line.trim();
  if (!trimmed) {
    return;
  }
  try {
    const rpc: unknown = JSON.parse(trimmed);
    const p = router
      .handle(rpc)
      .catch((err: unknown) => {
        const msg = err instanceof Error ? err.message : String(err);
        console.error(redactSecrets(`Unhandled ACP router error: ${msg}`));
      })
      .finally(() => {
        inFlightHandlers.delete(p);
      });
    inFlightHandlers.add(p);
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    console.error(redactSecrets(`Invalid JSON-RPC frame: ${msg}`));
  }
});

async function shutdownBySignal(signal: string): Promise<void> {
  if (signalShuttingDown) {
    return;
  }
  signalShuttingDown = true;
  console.info(`Received ${signal}, cancelling active turns and shutting down...`);
  const forceTimer = setTimeout(() => process.exit(0), 4500);
  forceTimer.unref();
  router.cancelAll();
  await Promise.race([
    Promise.allSettled([...inFlightHandlers]).then(() => router.idle()),
    sleep(3000)
  ]);
  await Promise.race([
    Promise.allSettled([router.closeSessions(), mcp.close(), telemetry?.shutdown(), metrics?.shutdown()]),
    sleep(1200)
  ]);
  clearTimeout(forceTimer);
  process.exit(0);
}

async function drainOnEof(): Promise<void> {
  if (eofDraining || signalShuttingDown) {
    return;
  }
  eofDraining = true;

  // On stdin EOF: allow all queued/active prompts to complete normally unless a signal cancels shutdown.
  while (inFlightHandlers.size > 0 && !signalShuttingDown) {
    await Promise.allSettled([...inFlightHandlers]);
  }
  if (signalShuttingDown) {
    return;
  }
  await router.idle();
  if (signalShuttingDown) {
    return;
  }
  await Promise.race([
    Promise.allSettled([router.closeSessions(), mcp.close(), telemetry?.shutdown(), metrics?.shutdown()]),
    sleep(2000)
  ]);
  if (!signalShuttingDown) {
    process.exit(0);
  }
}

rl.on('close', () => {
  void drainOnEof();
});

process.on('SIGTERM', () => {
  void shutdownBySignal('SIGTERM');
});

process.on('SIGINT', () => {
  void shutdownBySignal('SIGINT');
});
