import http from 'node:http';
import { fileURLToPath } from 'node:url';
import type { AddressInfo } from 'node:net';
import { AcpRouter } from '../../src/acp/router.js';
import type { SessionState } from '../../src/acp/session.js';
import { ThinkingMemory, ModelRouterRegistry } from '../../src/gemini/route.js';
import { validateContents } from '../../src/gemini/history.js';
import { McpClient } from '../../src/mcp-client.js';
import { openSessionMcp } from '../../src/session-mcp.js';
import type { MetricsPort, TelemetryPort } from '../../src/ports.js';
import type { LoopConfig, TurnDeps } from '../../src/turn/model-call.js';
import { runTurn } from '../../src/turn/loop.js';
import type { GeminiContent, GeminiSSEChunk, GeminiUsageMetadata } from '../../src/types.js';

export const MOCK_MCP = fileURLToPath(new URL('../fixtures/mock-mcp-server.mjs', import.meta.url));

export interface RecordedRequest {
  model: string;
  method: string;
  body: {
    contents: GeminiContent[];
    systemInstruction?: { parts: { text: string }[] };
    tools?: { functionDeclarations: Array<{ name: string; description: string; parametersJsonSchema: unknown }> }[];
    generationConfig?: {
      temperature?: number;
      thinkingConfig?: Record<string, unknown>;
    };
  };
  arrivedAt: number;
}

export type GeminiHandler = (
  res: http.ServerResponse,
  n: number,
  req: RecordedRequest
) => void | Promise<void>;

export function sseChunk(chunk: GeminiSSEChunk): string {
  return `data: ${JSON.stringify(chunk)}\r\n\r\n`;
}

export function sseReply(
  res: http.ServerResponse,
  chunks: GeminiSSEChunk[],
  modelVersion = 'gemini-3.8-flash'
): void {
  res.writeHead(200, {
    'Content-Type': 'text/event-stream; charset=utf-8',
    'Cache-Control': 'no-cache',
    Connection: 'keep-alive'
  });
  for (const ch of chunks) {
    res.write(sseChunk({ modelVersion, ...ch }));
  }
  res.end();
}

export function textAnswer(
  text: string,
  finishReason = 'STOP',
  usage: GeminiUsageMetadata = { promptTokenCount: 10, candidatesTokenCount: 5, totalTokenCount: 15 }
): GeminiSSEChunk[] {
  return [
    {
      candidates: [{ content: { role: 'model', parts: [{ text }] }, finishReason }],
      usageMetadata: usage
    }
  ];
}

export function callAnswer(
  calls: Array<{ id?: string; name: string; args?: Record<string, unknown>; signature?: string }>,
  finishReason = 'STOP',
  usage: GeminiUsageMetadata = { promptTokenCount: 15, candidatesTokenCount: 8, totalTokenCount: 23 }
): GeminiSSEChunk[] {
  return [
    {
      candidates: [
        {
          content: {
            role: 'model',
            parts: calls.map((c, idx) => ({
              functionCall: { ...(c.id ? { id: c.id } : {}), name: c.name, args: c.args ?? {} },
              ...(idx === 0 && c.signature !== '' ? { thoughtSignature: c.signature ?? 'SIG_TEST' } : {})
            }))
          },
          finishReason
        }
      ],
      usageMetadata: usage
    }
  ];
}

export async function startMockGeminiServer(handler: GeminiHandler): Promise<{
  baseUrl: string;
  requests: RecordedRequest[];
  close: () => Promise<void>;
}> {
  const requests: RecordedRequest[] = [];
  let count = 0;

  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8');
      const parsed = raw ? (JSON.parse(raw) as RecordedRequest['body']) : { contents: [] };
      const urlPath = req.url ?? '';
      const match = /\/models\/([^/:?]+):([^?]+)/.exec(urlPath);
      const model = match?.[1] ?? 'unknown';
      const method = match?.[2] ?? 'unknown';

      if (method === 'streamGenerateContent' && parsed.contents) {
        const shapeCheck = validateContents(parsed.contents);
        if (!shapeCheck.ok) {
          res.writeHead(400, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              error: {
                code: 400,
                message: `Please ensure that function response turn comes immediately (${shapeCheck.problem})`,
                status: 'INVALID_ARGUMENT'
              }
            })
          );
          return;
        }
      }

      count += 1;
      const recorded: RecordedRequest = {
        model,
        method,
        body: parsed,
        arrivedAt: Date.now()
      };
      requests.push(recorded);
      Promise.resolve(handler(res, count, recorded)).catch(() => {
        if (!res.headersSent) {
          res.writeHead(500);
          res.end();
        }
      });
    });
  });

  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address() as AddressInfo;
  return {
    baseUrl: `http://127.0.0.1:${addr.port.toString()}`,
    requests,
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      })
  };
}

export interface HarnessOptions {
  handler: GeminiHandler;
  config?: Partial<LoopConfig>;
  mcpEnv?: Record<string, string | undefined>;
  telemetry?: TelemetryPort | null;
  metrics?: MetricsPort | null;
  availableModels?: string[];
  defaultModel?: string;
  /** `session/new` `mcpServers`. */
  mcpServers?: unknown[];
}

export async function createTurnHarness(opts: HarnessOptions) {
  const server = await startMockGeminiServer(opts.handler);
  const savedEnv: Record<string, string | undefined> = {};
  if (opts.mcpEnv) {
    for (const [k, v] of Object.entries(opts.mcpEnv)) {
      savedEnv[k] = process.env[k];
      if (v === undefined) {
        delete process.env[k];
      } else {
        process.env[k] = v;
      }
    }
  }

  const mcp = new McpClient(MOCK_MCP, [], { toolTimeoutMs: 5000 });
  const sentFrames: Array<Record<string, unknown>> = [];
  const routers = new ModelRouterRegistry();
  const thinking = new ThinkingMemory();

  const defaultModel = opts.defaultModel ?? 'gemini-3.8-flash';
  const config: LoopConfig = {
    baseUrl: server.baseUrl,
    apiVersion: 'v1beta',
    apiKey: 'AQ.testkey0000000000000000000000000000000000000000000000',
    fallbackModel: null,
    thinking: { primary: { thinkingLevel: 'LOW' }, fallback: { thinkingLevel: 'LOW' } },
    temperature: 1.0,
    requestTimeoutMs: 5000,
    firstEventTimeoutMs: 5000,
    maxRetries: 2,
    maxIterations: 15,
    wrapupIterations: 2,
    replyNudges: 1,
    maxHistoryUnits: null,
    lookupTools: new Set(['knowledge_search', 'knowledge_show', 'knowledge_evidence']),
    ...opts.config
  };

  const deps: TurnDeps = {
    mcp,
    telemetry: opts.telemetry ?? null,
    metrics: opts.metrics ?? null,
    routers,
    thinking,
    config,
    send: (frame) => sentFrames.push(frame as Record<string, unknown>)
  };

  let rpcId = 0;
  const router = new AcpRouter({
    send: (frame) => sentFrames.push(frame as Record<string, unknown>),
    runTurn: (session: SessionState, id: string | number, promptText: string) =>
      runTurn(session, id, promptText, deps),
    readSystemPromptFile: () => 'Test persona',
    openMcp: (request) => openSessionMcp(request, mcp, { toolTimeoutMs: 5000 }),
    availableModels: opts.availableModels ?? [
      defaultModel,
      ...(config.fallbackModel ? [config.fallbackModel] : [])
    ],
    defaultModel,
    defaultThinkingLevel: config.thinking.primary?.thinkingLevel,
    version: '0.1.0'
  });

  await router.handle({
    jsonrpc: '2.0',
    id: ++rpcId,
    method: 'session/new',
    params: { sessionId: 'test-session', mcpServers: opts.mcpServers ?? [] }
  });

  const startPrompt = (text: string) => {
    const id = ++rpcId;
    const promise = router.handle({
      jsonrpc: '2.0',
      id,
      method: 'session/prompt',
      params: { sessionId: 'test-session', prompt: text }
    });
    const waitResult = async () => {
      await promise;
      return sentFrames.find((f) => f.id === id);
    };
    return { id, promise, result: waitResult() };
  };

  const steer = async (text: string) => {
    const id = ++rpcId;
    await router.handle({
      jsonrpc: '2.0',
      id,
      method: '_session/steering',
      params: { sessionId: 'test-session', prompt: text }
    });
    return sentFrames.find((f) => f.id === id)?.result as Record<string, unknown> | undefined;
  };

  const cancel = async () => {
    await router.handle({
      jsonrpc: '2.0',
      method: 'session/cancel',
      params: { sessionId: 'test-session' }
    });
  };

  const cleanup = async () => {
    await router.idle();
    await router.closeSessions();
    await mcp.close();
    await server.close();
    for (const [k, v] of Object.entries(savedEnv)) {
      if (v === undefined) {
        delete process.env[k];
      } else {
        process.env[k] = v;
      }
    }
  };

  return {
    router,
    deps,
    server,
    sentFrames,
    mcp,
    startPrompt,
    steer,
    cancel,
    cleanup,
    getSession: () => router.sessions.get('test-session')!
  };
}

export async function waitUntil(
  cond: () => boolean,
  timeoutMs = 5000,
  what = 'condition'
): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!cond()) {
    if (Date.now() > deadline) {
      throw new Error(`Timed out waiting for ${what}`);
    }
    await new Promise((r) => setTimeout(r, 15));
  }
}
