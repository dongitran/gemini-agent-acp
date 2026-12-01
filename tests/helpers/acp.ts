import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { GeminiContent, GeminiSSEChunk } from '../../src/types.js';
import { startCollector, type DecodedSpan } from './otlp.js';

const DIR = path.dirname(fileURLToPath(import.meta.url));
export const INDEX_PATH = path.resolve(DIR, '../../dist/index.js');
export const MOCK_MCP = path.resolve(DIR, '../fixtures/mock-mcp-server.mjs');
export const E2E_API_KEY = 'AQ.testkey0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ';

const HOST_SETTINGS = /^(OTEL_|PHOENIX_|ACP_|BUZZ_|GEMINI_|GOOGLE_|MCP_TOOL_TIMEOUT_MS$)/;

export function sseChunk(chunk: GeminiSSEChunk): string {
  return `data: ${JSON.stringify(chunk)}\r\n\r\n`;
}

export function sse(res: http.ServerResponse, chunks: GeminiSSEChunk[], modelVersion = 'gemini-3.8-flash'): void {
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

export function textChunks(content: string, finishReason = 'STOP'): GeminiSSEChunk[] {
  return [
    {
      candidates: [{ content: { role: 'model', parts: [{ text: content }] }, finishReason }],
      usageMetadata: { promptTokenCount: 50, cachedContentTokenCount: 20, candidatesTokenCount: 10, totalTokenCount: 60 }
    }
  ];
}

export function callChunks(
  calls: Array<{ id?: string; name: string; args?: Record<string, unknown>; signature?: string }>,
  finishReason = 'STOP'
): GeminiSSEChunk[] {
  return [
    {
      candidates: [
        {
          content: {
            role: 'model',
            parts: calls.map((c, i) => ({
              functionCall: { ...(c.id ? { id: c.id } : {}), name: c.name, args: c.args ?? {} },
              ...(i === 0 ? { thoughtSignature: c.signature ?? `SIG_E2E_${c.name}` } : {})
            }))
          },
          finishReason
        }
      ],
      usageMetadata: { promptTokenCount: 60, cachedContentTokenCount: 10, candidatesTokenCount: 12, thoughtsTokenCount: 8, totalTokenCount: 80 }
    }
  ];
}

export async function waitFor(cond: () => boolean, timeoutMs = 10_000, what = 'condition'): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!cond()) {
    if (Date.now() > deadline) {
      throw new Error(`Timed out waiting for ${what}`);
    }
    await new Promise((r) => setTimeout(r, 20));
  }
}

export interface RecordedHttpRequest {
  model: string;
  method: string;
  headers: http.IncomingHttpHeaders;
  body: Record<string, unknown> & {
    contents?: GeminiContent[];
    systemInstruction?: { parts: Array<{ text: string }> };
    generationConfig?: { temperature?: number; thinkingConfig?: Record<string, unknown> };
    tools?: Array<{ functionDeclarations: Array<{ name: string; description: string; parametersJsonSchema: unknown }> }>;
    generateContentRequest?: {
      model?: string;
      contents?: GeminiContent[];
      tools?: Array<{ functionDeclarations: Array<{ name: string; description: string; parametersJsonSchema: unknown }> }>;
    };
  };
}

export interface SpawnAdapterOptions {
  env?: Record<string, string | undefined>;
  cwd?: string;
  trace?: boolean;
  reply: (res: http.ServerResponse, streamCount: number, req: RecordedHttpRequest) => void | Promise<void>;
  countTokens?: (res: http.ServerResponse, req: RecordedHttpRequest) => void | Promise<void>;
  run?: (io: {
    send: (frame: Record<string, unknown>) => void;
    closeStdin: () => void;
    signalProcess: (sig?: NodeJS.Signals) => boolean;
    stdout: () => string;
    stderr: () => string;
    messages: () => Array<Record<string, unknown>>;
  }) => Promise<void>;
}

export async function runSpawnedAdapter(opts: SpawnAdapterOptions): Promise<{
  exitCode: number | null;
  stdout: string;
  stderr: string;
  messages: Array<Record<string, unknown>>;
  requests: RecordedHttpRequest[];
  countTokensRequests: RecordedHttpRequest[];
  calls: string[];
  mcpEnv: string[];
  spans: DecodedSpan[];
}> {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gemini-acp-e2e-'));
  const callLog = path.join(tmpDir, 'calls.log');
  const envLog = path.join(tmpDir, 'mcp-env.json');

  const requests: RecordedHttpRequest[] = [];
  const countTokensRequests: RecordedHttpRequest[] = [];

  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8');
      const parsed = raw ? (JSON.parse(raw) as RecordedHttpRequest['body']) : {};
      const match = /\/models\/([^/:?]+):([^?]+)/.exec(req.url ?? '');
      const recorded: RecordedHttpRequest = {
        model: match?.[1] ?? 'unknown',
        method: match?.[2] ?? 'unknown',
        headers: req.headers,
        body: parsed
      };

      if (recorded.method === 'countTokens') {
        countTokensRequests.push(recorded);
        if (opts.countTokens) {
          Promise.resolve(opts.countTokens(res, recorded)).catch(() => {
            res.writeHead(500);
            res.end();
          });
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ totalTokens: 50 }));
        return;
      }

      requests.push(recorded);
      Promise.resolve(opts.reply(res, requests.length, recorded)).catch(() => {
        if (!res.headersSent) {
          res.writeHead(500);
          res.end();
        }
      });
    });
  });

  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port.toString()}`;
  const collector = opts.trace ? await startCollector() : null;

  const cleanEnv: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.env)) {
    if (v !== undefined && !HOST_SETTINGS.test(k)) {
      cleanEnv[k] = v;
    }
  }

  Object.assign(cleanEnv, {
    GEMINI_API_KEY: E2E_API_KEY,
    GEMINI_BASE_URL: baseUrl,
    GEMINI_MODEL: 'gemini-3.8-flash',
    ACP_MCP_COMMAND: MOCK_MCP,
    MOCK_MCP_CALL_LOG: callLog,
    MOCK_MCP_ENV_LOG: envLog,
    ...(collector ? { OTEL_EXPORTER_OTLP_TRACES_ENDPOINT: collector.url } : {})
  });
  if (opts.env) {
    for (const [k, v] of Object.entries(opts.env)) {
      if (v === undefined) {
        delete cleanEnv[k];
      } else {
        cleanEnv[k] = v;
      }
    }
  }

  let stdout = '';
  let stderr = '';
  const child = spawn(process.execPath, [INDEX_PATH], {
    cwd: opts.cwd ?? tmpDir,
    env: cleanEnv,
    stdio: ['pipe', 'pipe', 'pipe']
  });

  child.stdout.setEncoding('utf8');
  child.stderr.setEncoding('utf8');
  child.stdout.on('data', (d: string) => {
    stdout += d;
  });
  child.stderr.on('data', (d: string) => {
    stderr += d;
  });

  const parseMessages = (): Array<Record<string, unknown>> =>
    stdout
      .split('\n')
      .map((l) => l.trim())
      .filter(Boolean)
      .flatMap((line) => {
        try {
          return [JSON.parse(line) as Record<string, unknown>];
        } catch {
          return [];
        }
      });

  const send = (frame: Record<string, unknown>) => {
    child.stdin.write(`${JSON.stringify(frame)}\n`);
  };

  let stdinClosed = false;
  const closeStdin = () => {
    if (!stdinClosed) {
      stdinClosed = true;
      child.stdin.end();
    }
  };

  const exitPromise = new Promise<number | null>((resolve) => {
    child.on('exit', (code) => resolve(code));
  });

  try {
    if (opts.run) {
      await opts.run({
        send,
        closeStdin,
        signalProcess: (sig = 'SIGTERM') => child.kill(sig),
        stdout: () => stdout,
        stderr: () => stderr,
        messages: parseMessages
      });
    }
    closeStdin();
    const exitCode = await Promise.race([
      exitPromise,
      new Promise<never>((_, reject) =>
        setTimeout(() => {
          child.kill('SIGKILL');
          reject(new Error(`Adapter process did not exit; stderr:\n${stderr}`));
        }, 15_000)
      )
    ]);

    const calls = fs.existsSync(callLog) ? fs.readFileSync(callLog, 'utf8').trim().split('\n').filter(Boolean) : [];
    const mcpEnv = fs.existsSync(envLog) ? (JSON.parse(fs.readFileSync(envLog, 'utf8')) as string[]) : [];

    return {
      exitCode,
      stdout,
      stderr,
      messages: parseMessages(),
      requests,
      countTokensRequests,
      calls,
      mcpEnv,
      spans: collector ? collector.spans : []
    };
  } finally {
    server.closeAllConnections();
    await new Promise<void>((resolve) => server.close(() => resolve()));
    await collector?.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}
