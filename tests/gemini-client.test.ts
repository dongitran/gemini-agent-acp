import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import { afterEach, describe, expect, it } from 'vitest';
import {
  buildRequest,
  buildStreamUrl,
  countTokens,
  parseGeminiHttpError,
  streamGenerateContent,
} from '../src/gemini/client.js';
import { ModelHttpError, ModelTimeoutError } from '../src/gemini/errors.js';
import { FirstEventTimeoutError } from '../src/gemini/sse.js';
import type { GeminiFunctionDeclaration } from '../src/types.js';

const servers: Array<{ close: (cb?: () => void) => void; closeAllConnections?: () => void }> = [];

async function startMockServer(
  handler: (req: IncomingMessage, res: ServerResponse, body: string) => void,
): Promise<{ url: string; close: () => Promise<void> }> {
  const srv = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => {
      handler(req, res, Buffer.concat(chunks).toString('utf8'));
    });
  });
  await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', resolve));
  servers.push(srv);
  const { port } = srv.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${port.toString()}`,
    close: async () => {
      srv.closeAllConnections?.();
      await new Promise<void>((resolve) => srv.close(() => resolve()));
    },
  };
}

afterEach(async () => {
  while (servers.length > 0) {
    const srv = servers.pop();
    if (srv) {
      srv.closeAllConnections?.();
      await new Promise<void>((resolve) => srv.close(() => resolve()));
    }
  }
});

const SAMPLE_DECL: GeminiFunctionDeclaration = {
  name: 'get_weather',
  description: 'Get weather',
  parametersJsonSchema: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
};

describe('buildStreamUrl & buildRequest', () => {
  it('constructs stream URL and omits empty/null optional request fields', () => {
    expect(buildStreamUrl('https://generativelanguage.googleapis.com/', 'v1beta', 'gemini-3.8-flash')).toBe(
      'https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse',
    );
    expect(
      buildRequest({
        contents: [{ role: 'user', parts: [{ text: 'hi' }] }],
        systemInstruction: '   ',
        tools: [],
        temperature: 1.0,
        thinkingConfig: null,
      }),
    ).toEqual({
      contents: [{ role: 'user', parts: [{ text: 'hi' }] }],
      generationConfig: { temperature: 1.0 },
    });
    expect(
      buildRequest({
        contents: [{ role: 'user', parts: [{ text: 'hi' }] }],
        systemInstruction: 'Be helpful.',
        tools: [SAMPLE_DECL],
        temperature: 0.5,
        thinkingConfig: { thinkingLevel: 'LOW', includeThoughts: true },
        safetySettings: [{ category: 'HARM_CATEGORY_HARASSMENT', threshold: 'BLOCK_ONLY_HIGH' }],
        store: false,
      }),
    ).toEqual({
      contents: [{ role: 'user', parts: [{ text: 'hi' }] }],
      systemInstruction: { parts: [{ text: 'Be helpful.' }] },
      tools: [{ functionDeclarations: [SAMPLE_DECL] }],
      generationConfig: { temperature: 0.5, thinkingConfig: { thinkingLevel: 'LOW', includeThoughts: true } },
      safetySettings: [{ category: 'HARM_CATEGORY_HARASSMENT', threshold: 'BLOCK_ONLY_HIGH' }],
      store: false,
    });
  });
});

describe('parseGeminiHttpError [m3]', () => {
  it('parses alt=sse plain object JSON errors with reason in non-first details entry, array JSON, HTML, and redacts secrets', () => {
    const objBody = JSON.stringify({
      error: {
        code: 429,
        message: 'Quota exceeded for key AQ.secret123456',
        status: 'RESOURCE_EXHAUSTED',
        details: [{ '@type': 'type.googleapis.com/google.rpc.RetryInfo', retryDelay: '35s' }, { reason: 'RATE_LIMIT_EXCEEDED' }],
      },
    });
    const parsedObj = parseGeminiHttpError(429, objBody, (s) => s.replace('AQ.secret123456', '[REDACTED]'));
    expect(parsedObj).toBeInstanceOf(ModelHttpError);
    expect(parsedObj).toMatchObject({
      status: 429,
      errorStatus: 'RESOURCE_EXHAUSTED',
      reason: 'RATE_LIMIT_EXCEEDED',
      retryDelayMs: 35_000,
    });
    expect(parsedObj.message).toContain('[REDACTED]');
    expect(parsedObj.message).not.toContain('AQ.secret123456');

    const arrBody = JSON.stringify([{ error: { code: 400, message: 'bad', status: 'INVALID_ARGUMENT', details: [{ reason: 'API_KEY_INVALID' }] } }]);
    expect(parseGeminiHttpError(400, arrBody)).toMatchObject({
      status: 400,
      errorStatus: 'INVALID_ARGUMENT',
      reason: 'API_KEY_INVALID',
      message: 'bad',
    });

    const htmlErr = parseGeminiHttpError(502, '<html><body>502 Bad Gateway AQ.secret123456</body></html>', (s) =>
      s.replace('AQ.secret123456', '[REDACTED]'),
    );
    expect(htmlErr.status).toBe(502);
    expect(htmlErr.message).toContain('[REDACTED]');
  });
});

describe('streamGenerateContent & countTokens HTTP transport', () => {
  it('refuses null baseUrl or missing apiKey before connecting', async () => {
    let connections = 0;
    const srv = await startMockServer((_req, res) => {
      connections++;
      res.end();
    });
    await expect(
      streamGenerateContent({
        baseUrl: null,
        baseUrlError: 'Refusing GEMINI_BASE_URL=http://10.0.0.5:4000',
        apiVersion: 'v1beta',
        model: 'gemini-3.8-flash',
        apiKey: 'AQ.abc',
        request: buildRequest({ contents: [{ role: 'user', parts: [{ text: 'hi' }] }], temperature: 1 }),
        requestTimeoutMs: 5_000,
        firstEventTimeoutMs: 5_000,
      }),
    ).rejects.toThrow('Refusing GEMINI_BASE_URL=http://10.0.0.5:4000');

    await expect(
      streamGenerateContent({
        baseUrl: srv.url,
        apiVersion: 'v1beta',
        model: 'gemini-3.8-flash',
        apiKey: null,
        request: buildRequest({ contents: [{ role: 'user', parts: [{ text: 'hi' }] }], temperature: 1 }),
        requestTimeoutMs: 5_000,
        firstEventTimeoutMs: 5_000,
      }),
    ).rejects.toThrow(/GEMINI_API_KEY/);
    expect(connections).toBe(0);
  });

  it('sends key only in x-goog-api-key header, streams deltas, and handles text/event-stream HTTP errors [m3]', async () => {
    let seenUrl = '';
    let seenHeader = '';
    const srv = await startMockServer((req, res) => {
      seenUrl = req.url ?? '';
      seenHeader = String(req.headers['x-goog-api-key'] ?? '');
      if (seenUrl.includes('error-model')) {
        res.writeHead(400, { 'content-type': 'text/event-stream' });
        res.end(
          JSON.stringify({
            error: {
              code: 400,
              message: 'API key not valid.',
              status: 'INVALID_ARGUMENT',
              details: [{ reason: 'API_KEY_INVALID' }],
            },
          }),
        );
        return;
      }
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.write('data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Thinking","thought":true}]}}]}\r\n\r\n');
      res.write('data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Hello "}]}}]}\r\n\r\n');
      res.end(
        'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"world"}]},"finishReason":"STOP"}],"modelVersion":"gemini-3.8-flash","usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2,"totalTokenCount":12}}\r\n\r\n',
      );
    });

    const thoughts: string[] = [];
    const texts: string[] = [];
    const res = await streamGenerateContent({
      baseUrl: srv.url,
      apiVersion: 'v1beta',
      model: 'gemini-3.8-flash',
      apiKey: 'AQ.secretkey',
      request: buildRequest({ contents: [{ role: 'user', parts: [{ text: 'hi' }] }], temperature: 1 }),
      requestTimeoutMs: 5_000,
      firstEventTimeoutMs: 5_000,
      onThoughtDelta: (d) => thoughts.push(d),
      onTextDelta: (d) => texts.push(d),
    });

    expect(seenUrl).toBe('/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse');
    expect(seenUrl).not.toContain('key=');
    expect(seenHeader).toBe('AQ.secretkey');
    expect(thoughts).toEqual(['Thinking']);
    expect(texts).toEqual(['Hello ', 'world']);
    expect(res.accumulator.text()).toBe('Hello world');

    await expect(
      streamGenerateContent({
        baseUrl: srv.url,
        apiVersion: 'v1beta',
        model: 'error-model',
        apiKey: 'AQ.bad',
        request: buildRequest({ contents: [{ role: 'user', parts: [{ text: 'hi' }] }], temperature: 1 }),
        requestTimeoutMs: 5_000,
        firstEventTimeoutMs: 5_000,
      }),
    ).rejects.toMatchObject({ status: 400, reason: 'API_KEY_INVALID' });
  });

  it('cuts hung response headers at min(requestTimeoutMs, firstEventTimeoutMs) with matching error and aborts mid-stream cleanly', async () => {
    let closedMidStream = false;
    const srv = await startMockServer((req, res) => {
      if (req.url?.includes('hang-headers')) {
        // never write headers
        return;
      }
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.write('data: {"candidates":[{"content":{"role":"model","parts":[{"text":"part1"}]}}]}\r\n\r\n');
      req.on('close', () => {
        closedMidStream = true;
      });
    });

    await expect(
      streamGenerateContent({
        baseUrl: srv.url,
        apiVersion: 'v1beta',
        model: 'hang-headers',
        apiKey: 'AQ.k',
        request: buildRequest({ contents: [{ role: 'user', parts: [{ text: 'hi' }] }], temperature: 1 }),
        requestTimeoutMs: 5_000,
        firstEventTimeoutMs: 40,
      }),
    ).rejects.toThrow(FirstEventTimeoutError);

    await expect(
      streamGenerateContent({
        baseUrl: srv.url,
        apiVersion: 'v1beta',
        model: 'hang-headers',
        apiKey: 'AQ.k',
        request: buildRequest({ contents: [{ role: 'user', parts: [{ text: 'hi' }] }], temperature: 1 }),
        requestTimeoutMs: 40,
        firstEventTimeoutMs: 5_000,
      }),
    ).rejects.toThrow(ModelTimeoutError);

    const ac = new AbortController();
    setTimeout(() => ac.abort(new Error('client cancel')), 40);
    await expect(
      streamGenerateContent({
        baseUrl: srv.url,
        apiVersion: 'v1beta',
        model: 'midstream',
        apiKey: 'AQ.k',
        request: buildRequest({ contents: [{ role: 'user', parts: [{ text: 'hi' }] }], temperature: 1 }),
        requestTimeoutMs: 5_000,
        firstEventTimeoutMs: 5_000,
        signal: ac.signal,
      }),
    ).rejects.toThrow();
    await new Promise((r) => setTimeout(r, 30));
    expect(closedMidStream).toBe(true);
  });

  it('countTokens posts canonical body and distinguishes invalid_schema, auth, and transient errors', async () => {
    let capturedBody = '';
    let capturedKey = '';
    const srv = await startMockServer((req, res, body) => {
      capturedBody = body;
      capturedKey = String(req.headers['x-goog-api-key'] ?? '');
      if (req.url?.includes('schema-bad')) {
        res.writeHead(400, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: { code: 400, message: 'exclusiveMinimum must be number', status: 'INVALID_ARGUMENT' } }));
        return;
      }
      if (req.url?.includes('auth-bad')) {
        res.writeHead(400, { 'content-type': 'application/json' });
        res.end(
          JSON.stringify({
            error: {
              code: 400,
              message: 'API key not valid.',
              status: 'INVALID_ARGUMENT',
              details: [{ reason: 'API_KEY_INVALID' }],
            },
          }),
        );
        return;
      }
      if (req.url?.includes('unavailable')) {
        res.writeHead(503, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: { code: 503, message: 'High demand', status: 'UNAVAILABLE' } }));
        return;
      }
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ totalTokens: 42 }));
    });

    const okRes = await countTokens({
      baseUrl: srv.url,
      apiVersion: 'v1beta',
      model: 'gemini-3.8-flash',
      apiKey: 'AQ.ct',
      declarations: [SAMPLE_DECL],
    });
    expect(okRes).toEqual({ ok: true });
    expect(capturedKey).toBe('AQ.ct');
    expect(JSON.parse(capturedBody)).toEqual({
      generateContentRequest: {
        model: 'models/gemini-3.8-flash',
        contents: [{ role: 'user', parts: [{ text: '.' }] }],
        tools: [{ functionDeclarations: [SAMPLE_DECL] }],
      },
    });

    expect(
      await countTokens({
        baseUrl: srv.url,
        apiVersion: 'v1beta',
        model: 'schema-bad',
        apiKey: 'AQ.ct',
        declarations: [SAMPLE_DECL],
      }),
    ).toMatchObject({ ok: false, kind: 'invalid_schema', status: 400 });

    expect(
      await countTokens({
        baseUrl: srv.url,
        apiVersion: 'v1beta',
        model: 'auth-bad',
        apiKey: 'AQ.bad',
        declarations: [SAMPLE_DECL],
      }),
    ).toMatchObject({ ok: false, kind: 'auth', status: 400 });

    expect(
      await countTokens({
        baseUrl: srv.url,
        apiVersion: 'v1beta',
        model: 'unavailable',
        apiKey: 'AQ.ct',
        declarations: [SAMPLE_DECL],
      }),
    ).toMatchObject({ ok: false, kind: 'transient', status: 503 });
  });
});
