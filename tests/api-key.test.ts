/**
 * A missing, malformed or refused API key: the turn fails with -32000 ("authentication required") and a message that
 * says to fix the key, and nothing the adapter writes holds any part of it.
 */
import type http from 'node:http';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DEFAULT_BASE_URL, isWellFormedApiKey } from '../src/config.js';
import { countTokens, streamGenerateContent } from '../src/gemini/client.js';
import { classifyGeminiError, describeKeyRejection, ModelHttpError, quotesApiKey } from '../src/gemini/errors.js';
import { runSpawnedAdapter, waitFor } from './helpers/acp.js';
import { createTurnHarness, type GeminiHandler } from './helpers/mock-gemini.js';

const HEAD = 'AQ.4fJ8qLm2ZxQe';
const TAIL = 'Vb7RtKp9Wd3NhY';
const KEY = `${HEAD}${TAIL}`;
const REFUSED =
  'the API rejected GEMINI_API_KEY / GOOGLE_API_KEY. Check the key and restart the agent.';

const MALFORMED: Array<[string, string]> = [
  ['a space', `${HEAD} ${TAIL}`],
  ['a tab', `${HEAD}\t${TAIL}`],
  ['a line break', `${HEAD}\n${TAIL}`],
  ['a carriage return', `${HEAD}\r${TAIL}`],
  ['a control character', `${HEAD}\x7f${TAIL}`],
  ['an accented letter', `${HEAD}é${TAIL}`],
  ['a character outside Latin-1', `${HEAD}\u2028${TAIL}`]
];

/** No four characters of the key in a row are in `written`. */
function expectKeyHidden(written: string): void {
  for (const half of [HEAD, TAIL]) {
    for (let at = 0; at + 4 <= half.length; at += 1) {
      expect(written).not.toContain(half.slice(at, at + 4));
    }
  }
}

/** Answers with a Gemini error body. */
function refuse(status: number, message: string, reason?: string) {
  return (res: http.ServerResponse) => {
    res.writeHead(status, { 'Content-Type': 'application/json' });
    const details = reason === undefined ? {} : { details: [{ reason }] };
    res.end(JSON.stringify({ error: { code: status, message, status: 'INVALID_ARGUMENT', ...details } }));
  };
}

const cleanups: Array<() => Promise<void>> = [];

afterEach(async () => {
  for (const fn of cleanups.splice(0)) {
    await fn();
  }
});

async function failedTurn(apiKey: string, handler: GeminiHandler) {
  const h = await createTurnHarness({ handler, config: { apiKey, maxRetries: 0 } });
  cleanups.push(h.cleanup);
  const reply = await h.startPrompt('hi').result;
  return reply?.error as { code: number; message: string } | undefined;
}

describe('isWellFormedApiKey', () => {
  it('accepts one run of visible ASCII', () => {
    for (const key of [KEY, 'AIzaSy-a_b.c+d/e=f', 'x']) {
      expect(isWellFormedApiKey(key)).toBe(true);
    }
  });

  it.each([...MALFORMED, ['a NUL', `${HEAD}\0${TAIL}`], ['nothing in it', '']])('refuses a key with %s', (_what, key) => {
    expect(isWellFormedApiKey(key)).toBe(false);
  });
});

describe('a refusal of the key', () => {
  it('is found by any four characters of the key in a row', () => {
    expect(quotesApiKey(`Your api key: ****${KEY.slice(-4)} is invalid`, KEY)).toBe(true);
    expect(quotesApiKey(`Received key ${KEY.slice(0, 6)}...`, KEY)).toBe(true);
    expect(quotesApiKey('API key not valid.', KEY)).toBe(false);
    expect(quotesApiKey('bad key ab', 'ab')).toBe(true);
    expect(quotesApiKey('anything', '')).toBe(false);
  });

  it('stays an auth error when its text is left out', () => {
    const err = describeKeyRejection(
      new ModelHttpError(400, `API key not valid: ****${KEY.slice(-4)}`),
      KEY,
      DEFAULT_BASE_URL
    );
    expect(err.message).toBe(`Gemini API error (HTTP 400): ${REFUSED}`);
    expect(classifyGeminiError(err)).toMatchObject({ errorClass: 'auth', httpCode: 400, retryable: false });
  });

  it('keeps a text that quotes nothing of the key, with the status and reason', () => {
    const err = describeKeyRejection(
      new ModelHttpError(403, 'The caller does not have permission.', { status: 'PERMISSION_DENIED', reason: 'X' }),
      KEY,
      DEFAULT_BASE_URL
    );
    expect(err.message).toBe(`Gemini API error (HTTP 403): ${REFUSED} The API said: The caller does not have permission.`);
    expect(err).toMatchObject({ status: 403, errorStatus: 'PERMISSION_DENIED', reason: 'X' });
  });

  it('leaves out the text of any other base URL, whatever it holds', () => {
    const err = describeKeyRejection(
      new ModelHttpError(403, 'The caller does not have permission.', { status: 'PERMISSION_DENIED', reason: 'X' }),
      KEY,
      'https://proxy.example.com'
    );
    expect(err.message).toBe(`Gemini API error (HTTP 403): ${REFUSED}`);
    expect(err).toMatchObject({ status: 403, errorStatus: 'PERMISSION_DENIED', reason: 'X' });
  });

  it('leaves any other error as it is', () => {
    const err = new ModelHttpError(429, 'Quota exceeded.');
    expect(describeKeyRejection(err, KEY, DEFAULT_BASE_URL)).toBe(err);
  });
});

describe('a turn with a key that cannot be used', () => {
  it.each(MALFORMED)('is -32000 for a key with %s, and sends nothing', async (_what, key) => {
    let requests = 0;
    const error = await failedTurn(key, () => {
      requests += 1;
    });

    expect(error?.code).toBe(-32000);
    expect(error?.message).toContain('GEMINI_API_KEY / GOOGLE_API_KEY is malformed');
    expect(requests).toBe(0);
    expectKeyHidden(JSON.stringify(error));
  });

  it.each([
    ['401', refuse(401, `Invalid key ****${KEY.slice(-4)}`)],
    ['403', refuse(403, `Key ${KEY.slice(0, 8)}... has no access`)],
    ['API_KEY_INVALID', refuse(400, `API key ${KEY} not valid.`, 'API_KEY_INVALID')]
  ])('is -32000 for a %s that quotes the key, without quoting it', async (_what, handler) => {
    const error = await failedTurn(KEY, handler);

    expect(error?.code).toBe(-32000);
    expect(error?.message).toContain(REFUSED);
    expectKeyHidden(JSON.stringify(error));
  });
});

async function promptSpawned(send: (frame: Record<string, unknown>) => void, stdout: () => string): Promise<void> {
  send({ jsonrpc: '2.0', id: 1, method: 'session/new', params: { sessionId: 's', mcpServers: [] } });
  await waitFor(() => stdout().includes('"id":1'), 5000, 'session/new');
  send({ jsonrpc: '2.0', id: 2, method: 'session/prompt', params: { sessionId: 's', prompt: 'hi' } });
  await waitFor(() => stdout().includes('"id":2'), 10_000, 'session/prompt');
}

describe('the adapter binary with a key that cannot be used', () => {
  it('never sends a malformed key, and writes no part of it', async () => {
    const run = await runSpawnedAdapter({
      trace: true,
      env: { GEMINI_API_KEY: `${HEAD}\n${TAIL}` },
      reply: (res) => refuse(500, 'must not be called')(res),
      run: async ({ send, stdout }) => promptSpawned(send, stdout)
    });

    expect(run.messages.find((m) => m.id === 2)?.error).toMatchObject({ code: -32000 });
    expect(run.requests).toHaveLength(0);
    expect(run.countTokensRequests).toHaveLength(0);
    expect(run.stderr).toContain('[gemini-acp:WARN] GEMINI_API_KEY / GOOGLE_API_KEY is malformed');
    expectKeyHidden(`${run.stdout}\n${run.stderr}\n${JSON.stringify(run.spans)}`);
  }, 15_000);

  it('writes no part of a refused key that the API quotes back, from the tool check or the turn', async () => {
    const echo = refuse(400, `API key ****${KEY.slice(-4)} not valid.`, 'API_KEY_INVALID');
    const run = await runSpawnedAdapter({
      trace: true,
      env: { GEMINI_API_KEY: KEY },
      countTokens: (res) => echo(res),
      reply: (res) => echo(res),
      run: async ({ send, stdout }) => promptSpawned(send, stdout)
    });

    expect(run.messages.find((m) => m.id === 2)?.error).toMatchObject({
      code: -32000,
      message: `gemini: Gemini API error (HTTP 400): ${REFUSED}`
    });
    expect(run.stderr).toContain('Tool schema check returned auth error');
    expectKeyHidden(`${run.stdout}\n${run.stderr}\n${JSON.stringify(run.spans)}`);
  }, 15_000);
});

describe('a refusal from the default base URL', () => {
  it('still says why, from the tool check and the turn', async () => {
    vi.stubGlobal('fetch', async () =>
      new Response(JSON.stringify({ error: { message: 'Permission denied.' } }), { status: 403 })
    );
    cleanups.push(async () => {
      vi.unstubAllGlobals();
    });
    const call = { baseUrl: DEFAULT_BASE_URL, apiVersion: 'v1beta', model: 'gemini-3.8-flash', apiKey: KEY };
    const said = `Gemini API error (HTTP 403): ${REFUSED} The API said: Permission denied.`;

    expect(await countTokens({ ...call, declarations: [] })).toMatchObject({ kind: 'auth', message: said });
    await expect(
      streamGenerateContent({ ...call, request: { contents: [] }, requestTimeoutMs: 5000, firstEventTimeoutMs: 5000 })
    ).rejects.toThrow(said);
  });
});

describe('a refusal from another GEMINI_BASE_URL', () => {
  it.each([
    ['in the Gemini error shape', KEY, { error: { message: `bad key ***${KEY.slice(-3)}` } }],
    ['in a shape of its own', `"${KEY}"`, { detail: `bad key ****${`"${KEY}"`.slice(-4)}` }]
  ])('repeats nothing the server says %s', async (_what, apiKey, body) => {
    const deny = (res: http.ServerResponse) => {
      res.writeHead(401, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify(body));
    };
    const run = await runSpawnedAdapter({
      trace: true,
      env: { GEMINI_API_KEY: apiKey },
      countTokens: deny,
      reply: deny,
      run: async ({ send, stdout }) => promptSpawned(send, stdout)
    });

    expect(run.messages.find((m) => m.id === 2)?.error).toMatchObject({
      code: -32000,
      message: `gemini: Gemini API error (HTTP 401): ${REFUSED}`
    });
    expect(run.stderr).toContain('Tool schema check returned auth error');
    const written = `${run.stdout}\n${run.stderr}\n${JSON.stringify(run.spans)}`;
    expect(written).not.toContain(KEY.slice(-3));
    expect(written).not.toContain('bad key');
  }, 15_000);
});
