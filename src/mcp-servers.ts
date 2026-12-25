/**
 * mcp-servers.ts — Pure parsing of `session/new` `mcpServers`: the HTTP servers to connect, the HTTP
 * entries that cannot be used, and the entries of other transports. No URL or header value ever
 * appears in a name or reason returned here.
 */

export interface HttpMcpServer {
  name: string;
  url: URL;
  headers: Array<[string, string]>;
  /** The server's address and credentials: never to reach a log, a trace or the model. */
  secrets: string[];
}

export interface UnavailableMcpServer {
  name: string;
  reason: string;
}

export interface McpServersRequest {
  http: HttpMcpServer[];
  /** HTTP entries that cannot be used, reported like a server that does not answer. */
  invalid: UnavailableMcpServer[];
  /** Names of entries of another transport (stdio, sse), which are not connected. */
  skipped: string[];
}

/** Headers the MCP transport sets itself; a client's copy would fight it. */
const TRANSPORT_HEADERS = new Set([
  'accept',
  'connection',
  'content-length',
  'content-type',
  'host',
  'last-event-id',
  'mcp-protocol-version',
  'mcp-session-id',
  'transfer-encoding'
]);

const MIN_SECRET_LENGTH = 8;
const SECRET_PARAMETER = /key|token|secret|auth|pass|sig|code/i;
const MAX_NAME_LENGTH = 64;

/** One line of at most `maxLength` characters, safe to put in a log line or a notice. */
export function oneLine(text: string, maxLength: number): string {
  return text.replaceAll(/[\p{Cc}\u2028\u2029]+/gu, ' ').slice(0, maxLength);
}

/** Replaces every occurrence of a server's address or credentials in `text`. */
export function scrubText(text: string, secrets: readonly string[]): string {
  let out = text;
  for (const secret of secrets) {
    out = out.replaceAll(secret, '[REDACTED]');
  }
  return out;
}

/** `scrubText` over every string value of parsed JSON. */
export function scrubValue<T>(value: T, secrets: readonly string[]): T {
  if (typeof value === 'string') {
    return scrubText(value, secrets) as T;
  }
  if (Array.isArray(value)) {
    return value.map((entry: unknown) => scrubValue(entry, secrets)) as T;
  }
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value).map(([key, entry]) => [key, scrubValue(entry, secrets)])
    ) as T;
  }
  return value;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parseHeaders(value: unknown): Array<[string, string]> | null {
  if (value === undefined || value === null) {
    return [];
  }
  if (!Array.isArray(value)) {
    return null;
  }
  const headers: Array<[string, string]> = [];
  for (const entry of value) {
    if (!isRecord(entry) || typeof entry.name !== 'string' || typeof entry.value !== 'string') {
      return null;
    }
    if (TRANSPORT_HEADERS.has(entry.name.toLowerCase())) {
      continue;
    }
    try {
      // fetch quotes an invalid value in its error, so it is rejected here instead.
      new Headers([[entry.name, entry.value]]);
    } catch {
      return null;
    }
    headers.push([entry.name, entry.value]);
  }
  return headers;
}

function parseUrl(value: unknown): URL | null {
  if (typeof value !== 'string') {
    return null;
  }
  try {
    const url = new URL(value);
    const isHttp = url.protocol === 'http:' || url.protocol === 'https:';
    // fetch refuses credentials in a URL and quotes the whole URL when it does.
    return isHttp && url.username === '' && url.password === '' ? url : null;
  } catch {
    return null;
  }
}

function secretsOf(rawUrl: string, url: URL, headers: Array<[string, string]>): string[] {
  const candidates = [rawUrl, url.href];
  for (const [name, value] of url.searchParams) {
    // Other query values (a project or workspace name) are ordinary words in tool results.
    if (SECRET_PARAMETER.test(name)) {
      candidates.push(value);
    }
  }
  for (const [, value] of headers) {
    const trimmed = value.trim();
    // `Bearer <token>`: the token may be echoed without its scheme.
    candidates.push(trimmed, trimmed.slice(trimmed.indexOf(' ') + 1).trim());
  }
  const secrets = new Set(candidates.filter((candidate) => candidate.length >= MIN_SECRET_LENGTH));
  // Longest first, so a secret inside another one does not leave the rest behind.
  return [...secrets].sort((a, b) => b.length - a.length);
}

/** Sorts the entries of `session/new` `mcpServers` by what the adapter can do with them. */
export function parseMcpServers(entries: readonly unknown[]): McpServersRequest {
  const request: McpServersRequest = { http: [], invalid: [], skipped: [] };

  for (const entry of entries) {
    const record = isRecord(entry) ? entry : {};
    const name =
      typeof record.name === 'string' && record.name.trim() !== '' ? oneLine(record.name, MAX_NAME_LENGTH) : 'unnamed';

    if (record.type !== 'http') {
      request.skipped.push(name);
      continue;
    }
    const url = parseUrl(record.url);
    const headers = parseHeaders(record.headers);
    if (url === null || headers === null) {
      const reason = url === null ? 'invalid URL' : 'invalid headers';
      request.invalid.push({ name, reason });
      continue;
    }
    const secrets = secretsOf(record.url as string, url, headers);
    request.http.push({ name: scrubText(name, secrets), url, headers, secrets });
  }

  return request;
}
