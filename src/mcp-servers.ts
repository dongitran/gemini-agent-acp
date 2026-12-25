/**
 * mcp-servers.ts — Pure parsing of `session/new` `mcpServers`: the HTTP servers to connect, the HTTP
 * entries that cannot be used, and the entries of other transports; plus the redaction of a server's
 * URL and credentials. No URL or header value ever appears in a name or reason returned here.
 */

export interface HttpMcpServer {
  name: string;
  url: URL;
  headers: Array<[string, string]>;
  /** The URL as written and as sent. */
  urls: string[];
  /** Values of auth, key and token headers and query parameters: hidden wherever they turn up. */
  credentials: string[];
  /** Never in an error message or a log line: the URL, the credentials and every header value. */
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
const MAX_NAME_LENGTH = 64;
/**
 * The last word of a header or query parameter name that holds a credential: `X-API-Key`,
 * `access_token`, `authtoken`.
 */
const CREDENTIAL_WORD =
  /^(?:auth|authorization|bearer|jwt|key|pass|pat|pwd|sig|(?:access|api|app|auth|private|secret)key|\w*(?:cookie|credentials?|passwd|password|secret|signature|token))$/;
/** A value sent with an auth scheme is a credential whatever its header is called. */
const SCHEME_VALUE = /^(?:apikey|basic|bearer|digest|token)\s+\S{8,}$/i;
/** After a URL: what would make it the start of a longer link rather than the URL itself. */
const URL_CONTINUES = String.raw`(?![\w~%-]|[./:][\w~%-])`;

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

/**
 * Redacts what a server sends for the model to read: its credentials, and its URL where that stands
 * alone. A longer link under the URL is another page and a bare origin has nothing secret, so both
 * stay, as does every other header value.
 */
export function scrubReply(text: string, server: Pick<HttpMcpServer, 'url' | 'urls' | 'credentials'>): string {
  const isBareOrigin = server.url.pathname === '/' && server.url.search === '';
  let out = text;
  for (const url of isBareOrigin ? [] : server.urls) {
    const literal = url.replaceAll(/[.*+?^${}()|[\]\\]/g, String.raw`\$&`);
    out = out.replaceAll(new RegExp(`${literal}${URL_CONTINUES}`, 'g'), '[REDACTED]');
  }
  return scrubText(out, server.credentials);
}

/** Applies `scrub` to every string of parsed JSON, keys included. */
export function scrubValue<T>(value: T, scrub: (text: string) => string): T {
  if (typeof value === 'string') {
    return scrub(value) as T;
  }
  if (Array.isArray(value)) {
    return value.map((entry: unknown) => scrubValue(entry, scrub)) as T;
  }
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value).map(([key, entry]) => [scrub(key), scrubValue(entry, scrub)])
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

/** Whether `X-API-Key`, `access_token` or `apiKey`, as opposed to `X-Auth-Mode` or `X-Author`. */
function namesCredential(name: string): boolean {
  const words = name
    .replaceAll(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replaceAll(/([A-Z]+)([A-Z][a-z])/g, '$1 $2')
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    // A trailing version or hash size (`-v2`, `-256`) does not change what a header holds.
    .filter((word) => !/^v?\d*$/.test(word));
  return CREDENTIAL_WORD.test(words.at(-1) ?? '');
}

/** The distinct values long enough to redact, longest first so none leaves part of another behind. */
function redactable(values: string[]): string[] {
  const distinct = new Set(values.filter((value) => value.length >= MIN_SECRET_LENGTH));
  return [...distinct].sort((a, b) => b.length - a.length);
}

function redactionsOf(
  rawUrl: string,
  url: URL,
  headers: Array<[string, string]>
): Pick<HttpMcpServer, 'urls' | 'credentials' | 'secrets'> {
  const credentials: string[] = [];
  for (const [name, value] of url.searchParams) {
    if (namesCredential(name)) {
      credentials.push(value);
    }
  }
  const headerValues: string[] = [];
  for (const [name, value] of headers) {
    const trimmed = value.trim();
    // `Bearer <token>`: the token may be echoed without its scheme.
    const forms = [trimmed, trimmed.slice(trimmed.indexOf(' ') + 1).trim()];
    headerValues.push(...forms);
    if (namesCredential(name) || SCHEME_VALUE.test(trimmed)) {
      credentials.push(...forms);
    }
  }
  const urls = redactable([rawUrl, url.href]);
  return {
    urls,
    credentials: redactable(credentials),
    secrets: redactable([...urls, ...headerValues, ...credentials])
  };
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
    const redactions = redactionsOf(record.url as string, url, headers);
    const shownName = scrubText(name, [...redactions.urls, ...redactions.credentials]);
    request.http.push({ name: shownName, url, headers, ...redactions });
  }

  return request;
}
