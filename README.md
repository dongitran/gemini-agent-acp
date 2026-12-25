# gemini-agent-acp

Native [Agent Client Protocol (ACP)](https://agentclientprotocol.org) adapter for the **Google Gemini Developer API (`v1beta`)** over line-delimited `stdio` JSON-RPC 2.0, with [Model Context Protocol (MCP)](https://modelcontextprotocol.io) tool execution over stdio and Streamable HTTP, cross-model signed thought-signature handoff, and fail-open OpenInference/OTLP telemetry.

Designed for headless agent harnesses (such as Solace Buzz `buzz-acp`) running Gemini 3 / 3.5 / 3.8 / 4 models in long multi-turn tool sessions and real-time voice/meeting channels.

## Requirements

- **Node.js `>=22`** (LTS 22, 24, 26; `.nvmrc` pins `24`)
- **Gemini API key**: `GEMINI_API_KEY` or `GOOGLE_API_KEY` (or in `/run/agent-secrets/env`)

## Quickstart

Run via npx or global install over ACP `stdio`:

```bash
GEMINI_API_KEY=your-key ACP_MCP_COMMAND=buzz-dev-mcp npx gemini-agent-acp
```

Print package version without reading secrets, telemetry, or MCP:

```bash
gemini-agent-acp --version
```

## Architecture & Key Capabilities

1. **Strict Stdio Isolation & Secret Hygiene (`src/index.ts`, `src/config.ts`, `src/telemetry.ts`)**:
   - `process.stdout` carries strictly valid ACP NDJSON frames; all diagnostics route to `process.stderr`.
   - `resolveApiKey` reads only `GEMINI_API_KEY` and `GOOGLE_API_KEY` (process environment first, then `/run/agent-secrets/env`), registers all key values for pre-truncation redaction (`AQ.` + `AIza` patterns plus literal matches), and deletes Gemini key variables from `process.env` before spawning MCP subprocesses or initializing exporters.
   - `GEMINI_BASE_URL` accepts only `https://` URLs (anywhere) or plain `http://` to loopback hosts (`localhost`, `127.0.0.1`, `[::1]`); invalid URLs refuse model calls before sending credentials.
   - Child MCP processes inherit filtered environment variables: model provider keys and administrative/secret variables (`GEMINI_*`, `GOOGLE_*`, `DEEPSEEK_*`, `OPENAI_*`, `ANTHROPIC_*`, `*ADMIN*`, `*NSEC*`, `IDENTITY__*`, `*_SECRET`) are stripped while preserved Buzz/GitLab tokens (`BUZZ_PRIVATE_KEY`, `BUZZ_AUTH_TAG`, `GITLAB_TOKEN`, `USER_TOKEN`, `AUTH_TAG`, `CLIENT_AUTH_KEY`) remain available to MCP tools.

2. **Gemini Developer API Streaming & Thinking Continuity (`src/gemini/sse.ts`, `src/gemini/route.ts`, `src/turn/model-call.ts`)**:
   - Streams `POST /{apiVersion}/models/{model}:streamGenerateContent?alt=sse` with `x-goog-api-key` header (never in query parameters).
   - Preserves `thoughtSignature` across `functionCall`, `thought`, and `text` parts in native Gemini turn history so signed multi-step turns and cross-model failovers (`gemini-3.8-flash` <-> `gemini-4-hydrogen`) replay cleanly.
   - Dynamically memorizes unsupported `thinkingLevel` rejections per model and retries cleanly once without burning `GEMINI_MAX_RETRIES`.
   - Handles transient `429` / `503` / network stalls (`GEMINI_FIRST_EVENT_TIMEOUT_MS`), routes to `GEMINI_FALLBACK_MODEL` on cooldown, recovers cleanly from `MALFORMED_FUNCTION_CALL`, `PUP_LIMITED_DISABLED`, `MAX_TOKENS`, and blocked prompt/safety responses, and honors session steering (`_session/steering`) and cooperative cancellation (`session/cancel`) with atomic rollback.

3. **MCP Tool Safety & Schema Bisection (`src/mcp-client.ts`, `src/session-mcp.ts`)**:
   - Normalizes Draft-04 boolean `exclusiveMinimum` / `exclusiveMaximum` and strips dangling `required` entries absent from `properties` into valid Gemini `functionDeclarations`.
   - Validates tool batches via free `:countTokens` at startup and isolates/drops any single broken declaration via binary bisection so one malformed schema cannot break all turns.
   - Orders `meeting_speak` calls before lookup tools (`ACP_LOOKUP_TOOLS`) in parallel tool batches so spoken replies fire cleanly alongside searches.

4. **Fail-Open OpenInference Telemetry & OTLP Metrics (`src/telemetry.ts`, `src/metrics.ts`)**:
   - Emits OpenInference LLM spans when `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` (or `OTEL_EXPORTER_OTLP_ENDPOINT`) is configured, with opt-in redacted prompt/response and tool-schema/output capture (`OTEL_CAPTURE_*`).
   - Emits cumulative OTLP counters and duration histograms (`gemini_runs_total`, `gemini_run_duration_seconds`, `gemini_tokens_total`, `gemini_tools_dropped_total`) when `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` is configured.

---

## Configuration Reference

### Gemini API & Model Selection

| Variable | Default | Notes |
|---|---|---|
| `GEMINI_API_KEY` | — | Primary Gemini API key (env takes precedence over `/run/agent-secrets/env`). White space around a key is ignored; a key with anything but visible ASCII inside is malformed: no call is sent with it, and the failed turn says so. |
| `GOOGLE_API_KEY` | — | Fallback Gemini API key name; both key vars are purged from `process.env` at startup. |
| `GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com` | Must be `https://`, or `http://` to loopback (`localhost`, `127.0.0.1`, `[::1]`). |
| `GEMINI_API_VERSION` | `v1beta` | Gemini API path version segment. |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Initial model id (`models/` prefix is stripped if present). |
| `GEMINI_FALLBACK_MODEL` | unset | Optional failover model on `429`/`5xx`/first-event stall (ignored if equal to primary). |
| `GEMINI_AVAILABLE_MODELS` | `gemini-4-hydrogen,gemini-3.8-flash,gemini-3.5-flash-lite` | Comma-separated model catalog advertised in `session/new` (`primary` and `fallback` are always included). |
| `GEMINI_TEMPERATURE` | unset (not sent) | Finite float in `[0, 2]`, sent only when set. Google [has deprecated](https://aistudio.google.com/docs/troubleshooting) `temperature`: newer models ignore it, and future models may reject it with `400`. |
| `GEMINI_THINKING_LEVEL` | unset (model default) | `MINIMAL`, `LOW`, `MEDIUM`, `HIGH`, or `XHIGH` (other values are ignored with a warning). |
| `GEMINI_FALLBACK_THINKING_LEVEL` | unset (model default) | Thinking level applied when failing over to `GEMINI_FALLBACK_MODEL`. |
| `GEMINI_THINKING_BUDGET` | unset | Integer `>= -1` (`0` disables on supported Gemini 2.5 models; ignored when `GEMINI_THINKING_LEVEL` is set). |
| `GEMINI_INCLUDE_THOUGHTS` | `false` | `true` \| `false`; streams `agent_thought_chunk` updates to the ACP client when returned by the API. |
| `GEMINI_SAFETY_THRESHOLD` | unset | Optional uniform safety threshold applied across the 5 standard harm categories. |
| `GEMINI_STORE` | unset | Optional boolean (`true` \| `false`) passed through to request config when specified. |
| `GEMINI_ACCOUNT` | `""` | Non-secret account label attached to run metrics. |

### Turn Loop, Timeouts, History & MCP

| Variable | Default | Notes |
|---|---|---|
| `ACP_MCP_COMMAND` / `BUZZ_ACP_MCP_COMMAND` | `buzz-dev-mcp` | Stdio MCP server executable (`ACP_MCP_COMMAND` takes precedence). |
| `ACP_MCP_ARGS` | `[]` | JSON string array or whitespace-separated arguments passed to the MCP server. |
| `MCP_TOOL_TIMEOUT_MS` | `60000` | Per-tool execution timeout (`ms`); `0` / non-positive falls back with warning. Also bounds connecting to and listing an HTTP server from `session/new`, up to 30 s. |
| `ACP_SYSTEM_PROMPT_FILE` / `BUZZ_ACP_SYSTEM_PROMPT_FILE` | `./system-prompt.md` | Fallback system prompt file loaded only when `session/new` omits `systemPrompt` or uses `{ mode: "append" }`. |
| `ACP_MAX_ITERATIONS` / `BUZZ_MAX_ITERATIONS` | `15` (`25` for coder/builder) | Max model iterations per turn (`AGENT_ROLE=coder` or `builder`, or model id containing `coder`, defaults to `25`). |
| `ACP_WRAPUP_ITERATIONS` | `2` | Bounded `0..5` wrap-up iterations when hitting iteration limit or circuit breaker (tools stay available except previously failed calls refused by the breaker). |
| `ACP_REPLY_NUDGES` | `1` | Bounded `0..3` nudges when a Buzz turn ends with non-empty plain text and nothing posted: a `buzz-acp` turn (its prompt names an `Event ID:`) with no published event id, or a [Buzz 1.x](#mcp-servers-from-sessionnew) mention or DM with nothing sent (at most one nudge there). |
| `ACP_LOOKUP_TOOLS` | `knowledge_search,knowledge_show,knowledge_evidence` | Comma-separated tool names ordered after `meeting_speak` in parallel batches. |
| `GEMINI_REQUEST_TIMEOUT_MS` | `90000` | Per-HTTP attempt stall/request timeout (`ms`). |
| `GEMINI_FIRST_EVENT_TIMEOUT_MS` | `300000` | Maximum wait (`ms`) for first meaningful SSE event (guards against silent queue holds). |
| `GEMINI_MAX_RETRIES` | `2` | Bounded `0..5` transient retry count before failover / failure. |
| `GEMINI_MAX_HISTORY_TURNS` | unset (unbounded) | Optional integer `>= 2`; when set, trims oldest conversation units while preserving user/call/response pairs. |

### Observability (OpenInference & OTLP)

| Variable | Default | Notes |
|---|---|---|
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` / `OTEL_EXPORTER_OTLP_ENDPOINT` | unset | Enables OTLP/HTTP trace export (`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` wins). |
| `OTEL_SERVICE_NAME` | `gemini-agent` | Service name resource attribute on spans. |
| `PHOENIX_PROJECT_NAME` | `default` | OpenInference `openinference.project.name` resource attribute. |
| `PHOENIX_API_KEY` | unset | Sent as `Authorization: Bearer <token>` on trace exports and registered for log/trace redaction. |
| `AGENT_ID` / `AGENT_COMMUNITY` | `""` | Resource/metric labels identifying agent and community. |
| `OTEL_CAPTURE_LLM_MESSAGES` | `false` | Opt-in redacted input/output message attributes on LLM spans. |
| `OTEL_CAPTURE_LLM_TOOL_SCHEMAS` | `false` | Opt-in tool declaration attributes (effective only when `OTEL_CAPTURE_LLM_MESSAGES=true`). |
| `OTEL_CAPTURE_TOOL_OUTPUT` | `false` | `true`, `false`, or comma-separated glob tool-name filter (e.g. `meeting_*,thread_read`). |
| `OTEL_LLM_MESSAGE_MAX_CHARS` | `65536` | Per-message character cap (`>= 64`). |
| `OTEL_LLM_MESSAGES_MAX` | `400` | Max captured messages per span (`>= 3`). |
| `OTEL_LLM_MESSAGES_MAX_TOTAL_CHARS` | `524288` | Aggregate message character cap per span. |
| `OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT` / `OTEL_ATTRIBUTE_COUNT_LIMIT` | `4096` (when capturing) | Span attribute count limit. |
| `OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT` / `OTEL_ATTRIBUTE_VALUE_LENGTH_LIMIT` | `max(8192, msg_cap)` | Span attribute value truncation limit. |
| `OTEL_EXPORTER_OTLP_TRACES_TIMEOUT` / `OTEL_EXPORTER_OTLP_TIMEOUT` | `10000` (capture) / `1500` (default) | OTLP trace export timeout (`ms`). |
| `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` | unset | Enables OTLP/HTTP cumulative metrics export. |
| `OTEL_EXPORTER_OTLP_METRICS_TIMEOUT` | `5000` | OTLP metrics exporter HTTP timeout (`ms`). |
| `OTEL_METRIC_EXPORT_INTERVAL` | `15000` | Periodic metric reader collection interval (`ms`). |
| `OTEL_METRIC_EXPORT_TIMEOUT` | `5000` | Periodic metric reader export timeout (`ms`, clamped to interval). |

---

## ACP Protocol Contract

Line-delimited JSON-RPC 2.0 over `stdin` / `stdout`:

- **`initialize`**: Negotiates `protocolVersion` (`2` when client sends `protocolVersion: 2` with `clientInfo` object, otherwise `1`), advertises `agentCapabilities` (`loadSession: false`, `mcpCapabilities: { http: true }`, `sessionCapabilities: { close: {}, delete: {} }`) and `_meta.steering.supported: true`.
- **`session/new`**: Accepts `mcpServers` (see [below](#mcp-servers-from-sessionnew)). Resolves `systemInstruction` from string or structured `{ mode: 'override' | 'append', content }` (or `_meta.systemPrompt: { append }`) without duplicating `./system-prompt.md` on `override` or plain string. Returns `sessionId`, `models`, and v2 `configOptions` (`model`, `thinking_level`).
- **`session/set_model`** / **`session/set_config_option`**: Switches active `model` or `thinking_level` (`MINIMAL`..`XHIGH`, or `default`) between turns (rejected with `-32600` while a turn is active).
- **`session/prompt`**: Runs the turn loop, streaming `session/update` notifications (`agent_thought_chunk`, `agent_message_chunk`, `tool_call`, `tool_call_update`, `usage_update`) and returning `{ stopReason, sessionId, usage }`. A failed turn is answered with a JSON-RPC error: `-32000` (ACP's "authentication required", on which Buzz 1.x asks to sign in) only when the API key is missing, malformed or rejected, `-32603` otherwise. The error of a rejected key holds no part of it, and repeats what the server said only with the default `GEMINI_BASE_URL`. A second prompt while the session has a turn running is `-32600`.
- **`session/cancel`**: Aborts the active request/tool execution and restores transactional conversation history.
- **`_session/steering`**: Queues mid-turn operator guidance into the running turn (`{ outcome: 'injected' }` or `{ outcome: 'promptRequired', reason }`).
- **`session/close`** / **`session/delete`**: Cancels any in-flight prompt, disconnects the session's HTTP MCP servers and deletes session state cleanly.

### MCP servers from `session/new`

- `http` entries (`{ "type": "http", "name", "url", "headers": [{ "name", "value" }] }`) are connected over Streamable HTTP for that session. Their tools are offered to the model together with those of `ACP_MCP_COMMAND`. Buzz 1.x hands its tools to agents this way.
- Other entries (stdio, SSE) are not connected; only their names are logged. Stdio tools come from `ACP_MCP_COMMAND` (under `buzz-acp`, `BUZZ_ACP_MCP_COMMAND`).
- Buzz 1.x posts none of the agent's text. A turn of it that delivers a mention or DM (`<mention>` and `<buzz-event>` in the prompt) and ends with text only, with no successful `send`, `reply_in_subthread` or `edit` of the `buzz` server, is asked once to post it, or to stop if the message needs no reply; a `react` is no post. The turns of wakes, watches and timers are never asked, nor is one Buzz gives again after an interruption, which may have posted already. A model failure after a post is still answered as an error.
- A tool name that two HTTP servers share is offered as `<server>__<tool>`. An HTTP server's tool hides an `ACP_MCP_COMMAND` tool of the same name.
- `session/new` does not wait for the servers. A server that cannot be used does not fail the session: each turn tries it again and, while it fails, reports `MCP server "<name>" is unavailable` with a reason (HTTP status, connection error or timeout).
- URLs, header values and tokens are not written to logs or traces. An error carries only an HTTP status, a system error code, a timeout or the server's JSON-RPC message, with any of them (8 characters or more) replaced by `[REDACTED]`.
- What a server sends for the model (tool descriptions, schemas, results) loses only its credentials and its own URL (a URL that is just an origin stays). A credential is a header or query value whose name ends in a word such as `Authorization`, `Key`, `Token`, `Secret` or `Password`, or a header value sent as `Bearer` or `Basic`. Tool names, other header values and links under the URL are left as they are.

## License

MIT — see [LICENSE](LICENSE).
