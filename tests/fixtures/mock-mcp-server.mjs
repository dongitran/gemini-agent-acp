#!/usr/bin/env node
/**
 * Stdio MCP test server mimicking meeting gate & thread tools.
 * Supports:
 *   MOCK_MCP_EXTRA_TOOLS=meeting_join,shell
 *   MOCK_MCP_TOOLS_JSON=<json array of tool defs>
 *   MOCK_MCP_SLOW_TOOLS=<name>:<ms>,...
 *   MOCK_MCP_FAILING_TOOLS=<name>,...
 *   MOCK_MCP_SLOW_LIST=<ms>
 *   MOCK_MCP_CALL_LOG=<file>
 *   MOCK_MCP_CANCEL_LOG=<file>
 *   MOCK_MCP_LIST_LOG=<file>
 *   MOCK_MCP_CLIENT_LOG=<file>
 */
import { appendFileSync, writeFileSync } from 'node:fs';
import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import { CallToolRequestSchema, ListToolsRequestSchema } from '@modelcontextprotocol/sdk/types.js';

const OUTPUTS = {
  meeting_wait: '{"event":"addressed","addressed":[{"text":"Chao cau nho!","speaker":"Elio"}]}',
  thread_read: 'Thread: Elio: Chao cau nho!',
  reply: 'posted (14 characters) · event_id 40738780fa35899d341c45daeda99e609aff92c6d3cb44c54e06e7290e7bb38b',
  error_word_ok: 'No real failure: this text contains the word error on purpose.'
};

const ok = (text) => ({ content: [{ type: 'text', text }] });
const failed = (text) => ({ isError: true, content: [{ type: 'text', text }] });

const EXTRA_TOOLS = {
  meeting_join: () =>
    failed('MCP error 400: Streamable HTTP error: Error POSTing to endpoint: Bad Request: No valid session ID provided'),
  shell: (args) =>
    String(args?.command ?? '').startsWith('buzz messages send')
      ? ok('{"accepted":true,"event_id":"9f3c1b7a2e4d6f8091a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f708"}')
      : failed('Tool execution timed out after 60000ms')
};

const EXTRA = (process.env.MOCK_MCP_EXTRA_TOOLS ?? '')
  .split(',')
  .map((name) => name.trim())
  .filter((name) => name in EXTRA_TOOLS);

const SLOW = Object.fromEntries(
  (process.env.MOCK_MCP_SLOW_TOOLS ?? '')
    .split(',')
    .map((entry) => entry.trim().split(':'))
    .filter(([name, ms]) => name && Number(ms) > 0)
    .map(([name, ms]) => [name, Number(ms)])
);

const FAILING = new Set(
  (process.env.MOCK_MCP_FAILING_TOOLS ?? '')
    .split(',')
    .map((name) => name.trim())
    .filter(Boolean)
);

const SHARED_ERROR = 'Tool execution error: MCP error -32001: Request timed out';
const CALL_LOG = process.env.MOCK_MCP_CALL_LOG;
const CANCEL_LOG = process.env.MOCK_MCP_CANCEL_LOG;

function hold(ms, signal) {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener(
      'abort',
      () => {
        clearTimeout(timer);
        resolve();
      },
      { once: true }
    );
  });
}

const server = new Server({ name: 'mock-meeting-mcp', version: '1.0.0' }, { capabilities: { tools: {} } });

server.oninitialized = () => {
  if (process.env.MOCK_MCP_ENV_LOG) {
    writeFileSync(process.env.MOCK_MCP_ENV_LOG, JSON.stringify(Object.keys(process.env).sort()));
  }
  if (process.env.MOCK_MCP_CLIENT_LOG) {
    const client = server.getClientVersion();
    appendFileSync(process.env.MOCK_MCP_CLIENT_LOG, `${client?.name} ${client?.version}\n`);
  }
};

server.setRequestHandler(ListToolsRequestSchema, async () => {
  if (process.env.MOCK_MCP_LIST_LOG) {
    appendFileSync(process.env.MOCK_MCP_LIST_LOG, 'tools/list\n');
  }
  const slowList = Number(process.env.MOCK_MCP_SLOW_LIST);
  if (slowList > 0) {
    await new Promise((resolve) => setTimeout(resolve, slowList));
  }
  if (process.env.MOCK_MCP_TOOLS_JSON) {
    return { tools: JSON.parse(process.env.MOCK_MCP_TOOLS_JSON) };
  }
  return {
    tools: [...Object.keys(OUTPUTS), ...EXTRA].map((name) => ({
      name,
      description: `Mock ${name}`,
      inputSchema: { type: 'object', properties: {} }
    }))
  };
});

server.setRequestHandler(CallToolRequestSchema, async (request, extra) => {
  const { name, arguments: args } = request.params;
  if (CALL_LOG) {
    appendFileSync(CALL_LOG, `${name}\n`);
  }
  if (CANCEL_LOG) {
    extra.signal.addEventListener('abort', () => appendFileSync(CANCEL_LOG, `${name}\n`), { once: true });
  }
  if (SLOW[name]) {
    await hold(SLOW[name], extra.signal);
  }
  if (FAILING.has(name)) {
    return failed(SHARED_ERROR);
  }
  if (EXTRA.includes(name)) {
    return EXTRA_TOOLS[name](args);
  }
  const text = OUTPUTS[name];
  if (text === undefined) {
    return failed(`unknown tool ${name}`);
  }
  return ok(text);
});

await server.connect(new StdioServerTransport());
