import http from 'node:http';
import type { AddressInfo } from 'node:net';
import zlib from 'node:zlib';

export interface DecodedSpan {
  name: string;
  spanId: string;
  parentSpanId: string;
  attributes: Record<string, string | number | boolean | undefined>;
  droppedAttributesCount: number;
  status: { code: number; message: string };
}

function readVarint(buf: Buffer, start: number): [bigint, number] {
  let result = 0n;
  let shift = 0n;
  let pos = start;
  for (;;) {
    const byte = buf[pos] ?? 0;
    pos += 1;
    result |= BigInt(byte & 0x7f) << shift;
    if ((byte & 0x80) === 0) {
      return [result, pos];
    }
    shift += 7n;
  }
}

interface ProtoField {
  no: number;
  value: Buffer | bigint;
}

function fields(buf: Buffer): ProtoField[] {
  const out: ProtoField[] = [];
  let pos = 0;
  while (pos < buf.length) {
    const [key, nextPos] = readVarint(buf, pos);
    pos = nextPos;
    const no = Number(key >> 3n);
    const wireType = Number(key & 7n);
    let value: Buffer | bigint;
    if (wireType === 0) {
      [value, pos] = readVarint(buf, pos);
    } else if (wireType === 1) {
      value = buf.subarray(pos, pos + 8);
      pos += 8;
    } else if (wireType === 2) {
      let length: bigint;
      [length, pos] = readVarint(buf, pos);
      value = buf.subarray(pos, pos + Number(length));
      pos += Number(length);
    } else if (wireType === 5) {
      value = buf.subarray(pos, pos + 4);
      pos += 4;
    } else {
      throw new Error(`unsupported protobuf wire type ${wireType.toString()}`);
    }
    out.push({ no, value });
  }
  return out;
}

function anyValue(buf: Buffer): string | number | boolean | undefined {
  for (const { no, value } of fields(buf)) {
    if (no === 1 && Buffer.isBuffer(value)) {
      return value.toString('utf8');
    }
    if (no === 2 && typeof value === 'bigint') {
      return value !== 0n;
    }
    if (no === 3 && typeof value === 'bigint') {
      return Number(BigInt.asIntN(64, value));
    }
    if (no === 4 && Buffer.isBuffer(value)) {
      return value.readDoubleLE(0);
    }
  }
  return undefined;
}

function decodeSpan(buf: Buffer): DecodedSpan {
  const span: DecodedSpan = {
    name: '',
    spanId: '',
    parentSpanId: '',
    attributes: {},
    droppedAttributesCount: 0,
    status: { code: 0, message: '' }
  };
  for (const { no, value } of fields(buf)) {
    if (no === 2 && Buffer.isBuffer(value)) {
      span.spanId = value.toString('hex');
    } else if (no === 4 && Buffer.isBuffer(value)) {
      span.parentSpanId = value.toString('hex');
    } else if (no === 5 && Buffer.isBuffer(value)) {
      span.name = value.toString('utf8');
    } else if (no === 9 && Buffer.isBuffer(value)) {
      let key = '';
      let attr: string | number | boolean | undefined;
      for (const kv of fields(value)) {
        if (kv.no === 1 && Buffer.isBuffer(kv.value)) {
          key = kv.value.toString('utf8');
        } else if (kv.no === 2 && Buffer.isBuffer(kv.value)) {
          attr = anyValue(kv.value);
        }
      }
      span.attributes[key] = attr;
    } else if (no === 10 && typeof value === 'bigint') {
      span.droppedAttributesCount = Number(value);
    } else if (no === 15 && Buffer.isBuffer(value)) {
      for (const s of fields(value)) {
        if (s.no === 2 && Buffer.isBuffer(s.value)) {
          span.status.message = s.value.toString('utf8');
        } else if (s.no === 3 && typeof s.value === 'bigint') {
          span.status.code = Number(s.value);
        }
      }
    }
  }
  return span;
}

export function decodeTraceRequest(buf: Buffer): DecodedSpan[] {
  const spans: DecodedSpan[] = [];
  for (const resourceSpans of fields(buf)) {
    if (resourceSpans.no !== 1 || !Buffer.isBuffer(resourceSpans.value)) {
      continue;
    }
    for (const scopeSpans of fields(resourceSpans.value)) {
      if (scopeSpans.no !== 2 || !Buffer.isBuffer(scopeSpans.value)) {
        continue;
      }
      for (const span of fields(scopeSpans.value)) {
        if (span.no === 2 && Buffer.isBuffer(span.value)) {
          spans.push(decodeSpan(span.value));
        }
      }
    }
  }
  return spans;
}

export async function startCollector(): Promise<{
  url: string;
  spans: DecodedSpan[];
  requests: Array<{ url: string | undefined; bytes: number }>;
  close: () => Promise<void>;
}> {
  const spans: DecodedSpan[] = [];
  const requests: Array<{ url: string | undefined; bytes: number }> = [];
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (chunk: Buffer) => chunks.push(chunk));
    req.on('end', () => {
      let body = Buffer.concat(chunks);
      if (req.headers['content-encoding'] === 'gzip') {
        body = zlib.gunzipSync(body);
      }
      requests.push({ url: req.url, bytes: body.length });
      spans.push(...decodeTraceRequest(body));
      res.writeHead(200, { 'Content-Type': 'application/x-protobuf' });
      res.end();
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${addr.port.toString()}/v1/traces`,
    spans,
    requests,
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      })
  };
}
