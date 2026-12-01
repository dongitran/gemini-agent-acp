import { describe, expect, it } from 'vitest';
import { DEFAULT_BASE_URL, resolveBaseUrl } from '../src/config.js';

const resolve = (value: string) => resolveBaseUrl({ GEMINI_BASE_URL: value });

describe('GEMINI_BASE_URL transport safety [M6]', () => {
  it('unset, empty or blank defaults to Google Gemini API', () => {
    expect(DEFAULT_BASE_URL).toBe('https://generativelanguage.googleapis.com');
    for (const env of [{}, { GEMINI_BASE_URL: '' }, { GEMINI_BASE_URL: '   ' }]) {
      expect(resolveBaseUrl(env)).toEqual({
        baseUrl: 'https://generativelanguage.googleapis.com',
        warnings: [],
      });
    }
  });

  it('accepts https URLs trimmed and stripped of trailing slashes', () => {
    expect(resolve(' https://proxy.example.com/v1// ')).toEqual({
      baseUrl: 'https://proxy.example.com/v1',
      warnings: [],
    });
    expect(resolve('https://10.0.0.5:8443')).toEqual({
      baseUrl: 'https://10.0.0.5:8443',
      warnings: [],
    });
  });

  it('allows http only to loopback: localhost, 127.0.0.0/8, [::1]', () => {
    for (const value of [
      'http://localhost:8080',
      'http://LOCALHOST:3000/v1',
      'http://127.0.0.1:4000',
      'http://127.9.8.7',
      'http://127.1:8080',
      'http://2130706433/v1',
      'http://[::1]:8080',
      'http://[0:0:0:0:0:0:0:1]/v1',
    ]) {
      expect(resolve(value), value).toEqual({ baseUrl: value, warnings: [] });
    }
  });

  it('refuses plain http to any non-loopback host', () => {
    for (const value of [
      'http://generativelanguage.googleapis.com',
      'http://10.0.0.5:4000/v1',
      'http://192.168.1.10',
      'http://localhost.example.com',
      'http://127.0.0.1.nip.io',
      'http://0.0.0.0:8080',
      'http://[::ffff:127.0.0.1]',
      'http://[fe80::1]',
    ]) {
      const res = resolve(value);
      expect(res.baseUrl, value).toBeNull();
      expect(res.error, value).toMatch(/^Refusing GEMINI_BASE_URL=http:\/\/\S+: the API key goes only over https/);
    }
  });

  it('refuses non-http(s) schemes and non-absolute URLs', () => {
    for (const value of ['ftp://generativelanguage.googleapis.com', 'file:///etc/passwd', 'ws://localhost:8080', 'localhost:8080']) {
      expect(resolve(value), value).toEqual({
        baseUrl: null,
        error: 'Refusing GEMINI_BASE_URL: it is not an http(s) URL such as https://generativelanguage.googleapis.com.',
        warnings: [],
      });
    }
    for (const value of ['generativelanguage.googleapis.com', '//generativelanguage.googleapis.com', 'https://', 'http://exa mple.com']) {
      expect(resolve(value), value).toEqual({
        baseUrl: null,
        error: 'Refusing GEMINI_BASE_URL: it is not an absolute URL such as https://generativelanguage.googleapis.com.',
        warnings: [],
      });
    }
  });

  it('never leaks credentials, path, query, or fragment in refusal error', () => {
    const res = resolve('http://alice:s3cret@10.0.0.5:4000/private-path?key=abc#frag');
    expect(res.error).toMatch(/^Refusing GEMINI_BASE_URL=http:\/\/10\.0\.0\.5:4000: /);
    for (const part of ['alice', 's3cret', 'private-path', 'key=abc', 'frag']) {
      expect(res.error).not.toContain(part);
    }
  });
});
