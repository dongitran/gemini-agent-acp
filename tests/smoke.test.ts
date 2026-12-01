import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const pkg = JSON.parse(
  readFileSync(join(dirname(fileURLToPath(import.meta.url)), '..', 'package.json'), 'utf8'),
) as { version: string };

describe('gemini-agent-acp smoke', () => {
  it('prints its version without a key', () => {
    const out = execFileSync(process.execPath, ['dist/index.js', '--version'], {
      env: { PATH: process.env.PATH },
      encoding: 'utf8',
    });
    expect(out).toBe(`${pkg.version}\n`);
  });
});
