import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
// @ts-expect-error scripts/verify-package.mjs is plain JS
import { ALLOWED_PATHS, LIMITS, REQUIRED_PATHS, findPackProblems } from '../scripts/verify-package.mjs';

const REQUIRED_LIST = REQUIRED_PATHS as readonly string[];

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

const SAMPLE_FILES = [
  'LICENSE',
  'README.md',
  'package.json',
  'dist/index.js',
  'dist/index.d.ts',
  'dist/config.js',
  'dist/config.d.ts',
  'dist/acp/router.js',
  'dist/acp/router.d.ts',
  'dist/turn/loop.js',
  'dist/turn/loop.d.ts'
].map((p) => ({ path: p, size: 100 }));

const SAMPLE_PACK = {
  files: SAMPLE_FILES,
  size: 66_000,
  unpackedSize: 270_000
};

describe('verify-package rules & LIMITS', () => {
  it('accepts a clean package within budget and leaves >2x headroom', () => {
    expect(REQUIRED_PATHS).toContain('dist/index.d.ts');
    expect(REQUIRED_PATHS).toContain('README.md');
    expect(findPackProblems(SAMPLE_PACK)).toEqual([]);
    expect(SAMPLE_PACK.size).toBeLessThan(LIMITS.packedBytes / 2);
    expect(SAMPLE_PACK.unpackedSize).toBeLessThan(LIMITS.unpackedBytes / 2);
  });

  it.each(['src/index.ts', 'tests/e2e.test.ts', 'dist/index.js.map', '.github/workflows/ci.yml', '.env'])(
    'rejects unexpected path %s',
    (stray) => {
      const problems = findPackProblems({
        ...SAMPLE_PACK,
        files: [...SAMPLE_PACK.files, { path: stray, size: 10 }]
      });
      expect(problems).toHaveLength(1);
      expect(problems[0]).toMatch(/unexpected/i);
      expect(problems[0]).toContain(stray);
    }
  );

  it.each(REQUIRED_LIST)('rejects package missing required file %s', (required) => {
    const problems = findPackProblems({
      ...SAMPLE_PACK,
      files: SAMPLE_PACK.files.filter((f) => f.path !== required)
    });
    expect(problems).toHaveLength(1);
    expect(problems[0]).toMatch(/missing/i);
    expect(problems[0]).toContain(required);
  });

  it('enforces packed and unpacked budgets inclusively and supports nested dist files', () => {
    expect(findPackProblems({ ...SAMPLE_PACK, size: LIMITS.packedBytes, unpackedSize: LIMITS.unpackedBytes })).toEqual(
      []
    );
    expect(findPackProblems({ ...SAMPLE_PACK, size: LIMITS.packedBytes + 1 })[0]).toMatch(/packed/);
    expect(findPackProblems({ ...SAMPLE_PACK, unpackedSize: LIMITS.unpackedBytes + 1 })[0]).toMatch(/unpacked/);
    expect(ALLOWED_PATHS.every((re: RegExp) => !re.test('dist/sub/mod.js.map'))).toBe(true);
    expect(ALLOWED_PATHS.some((re: RegExp) => re.test('dist/sub/mod.d.ts'))).toBe(true);
  });

  it('pins sequential test execution (--fileParallelism=false) in test:ci and test:coverage', () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8')) as {
      scripts: Record<string, string>;
      engines: Record<string, string>;
    };
    expect(pkg.engines.node).toBe('>=22');
    expect(pkg.scripts['test:ci']).toContain('--fileParallelism=false');
    expect(pkg.scripts['test:coverage']).toContain('--fileParallelism=false');
    expect(pkg.scripts['verify:package']).toBe('node scripts/verify-package.mjs');
    expect(pkg.scripts.prepublishOnly).toContain('npm run lint');
    expect(pkg.scripts.prepublishOnly).toContain('npm run typecheck');
    expect(pkg.scripts.prepublishOnly).toContain('npm run test:ci');
  });
});
