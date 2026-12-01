import { spawnSync } from 'node:child_process';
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

function readUtf8(relPath: string): string {
  return fs.readFileSync(path.join(ROOT, relPath), 'utf8');
}

function splitTopLevelJobs(ciYml: string): Record<string, string> {
  const jobsIdx = ciYml.search(/^jobs:\s*$/m);
  if (jobsIdx === -1) {
    return {};
  }
  const rest = ciYml.slice(jobsIdx).split('\n').slice(1);
  const blocks: Record<string, string> = {};
  let currentId: string | null = null;
  let currentLines: string[] = [];
  for (const line of rest) {
    const m = /^  ([a-zA-Z0-9_-]+):\s*(?:#.*)?$/.exec(line);
    if (m && m[1]) {
      if (currentId) {
        blocks[currentId] = currentLines.join('\n');
      }
      currentId = m[1];
      currentLines = [line];
    } else if (currentId) {
      currentLines.push(line);
    }
  }
  if (currentId) {
    blocks[currentId] = currentLines.join('\n');
  }
  return blocks;
}

describe('repository governance, CI workflows & action SHA pinning', () => {
  const WORKFLOWS = ['ci.yml', 'audit.yml', 'codeql.yml', 'dependency-review.yml', 'zizmor.yml'];

  it('ships all required governance docs, templates, dependabot, and workflow files', () => {
    const requiredRepoFiles = [
      'README.md',
      'CONTRIBUTING.md',
      'SECURITY.md',
      '.github/dependabot.yml',
      '.github/PULL_REQUEST_TEMPLATE.md',
      '.github/ISSUE_TEMPLATE/bug_report.yml',
      '.github/ISSUE_TEMPLATE/feature_request.yml',
      '.github/ISSUE_TEMPLATE/config.yml',
      ...WORKFLOWS.map((wf) => `.github/workflows/${wf}`)
    ];
    for (const rel of requiredRepoFiles) {
      expect(fs.existsSync(path.join(ROOT, rel)), `missing ${rel}`).toBe(true);
    }

    const readme = readUtf8('README.md');
    expect(readme).toContain('GEMINI_API_KEY');
    expect(readme).toContain('GEMINI_BASE_URL');
    expect(readme).toContain('GEMINI_MODEL');
    expect(readme).toContain('ACP_MCP_COMMAND');
    expect(readme).toContain('ACP_MAX_ITERATIONS');
    expect(readme).toContain('OTEL_CAPTURE_LLM_MESSAGES');
    expect(readme).toContain('protocolVersion');

    const contributing = readUtf8('CONTRIBUTING.md');
    expect(contributing).toMatch(/Node(?:\.js)?\s*`?>=\s*22/i);
    expect(contributing).toContain('Co-Authored-By');

    const dependabot = readUtf8('.github/dependabot.yml');
    expect(dependabot).toContain('@opentelemetry/*');
    expect(dependabot).toContain('semver-minor');
    expect(dependabot).toContain('semver-major');
    expect(dependabot).toContain('dev-tooling');
  });

  it('pins every GitHub Action in every workflow to a 40-hex commit SHA with zero unpinned tags', () => {
    for (const wf of WORKFLOWS) {
      const content = readUtf8(`.github/workflows/${wf}`);
      const usesMatches = [...content.matchAll(/^\s*(?:-\s*)?uses:\s*([^\s#]+)/gm)];
      expect(usesMatches.length, `${wf} should reference actions`).toBeGreaterThan(0);
      for (const match of usesMatches) {
        const ref = match[1] ?? '';
        expect(ref, `${wf} unpinned action reference: ${ref}`).toMatch(/^[^@]+@[0-9a-f]{40}$/);
      }
    }
  });

  it('enforces CI test:ci / test:coverage, Node [22, 24, 26], package audit, CI gate, and publish/release wiring', () => {
    const ci = readUtf8('.github/workflows/ci.yml');
    expect(ci).not.toMatch(/\bnpm\s+test\b/);
    expect(ci).toContain('npm run test:ci');
    expect(ci).toContain('npm run test:coverage');

    const jobs = splitTopLevelJobs(ci);
    expect(Object.keys(jobs)).toEqual(['lint', 'test', 'package', 'gate', 'publish', 'release']);

    expect(jobs.test).toMatch(/node:\s*\[22,\s*24,\s*26\]/);
    expect(jobs.test).toContain('matrix.node == 24');
    expect(jobs.package).toContain('package-manager-cache: false');
    expect(jobs.package).toContain('npm audit signatures');
    expect(jobs.package).toContain('--out-dir');

    expect(jobs.gate).toMatch(/name:\s*CI gate/);
    expect(jobs.gate).toMatch(/if:\s*(?:\$\{\{\s*)?always\(\)/);
    expect(jobs.gate).toContain('lint');
    expect(jobs.gate).toContain('test');
    expect(jobs.gate).toContain('package');
    expect(jobs.gate).toContain('needs.*.result');

    // Execute the CI gate shell script directly against success/failure/cancelled/skipped inputs.
    const envLine = /RESULTS:\s*(\S[^\n]*)/.exec(jobs.gate ?? '')?.[1] ?? '';
    expect(envLine).toContain('needs.*.result');
    const sep = /join\(\s*needs\.\*\.result\s*,\s*'([^']*)'\s*\)/.exec(envLine)?.[1] ?? ' ';
    const runMatch = /\n\s*run:\s*\|\n([\s\S]+)$/.exec(jobs.gate ?? '');
    expect(runMatch).not.toBeNull();
    const rawLines = (runMatch?.[1] ?? '').split('\n');
    const indent = rawLines[0]?.match(/^(\s*)/)?.[1]?.length ?? 0;
    const gateScript = rawLines.map((l) => l.slice(indent)).join('\n');

    const runGate = (results: string[]): boolean => {
      const res = spawnSync('bash', ['-e', '-c', gateScript], {
        env: { ...process.env, RESULTS: results.join(sep) },
        encoding: 'utf8'
      });
      return res.status === 0;
    };
    expect(runGate(['success', 'success', 'success'])).toBe(true);
    for (const bad of ['failure', 'cancelled', 'skipped']) {
      expect(runGate(['success', bad, 'success'])).toBe(false);
    }

    expect(jobs.publish).toMatch(/needs:\s*\[gate,\s*package\]/);
    expect(jobs.publish).toContain("vars.NPM_TRUSTED_PUBLISHING_READY == 'true'");
    expect(jobs.publish).toContain('workflow_dispatch');
    expect(jobs.publish).toContain('package-manager-cache: false');
    expect(jobs.publish).toContain('npm audit signatures');
    expect(jobs.publish).toContain('npm publish');
    expect(jobs.publish).toContain('"${PWD}"/dist-pack/*.tgz');
    expect(jobs.publish).toContain('--ignore-scripts');
    expect(jobs.publish).toContain('--provenance');
    expect(jobs.publish).toMatch(/sha512sum|shasum -a 512|sha512/);
    expect(jobs.publish).not.toMatch(/\b(?:always|failure|cancelled)\(\)/);

    expect(jobs.release).toContain('needs: publish');
    expect(jobs.release).toContain("needs.publish.outputs.published == 'true'");
  });

  it('enforces audit.yml omit=dev audit and signatures', () => {
    const audit = readUtf8('.github/workflows/audit.yml');
    expect(audit).toContain('package-manager-cache: false');
    expect(audit).toContain('npm ci --ignore-scripts');
    expect(audit).toContain('npm audit --omit=dev --audit-level=high');
    expect(audit).toContain('npm audit signatures');
  });
});
