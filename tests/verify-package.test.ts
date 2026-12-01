import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { parse as parseYaml } from 'yaml';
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

interface WorkflowStep {
  name?: string;
  if?: unknown;
  uses?: string;
  with?: Record<string, unknown>;
  env?: Record<string, unknown>;
  run?: string;
}

interface WorkflowJob {
  name?: string;
  if?: unknown;
  needs?: string | string[];
  'timeout-minutes'?: number;
  permissions?: Record<string, string>;
  strategy?: { matrix?: { node?: number[]; language?: string[] } };
  concurrency?: { 'cancel-in-progress'?: unknown };
  steps?: WorkflowStep[];
}

interface WorkflowDoc {
  on?: Record<string, unknown>;
  permissions?: Record<string, string>;
  concurrency?: { 'cancel-in-progress'?: unknown };
  jobs?: Record<string, WorkflowJob>;
}

interface DependabotGroup {
  patterns?: string[];
  'dependency-type'?: string;
  'update-types'?: string[];
  'applies-to'?: string;
}

interface DependabotDoc {
  updates?: Array<{
    'package-ecosystem'?: string;
    'versioning-strategy'?: string;
    cooldown?: { 'default-days'?: number; 'semver-major-days'?: number };
    groups?: Record<string, DependabotGroup>;
    ignore?: Array<{ 'dependency-name'?: string; 'update-types'?: string[] }>;
  }>;
}

function listWorkflowFiles(): string[] {
  return fs
    .readdirSync(path.join(ROOT, '.github/workflows'))
    .filter((file) => file.endsWith('.yml') || file.endsWith('.yaml'))
    .sort();
}

const needsOf = (job: WorkflowJob): string[] => [job.needs ?? []].flat();

function jobsAfter(jobs: Record<string, WorkflowJob>, id: string): Set<string> {
  const after = new Set<string>();
  for (let grew = true; grew; ) {
    grew = false;
    for (const [jobId, job] of Object.entries(jobs)) {
      if (!after.has(jobId) && needsOf(job).some((need) => need === id || after.has(need))) {
        after.add(jobId);
        grew = true;
      }
    }
  }
  return after;
}

describe('repository governance, CI workflows & action SHA pinning', () => {
  const EXPECTED_WORKFLOWS = ['audit.yml', 'ci.yml', 'codeql.yml', 'dependency-review.yml', 'zizmor.yml'];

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
      '.github/release.yml',
      ...EXPECTED_WORKFLOWS.map((wf) => `.github/workflows/${wf}`)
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
    expect(contributing).toContain('ruleset');
    expect(contributing).toContain('CI gate');
    expect(contributing).toContain('npm run build');
  });

  it('pins every GitHub Action in every workflow to a 40-hex commit SHA with version comments and least privilege', () => {
    const workflowFiles = listWorkflowFiles();
    expect(workflowFiles.length).toBeGreaterThanOrEqual(EXPECTED_WORKFLOWS.length);

    for (const wf of workflowFiles) {
      const content = readUtf8(`.github/workflows/${wf}`);
      const doc = parseYaml(content) as WorkflowDoc;
      expect(doc.permissions, `${wf} must declare top-level permissions: {}`).toEqual({});
      expect(doc.on, `${wf} must support manual workflow_dispatch triggers`).toHaveProperty('workflow_dispatch');

      const stepUsesRefs = Object.entries(doc.jobs ?? {}).flatMap(([jobId, job]) =>
        (job.steps ?? []).filter((s) => typeof s.uses === 'string').map((s) => `${jobId}:${s.uses}`)
      );
      expect(stepUsesRefs.length, `${wf} should reference actions`).toBeGreaterThan(0);

      const usesLines = content.split('\n').filter((line) => /^\s*(?:-\s*)?uses:\s*/.test(line));
      expect(usesLines.length).toBeGreaterThanOrEqual(stepUsesRefs.length);
      for (const line of usesLines) {
        const m = /^\s*(?:-\s*)?uses:\s*['"]?([^'"\s#]+)['"]?(.*)$/.exec(line);
        const ref = m?.[1] ?? '';
        const comment = m?.[2] ?? '';
        expect(ref, `${wf} unpinned action reference: ${ref}`).toMatch(/^[^@]+@[0-9a-f]{40}$/);
        expect(comment, `${wf} missing version comment for ${ref}`).toMatch(/#\s*v\d+/);
      }

      for (const [jobId, job] of Object.entries(doc.jobs ?? {})) {
        expect(job['timeout-minutes'], `${wf}:${jobId} needs timeout-minutes`).toBeGreaterThan(0);
        for (const step of job.steps ?? []) {
          if (step.uses?.startsWith('actions/checkout@')) {
            expect(step.with?.['persist-credentials'], `${wf}:${jobId} checkout must set persist-credentials: false`).toBe(
              false
            );
          }
        }
      }
    }
  });

  it('enforces Dependabot cooldown, versioning-strategy, security/vitest/typescript-eslint groups, and lockstep ignores', () => {
    const doc = parseYaml(readUtf8('.github/dependabot.yml')) as DependabotDoc;
    const ghaUpdate = (doc.updates ?? []).find((u) => u['package-ecosystem'] === 'github-actions');
    expect(ghaUpdate?.cooldown).toMatchObject({ 'default-days': 7 });

    const npmUpdate = (doc.updates ?? []).find((u) => u['package-ecosystem'] === 'npm');
    expect(npmUpdate).toBeDefined();
    expect(npmUpdate?.['versioning-strategy']).toBe('increase-if-necessary');
    expect(npmUpdate?.cooldown).toMatchObject({ 'default-days': 7, 'semver-major-days': 14 });

    const groups = npmUpdate?.groups ?? {};
    expect(Object.keys(groups)).toEqual(['security', 'vitest', 'typescript-eslint', 'dev-tooling']);
    expect(groups.security).toEqual({ 'applies-to': 'security-updates', patterns: ['*'] });
    expect(groups.vitest).toEqual({ patterns: ['vitest', '@vitest/*'], 'update-types': ['major', 'minor', 'patch'] });
    expect(groups['typescript-eslint']).toEqual({ patterns: ['@typescript-eslint/*'] });
    expect(groups['dev-tooling']).toEqual({ 'dependency-type': 'development', 'update-types': ['minor', 'patch'] });

    const ignoredByDep = new Map((npmUpdate?.ignore ?? []).map((entry) => [entry['dependency-name'] ?? '', entry['update-types']]));
    expect(ignoredByDep.get('@types/node')).toEqual(['version-update:semver-major']);
    expect(ignoredByDep.has('@opentelemetry/*')).toBe(true);
    expect(ignoredByDep.get('@opentelemetry/*')).toBeUndefined();
    expect(ignoredByDep.get('typescript')).toEqual(['version-update:semver-major']);

    const pkg = JSON.parse(readUtf8('package.json')) as { devDependencies: Record<string, string> };
    expect(pkg.devDependencies['@vitest/coverage-v8']).toBe(pkg.devDependencies.vitest);
    expect(pkg.devDependencies.vitest).toMatch(/^\^\d+\./);
    expect(pkg.devDependencies.typescript).toMatch(/^~5\.9\./);
    expect(pkg.devDependencies.yaml).toBeDefined();

    const lock = JSON.parse(readUtf8('package-lock.json')) as { packages?: Record<string, { version?: string }> };
    expect(lock.packages?.['node_modules/@vitest/coverage-v8']?.version).toBe(
      lock.packages?.['node_modules/vitest']?.version
    );
  });

  it('enforces CI test:ci / test:coverage, Node [22, 24, 26], dynamic CI gate DAG, and publish/release wiring', () => {
    const ci = readUtf8('.github/workflows/ci.yml');
    const doc = parseYaml(ci) as WorkflowDoc;
    const onConfig = doc.on as Record<string, Record<string, unknown>> | undefined;
    expect(onConfig?.push?.paths).toBeUndefined();
    expect(onConfig?.push?.['paths-ignore']).toBeUndefined();
    expect(onConfig?.pull_request?.paths).toBeUndefined();
    expect(onConfig?.pull_request?.['paths-ignore']).toBeUndefined();

    const jobs = doc.jobs ?? {};
    for (const [jobId, job] of Object.entries(jobs)) {
      for (const step of job.steps ?? []) {
        expect(step.run ?? '', `${jobId} must use test:ci/test:coverage, never bare npm test`).not.toMatch(
          /\bnpm\s+(?:run\s+)?test\b(?!:)/
        );
      }
    }

    expect(jobs.test?.strategy?.matrix?.node).toEqual([22, 24, 26]);
    const covStep = (jobs.test?.steps ?? []).find((s) => (s.run ?? '').includes('npm run test:coverage'));
    const ciTestStep = (jobs.test?.steps ?? []).find((s) => (s.run ?? '').includes('npm run test:ci'));
    expect(covStep, 'test job must run npm run test:coverage').toBeDefined();
    expect(String(covStep?.if ?? '')).toContain('matrix.node == 24');
    expect(ciTestStep, 'test job must run npm run test:ci').toBeDefined();
    expect(String(ciTestStep?.if ?? '')).toContain('matrix.node != 24');

    const pkgSteps = jobs.package?.steps ?? [];
    const pkgSetup = pkgSteps.find((s) => s.uses?.startsWith('actions/setup-node@'));
    expect(pkgSetup?.with?.['package-manager-cache']).toBe(false);
    expect(pkgSteps.some((s) => (s.run ?? '').includes('npm audit signatures'))).toBe(true);
    expect(pkgSteps.some((s) => (s.run ?? '').includes('--out-dir'))).toBe(true);

    // Dynamically find CI gate and confirm zero non-downstream jobs escape it.
    const gateEntry = Object.entries(jobs).find(([, job]) => job.name === 'CI gate');
    expect(gateEntry).toBeDefined();
    const [gateId, gateJob] = gateEntry!;
    expect(String(gateJob.if ?? '')).toMatch(/^\$\{\{\s*always\(\)\s*\}\}$|^always\(\)$/);

    const afterGate = jobsAfter(jobs, gateId);
    const unguarded = Object.keys(jobs).filter(
      (other) => other !== gateId && !afterGate.has(other) && !needsOf(gateJob).includes(other)
    );
    expect(unguarded, 'CI gate must wait for every upstream job').toEqual([]);

    // Execute the CI gate shell step directly against success/failure/cancelled/skipped inputs.
    const gateSteps = (gateJob.steps ?? []).filter((s) => typeof s.run === 'string');
    const resultsEnv = gateSteps.flatMap((s) => Object.values(s.env ?? {}).map(String)).find((v) => /needs\.\*\.result/.test(v));
    expect(resultsEnv).toBeDefined();
    const sep = /join\(\s*needs\.\*\.result\s*,\s*'([^']*)'\s*\)/.exec(resultsEnv ?? '')?.[1] ?? ',';
    const runGate = (results: string[]): boolean =>
      gateSteps.every((step) => {
        const env: NodeJS.ProcessEnv = { ...process.env };
        for (const [k, v] of Object.entries(step.env ?? {})) {
          env[k] = /needs\.\*\.result/.test(String(v)) ? results.join(sep) : String(v);
        }
        const res = spawnSync('bash', ['-e', '-c', step.run ?? ''], { env, encoding: 'utf8' });
        return res.status === 0;
      });
    expect(runGate(['success', 'success', 'success'])).toBe(true);
    for (const bad of ['failure', 'cancelled', 'skipped']) {
      expect(runGate(['success', bad, 'success'])).toBe(false);
    }

    const publishEntry = Object.entries(jobs).find(([, job]) =>
      (job.steps ?? []).some((s) => /\bnpm publish\b/.test(s.run ?? ''))
    );
    expect(publishEntry).toBeDefined();
    const [publishId, publishJob] = publishEntry!;
    expect(afterGate.has(publishId)).toBe(true);
    expect(needsOf(publishJob)).toContain('package');
    expect(publishJob.concurrency?.['cancel-in-progress']).toBe(false);
    const publishIf = String(publishJob.if ?? '');
    expect(publishIf).toContain("github.ref == 'refs/heads/main'");
    expect(publishIf).toContain("vars.NPM_TRUSTED_PUBLISHING_READY == 'true'");
    expect(publishIf).toContain('workflow_dispatch');
    expect(publishIf).toContain('inputs.publish == true');
    expect(publishIf).not.toMatch(/\b(?:always|failure|cancelled)\(\)/);

    const pubSetup = (publishJob.steps ?? []).find((s) => s.uses?.startsWith('actions/setup-node@'));
    expect(pubSetup?.with?.['package-manager-cache']).toBe(false);
    const pubRuns = (publishJob.steps ?? []).map((s) => s.run ?? '').join('\n');
    expect(pubRuns).toContain('npm audit signatures');
    expect(pubRuns).toContain('"${PWD}"/dist-pack/*.tgz');
    expect(pubRuns).toContain('--ignore-scripts');
    expect(pubRuns).toContain('--provenance');
    expect(pubRuns).toMatch(/sha512sum|shasum -a 512/);

    expect(needsOf(jobs.release ?? {})).toContain(publishId);
    expect(String(jobs.release?.if ?? '')).toContain(`needs.${publishId}.outputs.published == 'true'`);
  });

  it('enforces audit.yml omit=dev audit, signatures, and outdated reporting', () => {
    const audit = readUtf8('.github/workflows/audit.yml');
    expect(audit).toContain('package-manager-cache: false');
    expect(audit).toContain('npm ci --ignore-scripts');
    expect(audit).toContain('npm audit --omit=dev --audit-level=high');
    expect(audit).toContain('npm audit signatures');
    expect(audit).toContain('npm outdated');
  });

  it('enforces dependency-review.yml manual dispatch ref resolution and runtime/license guardrails', () => {
    const raw = readUtf8('.github/workflows/dependency-review.yml');
    const doc = parseYaml(raw) as WorkflowDoc;
    const reviewJob = doc.jobs?.review;
    expect(reviewJob?.permissions).toEqual({ contents: 'read' });

    const steps = reviewJob?.steps ?? [];
    const checkout = steps.find((s) => s.uses?.startsWith('actions/checkout@'));
    expect(String(checkout?.with?.['fetch-depth'] ?? '')).toContain('workflow_dispatch');

    const refStep = steps.find((s) => (s.run ?? '').includes('GITHUB_OUTPUT'));
    expect(refStep).toBeDefined();
    expect(String(refStep?.if ?? '')).toContain('workflow_dispatch');
    expect(refStep?.run ?? '').not.toContain('${{');

    const reviewStep = steps.find((s) => s.uses?.startsWith('actions/dependency-review-action@'));
    expect(reviewStep?.with?.['fail-on-scopes']).toBe('runtime');
    expect(reviewStep?.with?.['fail-on-severity']).toBe('moderate');
    expect(String(reviewStep?.with?.['base-ref'] ?? '')).toContain('steps.refs.outputs.base_ref');
    expect(String(reviewStep?.with?.['head-ref'] ?? '')).toContain('steps.refs.outputs.head_ref');
  });
});
