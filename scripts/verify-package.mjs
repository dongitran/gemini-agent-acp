#!/usr/bin/env node
/**
 * Release-grade package verifier: validates tarball entries and size budgets, installs into an
 * isolated project with `--ignore-scripts`, verifies `--version` and ACP v2 `initialize` without
 * requiring GEMINI_API_KEY or MCP, computes SHA-512 integrity, and optionally copies `.tgz` to
 * `--out-dir` and appends sanitized metadata to `GITHUB_OUTPUT`.
 */
import { execFileSync, spawn } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const ALLOWED_PATHS = [
  /^(?:LICENSE|README\.md|package\.json)$/,
  /^dist\/(?:[\w-][\w.-]*\/)*[\w-][\w.-]*(?:\.d\.ts|\.js)$/
];

export const REQUIRED_PATHS = ['LICENSE', 'README.md', 'package.json', 'dist/index.js', 'dist/index.d.ts'];

// Measured baseline before full README: ~66 KB packed, ~267 KB unpacked; 3x budget catches accidental src/tests/maps.
export const LIMITS = { packedBytes: 220_000, unpackedBytes: 850_000 };

const SMOKE_TIMEOUT_MS = 20_000;
const HOST_SETTINGS = /^(?:OTEL_|PHOENIX_|ACP_|BUZZ_|GEMINI_|GOOGLE_)/;

export function findPackProblems(pack, limits = LIMITS) {
  const problems = [];
  const present = new Set(pack.files.map((file) => file.path));
  for (const file of present) {
    if (!ALLOWED_PATHS.some((pattern) => pattern.test(file))) {
      problems.push(`unexpected file in the package: ${file}`);
    }
  }
  for (const file of REQUIRED_PATHS) {
    if (!present.has(file)) {
      problems.push(`missing from the package: ${file}`);
    }
  }
  if (pack.size > limits.packedBytes) {
    problems.push(`the packed tarball is ${pack.size} bytes, over the ${limits.packedBytes} byte budget`);
  }
  if (pack.unpackedSize > limits.unpackedBytes) {
    problems.push(`the unpacked package is ${pack.unpackedSize} bytes, over the ${limits.unpackedBytes} byte budget`);
  }
  return problems;
}

function cleanEnvForSmoke() {
  const env = {};
  for (const [name, value] of Object.entries(process.env)) {
    if (value !== undefined && !HOST_SETTINGS.test(name)) {
      env[name] = value;
    }
  }
  return env;
}

function checkVersion(binPath, projectDir, version, env) {
  try {
    const out = execFileSync(binPath, ['--version'], {
      cwd: projectDir,
      env,
      encoding: 'utf8',
      timeout: SMOKE_TIMEOUT_MS
    });
    if (out.trim() !== version) {
      return [`--version output ${JSON.stringify(out)} did not equal ${JSON.stringify(version)}`];
    }
    return [];
  } catch (err) {
    return [`running --version failed: ${err instanceof Error ? err.message : String(err)}`];
  }
}

function checkInitialize(binPath, projectDir, version, env) {
  return new Promise((resolve) => {
    const child = spawn(binPath, [], {
      cwd: projectDir,
      env,
      stdio: ['pipe', 'pipe', 'pipe']
    });
    let stdout = '';
    let stderr = '';
    let settled = false;

    const finish = (problems) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        child.kill();
        resolve(problems);
      }
    };

    const timer = setTimeout(() => {
      finish([`binary did not answer initialize within ${SMOKE_TIMEOUT_MS / 1000} s; stderr: ${stderr.slice(0, 400) || '(empty)'}`]);
    }, SMOKE_TIMEOUT_MS);

    child.on('error', (error) => finish([`binary failed to start: ${error.message}`]));
    child.on('close', (code) => {
      finish([`binary exited (${code}) before answering initialize; stderr: ${stderr.slice(0, 400) || '(empty)'}`]);
    });

    child.stderr.on('data', (chunk) => {
      stderr += chunk;
    });

    child.stdout.on('data', (chunk) => {
      stdout += chunk;
      for (const line of stdout.split('\n').filter(Boolean)) {
        let message;
        try {
          message = JSON.parse(line);
        } catch {
          continue;
        }
        if (message.id !== 1) {
          continue;
        }
        const { protocolVersion, agentInfo } = message.result ?? {};
        finish(
          protocolVersion === 2 && agentInfo?.name === 'gemini-agent-acp' && agentInfo?.version === version
            ? []
            : [`unexpected initialize result: ${line.slice(0, 300)}`]
        );
      }
    });

    child.stdin.write(
      `${JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'initialize',
        params: { protocolVersion: 2, clientInfo: { name: 'verify-package', version: '1.0.0' } }
      })}\n`
    );
  });
}

async function smokeTest(tarballPath, projectDir, version) {
  fs.writeFileSync(path.join(projectDir, 'package.json'), JSON.stringify({ name: 'verify-package-scratch', private: true }));
  try {
    execFileSync('npm', ['install', '--ignore-scripts', '--no-audit', '--no-fund', tarballPath], {
      cwd: projectDir,
      stdio: 'inherit'
    });
  } catch (error) {
    return [`installing the tarball failed: ${error instanceof Error ? error.message : String(error)}`];
  }

  const binPath = path.join(projectDir, 'node_modules', '.bin', 'gemini-agent-acp');
  const env = cleanEnvForSmoke();
  const versionProblems = checkVersion(binPath, projectDir, version, env);
  if (versionProblems.length > 0) {
    return versionProblems;
  }
  return checkInitialize(binPath, projectDir, version, env);
}

function parseOutDir(argv) {
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--out-dir') {
      const next = argv[i + 1];
      if (!next) {
        throw new Error('--out-dir requires a path');
      }
      return path.resolve(next);
    }
    if (arg.startsWith('--out-dir=')) {
      return path.resolve(arg.slice('--out-dir='.length));
    }
  }
  return null;
}

function sanitizeOutputValue(val) {
  return String(val).replaceAll(/[\r\n]/g, '');
}

function writeGitHubOutput(entries) {
  const outPath = process.env.GITHUB_OUTPUT;
  if (!outPath) {
    return;
  }
  const lines = Object.entries(entries).map(([k, v]) => `${k}=${sanitizeOutputValue(v)}\n`);
  fs.appendFileSync(outPath, lines.join(''));
}

async function main() {
  const outDir = parseOutDir(process.argv.slice(2));
  const scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'verify-package-'));
  try {
    const output = execFileSync('npm', ['pack', '--json', '--ignore-scripts', '--pack-destination', scratch], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'inherit']
    });
    const [pack] = JSON.parse(output);
    const problems = findPackProblems(pack);
    const tarballPath = path.join(scratch, pack.filename);

    const tarballBytes = fs.readFileSync(tarballPath);
    const sha512 = crypto.createHash('sha512').update(tarballBytes);
    const sha512Hex = crypto.createHash('sha512').update(tarballBytes).digest('hex');
    const integrity = `sha512-${sha512.digest('base64')}`;
    if (pack.integrity && pack.integrity !== integrity) {
      problems.push(`tarball integrity mismatch: npm reported ${pack.integrity}, computed ${integrity}`);
    }

    if (problems.length === 0) {
      const projectDir = path.join(scratch, 'project');
      fs.mkdirSync(projectDir);
      problems.push(...(await smokeTest(tarballPath, projectDir, pack.version)));
    }

    if (problems.length > 0) {
      for (const problem of problems) {
        console.error(`verify-package: ${problem}`);
      }
      process.exitCode = 1;
      return;
    }

    let finalTarball = pack.filename;
    if (outDir) {
      fs.mkdirSync(outDir, { recursive: true });
      const destPath = path.join(outDir, path.basename(pack.filename));
      fs.copyFileSync(tarballPath, destPath);
      finalTarball = destPath;
    }

    writeGitHubOutput({
      tarball: finalTarball,
      version: pack.version,
      integrity,
      sha512_hex: sha512Hex
    });

    console.log(
      `verify-package: ${pack.name}@${pack.version} (${pack.entryCount} files, ${pack.size} bytes, ${integrity}) initialized v2 cleanly`
    );
  } finally {
    fs.rmSync(scratch, { recursive: true, force: true });
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((error) => {
    console.error(`verify-package: ${error?.stack ?? error}`);
    process.exitCode = 1;
  });
}
