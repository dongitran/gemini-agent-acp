#!/usr/bin/env node
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const pkgPath = join(dirname(fileURLToPath(import.meta.url)), '..', 'package.json');
const pkg = JSON.parse(readFileSync(pkgPath, 'utf8')) as { version: string };

if (process.argv.includes('--version') || process.argv.includes('-v')) {
  process.stdout.write(`${pkg.version}\n`);
  process.exit(0);
}
