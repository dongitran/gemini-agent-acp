/**
 * package-info.ts — Package version loaded once from package.json.
 */
import { readFileSync } from 'node:fs';

/** Sentinel used if package.json is unavailable. */
export const UNKNOWN_VERSION = '0.0.0-unknown';

/** Reads and trims `version` from a package.json URL; never throws. */
export function readPackageVersion(url: URL): string {
  try {
    const parsed: unknown = JSON.parse(readFileSync(url, 'utf8'));
    if (typeof parsed === 'object' && parsed !== null && 'version' in parsed && typeof parsed.version === 'string') {
      const version = parsed.version.trim();
      if (version !== '') {
        return version;
      }
    }
  } catch {
    // A missing package.json must never prevent the adapter from starting.
  }
  return UNKNOWN_VERSION;
}

/** This package's version from package.json. */
export const PACKAGE_VERSION = readPackageVersion(new URL('../package.json', import.meta.url));
