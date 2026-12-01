# Contributing

Thanks for helping maintain **gemini-agent-acp**.

## Development Setup

Use **Node.js `>=22`** (`.nvmrc` pins `24`, which CI uses for linting, typechecking, coverage, and package verification; CI also tests Node `22`, `24`, and `26`).

```bash
npm install
npm run lint
npm run typecheck
npm run test:ci          # builds dist/ and executes Vitest sequentially (--fileParallelism=false)
npm run test:coverage    # runs sequential tests with V8 coverage
npm run build            # required before running verify:package standalone
npm run verify:package   # packs tarball, enforces file/size budgets, and runs --version + ACP v2 initialize smoke tests
```

Run `npm run test:ci` rather than parallel test invocations before assuming timing-sensitive turn-loop or child-process tests are flaky.

## Pull Requests

- Keep each pull request focused on a single concern.
- Use Conventional Commits for commit messages and PR titles (`feat(acp): ...`, `fix(turn): ...`, `ci(governance): ...`).
- Never include `Co-Authored-By`, AI tool, or agent attribution trailers in commits or pull requests, and never reference internal planning paths in source comments or commit messages.
- Do not bump `package.json` version unless preparing a release PR. `src/package-info.ts` reads the version dynamically at startup.
- Every GitHub Actions `uses:` reference in `.github/workflows/` MUST be pinned to a full 40-character lowercase hexadecimal commit SHA (with an optional version comment, e.g. `uses: owner/repo@<40-hex-sha> # v1.2.3`).
- Any new CI job in `.github/workflows/ci.yml` that should block merges must be added to the `CI gate` job's `needs` list; `CI gate` must keep `if: ${{ always() }}` so skipped jobs fail the gate instead of passing silently.
- The `main` branch ruleset requires the `CI gate` check by exact name, so `.github/workflows/ci.yml` must never add `paths` or `paths-ignore` filters (guarded by `tests/verify-package.test.ts`).

## Security

Do not report security issues in public issues or pull requests. See [SECURITY.md](SECURITY.md).
