# Security Policy

## Supported Versions

Security fixes are applied to `main` and shipped in the latest release on npm.

## Reporting a Vulnerability

Do not open a public GitHub issue for security vulnerabilities. Please report vulnerabilities privately via GitHub Security Advisories:

[Report a vulnerability](https://github.com/dongitran/gemini-agent-acp/security/advisories/new)

Include clear reproduction steps, affected versions, and impact details.

## Security Scope

`gemini-agent-acp` handles Gemini API credentials (`GEMINI_API_KEY`, `GOOGLE_API_KEY`), OpenTelemetry credentials (`PHOENIX_API_KEY`), and local Model Context Protocol (MCP) tool execution, so high-priority areas include:

- Credential leakage into stdout, stderr logs, OTLP traces, MCP child environments, or non-loopback `http://` `GEMINI_BASE_URL` targets;
- Unintended MCP tool execution across cancelled turns, refused calls, or malformed tool declarations;
- Release pipeline and npm provenance integrity (OIDC trusted publishing, artifact digest verification, pinned action SHAs).

## Release & Supply-Chain Hardening

- Releases publish through GitHub Actions npm Trusted Publishing (`id-token: write`, `npm publish --provenance --access public`) from the verified tarball built in CI after SHA-512 verification.
- Workflow dependencies are pinned to full commit SHAs and audited via `zizmor`, CodeQL, Dependabot, and `npm audit signatures`.
