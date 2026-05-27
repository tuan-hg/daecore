# Limitations and non-goals

Daecore is a local-first retrieval and memory workbench for coding agents. It is not a hosted knowledge platform, a multi-user service, or a general model registry.

## Security and privacy

- **Single-user local UI.** `daecore ui` is designed for `127.0.0.1` / `localhost`. Binding to any other host now requires `--allow-remote`; no authentication or CSRF layer is provided.
- **Local query persistence is intentional.** Recalls and `prepare_*` calls are logged to `~/.daecore/queries.jsonl` by default so Console can render recent activity and coverage. Disable with `DAECORE_QUERY_LOG=0` or override with `DAECORE_QUERY_LOG_PATH`.
- **No hosted telemetry.** Daecore does not phone home or send usage data to a hosted service. Local query logs, adoption ledgers, and Claude Reflex traces are workstation-local files for operator diagnostics.
- **At-rest encryption is on by default for fresh homes.** Memory content lives in per-project SQLCipher `store.enc` databases; daemon operational state stays plaintext. Existing plaintext homes fail closed and must run `daecore migrate-to-encrypted --no-dry-run` rather than being silently upgraded. See `## Encrypted Canonical Storage limitations` below for the known constraints around keychain dependencies, TPM-bound mode, and migration.
- **Local files are the trust boundary.** If a user points Daecore at sensitive docs, those chunks are indexed locally and can be displayed by local CLI, MCP, and Console surfaces.

## Retrieval and evaluation

- **Golden-set scoring is only as honest as the golden set.** `daecore eval` supports unresolved-entry handling and bootstrap confidence intervals, but biased or stale expected substrings still produce biased metrics.
- **Hybrid retrieval still depends on corpus quality.** BM25 + dense + fusion + rerank helps common coding-memory queries, but a poorly structured corpus will still produce poor recall.
- **English-focused default models.** The default embedder (`BAAI/bge-base-en-v1.5`) and reranker (`jinaai/jina-reranker-v1-turbo-en`) are English-focused. Non-English corpora can be indexed, but quality is not a supported baseline until a multilingual configuration is evaluated.
- **LoRA is optional.** `daecore train` can help on a curated in-domain corpus, but it can also underperform the base model. Treat held-out eval lift as the gate, not the fact that training completed.
- **Substring resolution is brittle.** Golden-set entries use source substrings to resolve expected chunks. Large doc rewrites can invalidate entries even when the intent still exists.

## Scope filtering — coverage gap

Daecore's strict-scope mode (set via `[scope].mode = "strict"` in
`daecore.toml`) filters generated memory recall but does NOT filter
per-source canonical-corpus `recall_*` tools.

That means a multi-project deployment with strict scope:

- `recall_memory(query, scope="projectA")` correctly filters to
  `projectA`'s generated memory only.
- `recall_lessons(query)` (and every other `recall_<source>` tool)
  returns matches from EVERY indexed source regardless of current
  scope.

If you operate multi-project with sensitive cross-project isolation
requirements, deploy one Daecore instance per project until this gap
is closed. Closing it would require per-source scope metadata on every
chunk, which is tracked as future work.

## Operations

- **Two backup modes, different scopes.** `daecore export --format portable FILE` is the cross-machine generated-memory path. On encrypted homes it decrypts into an inspectable archive only after TTY confirmation and keychain re-authentication. `daecore backup DIR` is the same-host full backup path for the SQLite index, generated memory, and pending App-WAL state; encrypted homes copy `store.enc` without decrypting it. Do not treat `cp -r ~/.daecore/` as an equivalent backup while Daecore may be running.
- **No hosted synchronization.** Cross-machine sharing is outside the current product scope.
- **No multi-tenant guarantees.** Console, query logs, bundle cache, and local indexes assume a trusted single-user workstation.
- **No mirror workflow.** The OSS checkout is the source tree. Consumer projects should refresh their installed Daecore runtime and run consumer-side drills after implementation batches.
- **Agentic maintenance does not edit source docs.** `daecore maintain --apply-safe` may write generated reports and golden-set candidates, but canonical memory/source docs still require explicit human-approved edits.

## Bundle distribution

- **Manifest hashes authenticate bundle files, not the whole release channel.** `daecore pull` verifies every installed file against the fetched manifest. For stronger provenance, prefer immutable tags, signed manifests, and pinned corpus / golden-set digests.
- **`latest` is mutable.** Omit the tag only when you accept the registry's current latest release. Use explicit tags for reproducible installs.

## Encrypted Canonical Storage limitations

- **Keychain dependency (`keyring>=24.0`).** The daemon requires a functional OS keychain backend. On `DAECORE_ENCRYPT_AT_REST=1`, the daemon refuses to start if only the weak machine-derived fallback key tier is available, unless `DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK=1` is explicitly set. Headless / CI environments without a keychain service must configure a supported backend or use the weak-key override with full acknowledgement of the reduced security posture.
- **TPM-bound mode requires escrow for cross-machine restore.** `daecore install --enable-tpm` migrates the master key to TPM-bound storage. Keys do not migrate across machines. Cross-machine restore requires an escrow copy of the master key created at install time; without escrow, data from a TPM-bound install is unrecoverable on a different machine or after a TPM reset.
- **SQLCipher 5–15% overhead on SELECT workloads.** Industry benchmarks show 5–15% overhead on SELECT operations versus unencrypted SQLite. This is negligible against Daecore's p95 latency budget but measurable on SELECT-heavy workloads.
- **Forward-only migration — no `daecore migrate-to-plaintext`.** Migration from plaintext-JSONL canonical to encrypted storage (`daecore migrate-to-encrypted`) is one-way. There is no reverse migration verb. Operators who need plaintext inspection use `daecore export --format portable` to produce a decrypted inspectable archive with keychain re-authentication.
- **Windows-only TPM tier currently.** The TPM-bound key tier (`daecore install --enable-tpm`) is implemented for Windows (DPAPI). Linux (TPM2) and macOS (Secure Enclave) backends ship as stable-contract scaffolds; the real hardware integration lands in a follow-on release. Until then, TPM-bound mode is a Windows-only feature.
