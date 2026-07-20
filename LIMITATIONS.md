# Limitations and non-goals

Daecore is a local-first retrieval and memory workbench for coding agents. It is not a hosted knowledge platform, a multi-user service, or a general model registry.

## Security and privacy

- **Single-user local UI.** `daecore console` is designed for `127.0.0.1` / `localhost`. Binding to any other host now requires `--allow-remote`; no authentication or CSRF layer is provided.
- **Local query persistence is intentional.** Recalls and `prepare_*` calls are logged to `~/.daecore/queries.jsonl` by default so Console can render recent activity and coverage. Disable with `DAECORE_QUERY_LOG=0` or override with `DAECORE_QUERY_LOG_PATH`.
- **No hosted telemetry.** Daecore does not phone home or send usage data to a hosted service. Local query logs, adoption ledgers, and Claude Reflex traces are workstation-local files for operator diagnostics.
- **At-rest encryption is on by default for fresh homes.** Memory content lives in one installation-global SQLCipher `store.enc` authority and the shared retrieval index uses a separate domain-separated SQLCipher key. Daemon control state stays plaintext. Existing homes are not silently crossed over: use the one-time `store encrypt` and `store encrypt-index` previews and apply steps. See `## Encrypted Canonical Storage limitations` below.
- **Local telemetry is a separate boundary.** `queries.jsonl` and other operator event logs remain local plaintext operational records. The memory/index encryption contract does not claim to encrypt or erase those logs.
- **Local files are the trust boundary.** If a user points Daecore at sensitive docs, those chunks are indexed locally and can be displayed by local CLI, MCP, and Console surfaces.

## Retrieval and evaluation

- **Memory eval scoring is only as honest as the golden set.** `daecore memory eval` supports unresolved-entry handling and bootstrap confidence intervals, but biased or stale expected substrings still produce biased metrics.
- **Hybrid retrieval still depends on corpus quality.** BM25 + dense + fusion + rerank helps common coding-memory queries, but a poorly structured corpus will still produce poor recall.
- **English-focused default models.** The default embedder (`Alibaba-NLP/gte-modernbert-base`) and reranker (`daecore/gte-reranker-modernbert`) are English-focused. Non-English corpora can be indexed, but quality is not a supported baseline until a multilingual configuration is evaluated.
- **Substring resolution is brittle.** Golden-set entries use source substrings to resolve expected chunks. Large doc rewrites can invalidate entries even when the intent still exists.
- **100k-corpus behavior is not yet decision-grade evidence.** Resumable, bounded-memory index builds have shipped, but the measurement budget for the 100k-scale benchmark is still an unapproved draft and no cold/warm/delta/interrupted runs have been banked against it. Latency, memory, and interruption-recovery behavior at that scale is not a supported claim until those runs are recorded and gated.

## Workspace boundary

Workspace selection isolates the canonical corpus only. A bare recall defaults
to the request workspace (then the active workspace) and returns no corpus rows
when neither resolves; `workspaces="all"` is the explicit merged-corpus posture.

Generated and imported memory is deliberately installation-global under every
corpus selection. Its `workspace_id` records provenance and does not grant
membership or confidentiality. There is no `[scope]` table and no per-call
memory workspace selector. Deploy separate Daecore installations when generated
memory itself must be isolated between trust domains; this single-user design
does not provide multi-tenant memory separation.

## Operations

- **Two backup modes, different scopes.** `daecore store export --format portable FILE` is the cross-machine generated-memory path. On encrypted homes it decrypts into an inspectable archive only after TTY confirmation and keychain re-authentication. `daecore store backup DIR` is the same-host full path for the served index generation and canonical memory stores; it preserves index encryption and copies `store.enc` without decrypting it. Backup schema 2 intentionally refuses pre-cutover schema-1 backups; create one fresh local backup after migration. Do not treat `cp -r ~/.daecore/` as an equivalent backup while Daecore may be running.
- **No hosted synchronization.** Cross-machine sharing is outside the current product scope.
- **No multi-tenant guarantees.** Console, query logs, bundle cache, and local indexes assume a trusted single-user workstation.
- **No mirror workflow.** The OSS checkout is the source tree. Consumer projects should refresh their installed Daecore runtime and run consumer-side drills after implementation batches.
- **Agentic maintenance does not edit source docs.** `daecore memory maintain --apply-safe` may write generated reports and golden-set candidates, but canonical memory/source docs still require explicit human-approved edits.
- **Maintenance recovery is evidence-bound and fail-closed — some states require operation-specific manual recovery.** `daecore maintenance recover` acts only when durable evidence proves one safe disposition. Corrupt maintenance artifacts, a manifest written under an older schema version (refused with an explicit version diagnostic — recover with the runtime that opened maintenance), artifacts written by a different installation layout, or a runtime whose live daemon cannot be proven part of the maintenance lineage all refuse automatic recovery, and mutating commands stay refused installation-wide while the artifacts exist. Run `daecore maintenance status` to preserve the reported artifacts and identify the owning operation. Restore or complete that operation using its journal, backup, and compatible runtime, then independently verify the store and index before removing a barrier as a last-resort manual step. Do not delete the barriers merely to make commands run; that can expose a partially cut-over installation. There is no `--force` recovery flag by design.
- **A memory-escalated refresh is an offline window.** When the residency decision rules that a whole-index rebuild cannot fit beside live serving, `daecore refresh` enters exclusive offline maintenance automatically: the daemon is stopped for the duration of the rebuild and restarted when the fence reopens, and recall is refused in that window. There is no supported way to force a live build on such a host; the `DAECORE_RESIDENCY` override is honored verbatim and may overcommit memory.
- **The daemon defers, never performs, a rebuild that needs the offline fence.** On a memory-constrained host the daemon's automatic background rebuild is skipped with a durable marker (surfaced by `daecore doctor` and `daecore status`), and the index keeps serving the previous generation until an operator runs `daecore refresh --all`. Corpus freshness on such a host is operator-paced, not automatic.
- **Legacy content-id debt is reported by `refresh`, never repaired by it.** Rewriting record ids is a canonical-store mutation and therefore an explicit offline operation, so `daecore refresh` runs a read-only census and prints what remains rather than migrating. Until `daecore store rekey --apply` is run under offline maintenance, re-remembering already-stored content will not match the stranded legacy-keyed record and inserts a duplicate instead of reinforcing it.
- **Full uninstall fences admission, but writes that finish first are still deleted.** Full-system `daecore uninstall` / `--purge` is an offline destructive operation: it waits for live operations to finish, then holds the exclusive operation-admission lease through the destructive window, and its durable transaction journal keeps ordinary operations refused after a crash until the next `daecore uninstall` converges it. What the fence cannot change: a write acknowledged *before* the destructive window opened is still removed with the home — uninstalling deletes recent data by definition. After a *completed* uninstall the admission barrier lifts so `daecore install` can rebuild; running other Daecore commands between uninstall and reinstall is unsupported.
- **Interrupted `store relocate` restarts only from ownership-proven residuals.** Relocation activates the target only after a sealed staging payload verifies. A later relocation refuses a missing source and may discard only an exact sealed residual or an empty deterministic staging shell. `daecore maintenance recover --apply` restores the journal-bound pre-move backup. Target-side content that is an exact subset of that backup can be removed after revalidation; extra, divergent, corrupt, unreadable, symlinked, or non-directory state is moved intact to a journal-bound hidden preserved path so rollback can complete without discarding evidence. Multiple target-side copies, conflicting preserved paths, a marker bound to another operation, a lost backup marker, or several backups for one journal still refuse automatic recovery.

## Encrypted Canonical Storage limitations

- **Keychain dependency (`keyring>=24.0`).** The daemon requires a functional OS keychain backend. On `DAECORE_ENCRYPT_AT_REST=1`, the daemon refuses to start if only the weak machine-derived fallback key tier is available, unless `DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK=1` is explicitly set. Headless / CI environments without a keychain service must configure a supported backend or use the weak-key override with full acknowledgement of the reduced security posture.
- **TPM-bound mode requires escrow for cross-machine restore.** `daecore install --enable-tpm` migrates the master key to TPM-bound storage. Keys do not migrate across machines. Cross-machine restore requires an escrow copy of the master key created at install time; without escrow, data from a TPM-bound install is unrecoverable on a different machine or after a TPM reset.
- **SQLCipher overhead is workload-dependent.** Local compatibility and performance gates cover SQLCipher with sqlite-vec and FTS5, but hardware, filesystem, and query mix still determine the cost. Benchmark the target host when latency is release-critical.
- **Forward-only migration — no decrypt-side reverse verb.** Migration from plaintext-JSONL canonical to encrypted storage (`daecore store encrypt`) is one-way. There is no reverse migration verb. Operators who need plaintext inspection use `daecore store export --format portable` to produce a decrypted inspectable archive with keychain re-authentication.
- **Locked mode is diagnostic only.** If the key is missing, wrong, or cannot decrypt an existing encrypted artifact, the daemon exposes health/control diagnostics and refuses content-bearing tools and resources until the key problem is repaired.
- **Windows-only TPM tier currently.** The TPM-bound key tier (`daecore install --enable-tpm`) is implemented for Windows (DPAPI). Linux (TPM2) and macOS (Secure Enclave) backends ship as stable-contract scaffolds; the real hardware integration lands in a follow-on release. Until then, TPM-bound mode is a Windows-only feature.
