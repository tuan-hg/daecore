# Limitations and non-goals

Daecore is a local-first retrieval and memory workbench for coding agents. It is not a hosted knowledge platform, a multi-user service, or a general model registry.

## Security and privacy

- **Local query persistence is intentional.** Recall telemetry is stored in `~/.daecore/queries.jsonl` by default as individually sealed records under the installation telemetry key and retained indefinitely. Disable future writes with `DAECORE_QUERY_LOG=0` or override the path with `DAECORE_QUERY_LOG_PATH`; no product command deletes retained query history.
- **No hosted telemetry.** Daecore does not phone home or send usage data to a hosted service. Query logs, operation/event logs, and host-integration telemetry remain on the operator's workstation.
- **At-rest encryption is mandatory.** Memory content lives in one installation-global SQLCipher `store.enc` authority and the shared retrieval index uses a separate domain-separated SQLCipher key. Daemon control state stays plaintext. The runtime refuses retired plaintext-store artifacts instead of retaining a second backend. See `## Encrypted Canonical Storage limitations` below.
- **Local telemetry is a separate boundary.** Content-bearing query telemetry is sealed at rest and remains outside generated-memory forget scope; content-free operational logs may remain plaintext.
- **Retired plaintext capture paths are unsupported residue.** The near-duplicate full-capture sink and Claude failed-write outbox have no current writer or reader. If either artifact reappears, treat it as unsupported plaintext residue rather than an alternate authority.
- **Local files are the trust boundary.** If a user points Daecore at sensitive docs, those chunks are indexed locally and can be displayed by local CLI and MCP surfaces.

## Retrieval and evaluation

- **Memory eval scoring is only as honest as the golden set.** Repository evaluation tooling supports unresolved-entry handling and bootstrap confidence intervals, but biased or stale expected substrings still produce biased metrics. Evaluation is not an installed Daecore command.
- **Hybrid retrieval still depends on corpus quality.** BM25 + dense + fusion + rerank helps common coding-memory queries, but a poorly structured corpus will still produce poor recall.
- **English-focused default models.** The default embedder (`Alibaba-NLP/gte-modernbert-base`) and reranker (`daecore/gte-reranker-modernbert`) are English-focused. Non-English corpora can be indexed, but quality is not a supported baseline until a multilingual configuration is evaluated.
- **Substring resolution is brittle.** Golden-set entries use source substrings to resolve expected chunks. Large doc rewrites can invalidate entries even when the intent still exists.
- **100k-corpus behavior is not yet decision-grade evidence.** Resumable, bounded-memory index builds have shipped, but the measurement budget for the 100k-scale benchmark is still an unapproved draft and no cold/warm/delta/interrupted runs have been banked against it. Latency, memory, and interruption-recovery behavior at that scale is not a supported claim until those runs are recorded and gated.
- **Automatic source sync is local and policy-bounded.** Convention discovery currently sweeps `.md`, `.markdown`, `.mdx`, `.rst`, `.adoc`, `.org`, `.txt`, and `.jsonl`. Ordinary JSON and CSV require operator declaration, and evaluation directories use a narrower provenance policy. Other formats require a registered source provider; Daecore does not provide hosted or cross-machine file synchronization.

## Workspace boundary

Workspace selection isolates the canonical corpus only. Every registered local
root is its own workspace, including two clones of one repository and a clone
and its linked worktree. A bare recall is scoped to the workspace the request
itself resolves to — from the working directory the caller was in — and returns
no corpus rows when the request resolves to none; `workspaces="all"` is the
explicit merged-corpus posture. There is no installation-wide "current"
workspace, so concurrent callers from different checkouts never share scope.

Generated and imported memory is deliberately installation-global under every
corpus selection. Its `workspace_id` records provenance and does not grant
membership or confidentiality. There is no `[scope]` table and no per-call
memory workspace selector. Deploy separate Daecore installations when generated
memory itself must be isolated between trust domains; this single-user design
does not provide multi-tenant memory separation.

## Operations

- **The encrypted assurance meta-store cut must precede runtime promotion.** This source candidate reads only meta schema 5. An existing schema-4 installation must complete the reviewed one-time conversion and independently verify a new schema-5 managed checkpoint before this runtime is promoted. Until that receipt exists, the current operator runtime must remain on its matching schema.
- **The native-consent schema 3 conversion must precede runtime promotion.** This source candidate reads only native-consent schema 3, which carries the `transferred` lifecycle used by continuity transfer. An existing schema-2 installation must run the reviewed operator-only converter against a backed-up ledger before this runtime is promoted. That one-time tool stays outside tracked and shipped source; until the conversion is complete, the current operator runtime must remain on its matching schema.
- **Transfer and backup are different tools.** `daecore store import` / `daecore store export` move memory between two installations over one direct authenticated connection; both machines must reach each other on a LAN or VPN, both operators confirm fingerprints interactively, and the destination must be empty. There is no offline bundle, no file you can keep, and no merge into existing memory. `daecore store backup DIR` is the same-host full path for canonical memory stores; it preserves encryption and copies `store.enc` without decrypting it. Only the current backup schema is restorable. Do not treat `cp -r ~/.daecore/` as an equivalent backup while Daecore may be running.
- **No hosted synchronization.** Cross-machine sharing beyond a one-time direct transfer is outside the current product scope.
- **No multi-tenant guarantees.** Query logs, bundle cache, and local indexes assume a trusted single-user workstation.
- **No mirror workflow.** The OSS checkout is the source tree. Consumer projects should refresh their installed Daecore runtime and run consumer-side drills after implementation batches.
- **Maintenance recovery is evidence-bound and fail-closed — some states require operation-specific manual recovery.** On the next admitted mutation or daemon/MCP demand start, Daecore automatically continues or rolls back an interrupted offline operation only when its own journal, preimage checks, and verifier prove one exact disposition. `daecore status` reports the barrier, owner, and action without changing it. Corrupt, ambiguous, incompatible, consent-requiring, or unowned state remains closed and must be resolved through the named owning command and compatible runtime. Preserve the reported artifacts; never delete a barrier merely to make commands run. There is no generic recovery or force-clear command.
- **A memory-escalated refresh is an offline window.** When the residency decision rules that a whole-index rebuild cannot fit beside live serving, `daecore refresh` enters exclusive offline maintenance automatically: the daemon is stopped for the duration of the rebuild and restarted when the fence reopens, and recall is refused in that window. There is no supported way to force a live build on such a host; the `DAECORE_RESIDENCY` override is honored verbatim and may overcommit memory.
- **The daemon defers, never performs, a rebuild that needs the offline fence.** On a memory-constrained host the daemon's automatic background rebuild is skipped with a durable marker (surfaced by `daecore doctor` and `daecore status`), and the index keeps serving the previous generation until an operator runs `daecore refresh --all`. Corpus freshness on such a host is operator-paced, not automatic.
- **Checkpoint restore is coherently all-or-nothing.** Restore includes rebuilding the derived retrieval index. If the host cannot satisfy that rebuild's memory floor, Daecore rolls the restore back and leaves the prior home readable rather than serving restored canonical state beside a stale index. Restoring canonical state while recording an index rebuild as owed is not currently supported.
- **Full uninstall fences admission, but writes that finish first are still deleted.** Full-system `daecore uninstall` / `--purge` is an offline destructive operation: it waits for live operations to finish, then holds the exclusive operation-admission lease through the destructive window, and its durable transaction journal keeps ordinary operations refused after a crash until the next `daecore uninstall` converges it. What the fence cannot change: a write acknowledged *before* the destructive window opened is still removed with the home — uninstalling deletes recent data by definition. After a *completed* uninstall the admission barrier lifts so `daecore install` can rebuild; running other Daecore commands between uninstall and reinstall is unsupported.
- **Interrupted `store relocate` restarts only from ownership-proven residuals.** Relocation activates the target only after a sealed staging payload verifies. The next admitted opportunity automatically restores the journal-bound pre-move backup when exactly one safe disposition is proved. Target-side content that is an exact subset of that backup can be removed after revalidation; extra, divergent, corrupt, unreadable, symlinked, or non-directory state is moved intact to a journal-bound hidden preserved path so rollback can complete without discarding evidence. Multiple target-side copies, conflicting preserved paths, a marker bound to another operation, a lost backup marker, or several backups keep the installation closed; `daecore status` names the relocate owner action.

## Encrypted Canonical Storage limitations

- **Strong-key dependency.** The daemon refuses to start if neither the host-sealed nor OS-keychain tier returns a key. `DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK=1` explicitly permits the weaker machine-derived fallback for local development. Headless / CI environments must configure a supported key backend or accept that reduced posture.
- **Host-sealed keys are not portable.** Windows uses a DPAPI-sealed highest-priority key tier. The sealed key does not survive an account/hardware boundary by itself; transfer memory to the new machine with `daecore store import` / `store export` while the original key remains accessible.
- **SQLCipher overhead is workload-dependent.** Local compatibility and performance gates cover SQLCipher with sqlite-vec and FTS5, but hardware, filesystem, and query mix still determine the cost. Benchmark the target host when latency is release-critical.
- **No plaintext backend or decrypt-side reverse verb.** Daecore never writes memory to a decrypted file; `daecore search --inspect REF` is the supported way to read an exact record.
- **Locked mode is diagnostic only.** If the key is missing, wrong, or cannot decrypt an existing encrypted artifact, the daemon exposes health/control diagnostics and refuses content-bearing tools and resources until the key problem is repaired.
- **Windows-only host-sealed tier currently.** Windows DPAPI sealing is implemented. Linux TPM2 and macOS Secure Enclave modules are stable-contract scaffolds; those platforms rely on the OS keychain tier until hardware-backed implementations land.
