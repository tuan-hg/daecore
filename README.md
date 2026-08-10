# Daecore

[![PyPI](https://img.shields.io/pypi/v/daecore.svg)](https://pypi.org/project/daecore/)
[![CI](https://github.com/tuan-hg/daecore/actions/workflows/test.yml/badge.svg)](https://github.com/tuan-hg/daecore/actions/workflows/test.yml)
[![Python](https://img.shields.io/pypi/pyversions/daecore.svg)](https://pypi.org/project/daecore/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Personal AI memory for MCP-aware agents, with a localhost console.**
Local-only semantic recall over your project's markdown corpus —
lessons, ADRs, runbooks, glossaries, post-mortems — served via the
Model Context Protocol (MCP), with a built-in browser console
for observing what your agent retrieves, inspecting local memory activity,
and reviewing index health.

The install package is [`daecore`](#install); the project is **Daecore**.
Any MCP-aware host that loads the
server sees the same tool surface, init instructions, and portable
generated-memory store. Claude Code, Codex, Cursor, and other MCP
clients should treat Daecore as an active memory layer, not a generic
search box.

> **Validated on a real corpus.** ~8 months of daily use on a
> software-engineering corpus (~2,500 chunks, 209 authored
> held-out queries — 179 currently scored after substring resolution);
> **recall@10 = 0.95**, 95% bootstrap CI [0.92, 0.97], on the
> hybrid_rerank evaluation pipeline. Runtime recall matches that
> pipeline: cross-encoder rerank is on by default when CUDA is available
> (`DAECORE_RERANK_MODE=replace`); without CUDA, Daecore warns and preserves
> hybrid fusion order. Set `DAECORE_RERANK_MODE=off` to disable reranking
> explicitly. The corpus itself is not
> distributed; the optional layout guide is open and reproducible — see
> [`docs/ai-workflow-template.md`](docs/ai-workflow-template.md).

## What's in the box

- **Hybrid retrieval pipeline** — BM25 (FTS5) + dense + RRF / TM2C2 fusion, with local cross-encoder rerank on by default when CUDA is available (disable with `DAECORE_RERANK_MODE=off`; unavailable CUDA preserves fusion order with a warning). The shared SQLCipher + sqlite-vec index is published as verified immutable generations behind an atomic pointer. With `[live_reindex].enabled = true` (the default), the daemon watches configured corpus sources and applies observed file deltas through bounded, scoped recovery queues; the watcher is a latency optimization, not a long-build watchdog. A bare `daecore refresh` explicitly synchronizes the current workspace and `--all`/`--global` rebuilds every registered workspace; both normally reuse byte-identical inference artifacts under exact model contracts and preserve resumable candidate work when interrupted. `daecore refresh --all --cold` instead starts a fresh candidate and recomputes classifier facets plus corpus and memory vectors. No cloud, no API keys, no recurring cost at query time.
- **Fixed, hand-built MCP recall surface** — `recall_risks`, `recall_decisions`, `recall_constraints`, `recall_mechanism`, `recall_procedure` (facet-routed over stamped content), `recall_timeline` (date-ordered topic evolution: corpus + generated memory), `recall_history` (zero-query recency: most-recently-modified across corpus and written + imported memory, derived excluded), and `recall_memory` (semantic search over generated adaptive memory). Memory-bearing recalls include relevance-ranked, visibly labeled candidates by default; pass `include_candidates=false` for an established-only view. The recall surface is deliberately fixed; adding a `[[sources]]` entry feeds ingestion, not the tool list. The agent calls the tool whose intent matches the question's shape, not a generic `search()`.
- **Daecore Console** — localhost FastAPI + React UI. 3D graph visualization of the corpus, recent activations as the agent retrieves, drag-to-pin layout, UMAP-3D embedding-space toggle, and read-only operational stats. Launch with `daecore console`.
- **Latency layer** — vocabulary preflight short-circuits short queries with no corpus-term overlap (saves the full ~100-250ms pipeline); reranker early-exit skips the cross-encoder when no candidate has reasonable dense affinity. Both fail open.
- **Agentic maintenance + evidence** — `daecore memory maintain` gives MCP-aware agents a report-only memory health check; it is dev-only in default help and `--apply-safe` writes generated artifacts only. `daecore report explain` returns retrieval provenance for queries and W3C PROV-style generated-memory provenance for `mem_*` ids, so agents and operators can verify context before relying on it.
- **Adaptive generated memory** — MCP `remember`, CLI `daecore remember`, `daecore brief`, and `daecore memory ...` add short / long memory records to one installation-global SQLCipher `store.enc` authority under the Daecore home. Generated and imported memory is global under every corpus workspace pin; `workspace_id` is provenance only. `remember` acknowledges only after the canonical record and encrypted projection obligation commit together with FULL durability. Memories decay over time, useful recalls reinforce strength and half-life, burst intake enters overload probation, coactivation writes durable graph edges, generated-memory conflicts can emit agent reasoning packets for any MCP-aware agent to resolve, deterministic auto-resolution remains available, and repeated graph clusters can synthesize long-term candidates without mutating canonical source docs.
- **Cross-runtime native memory import** — `daecore install` discovers dedicated Claude Code and Codex native-memory directories, asks for consent, and imports known memory files with explicit imported provenance. The importer skips tables of contents, rollout summaries, skills, extensions, binaries, unknown filenames, and oversized files. Imported files are normalized through the universal parser, then stored as generated-memory records with parser/chunk metadata, generated-memory byte budgets, and Layer 4 scanner labels. The daemon reconciles consented sources at startup, after native-file events, and periodically; `daecore memory sync-native` remains the explicit reconciliation and consent surface. Removed native chunks are archived immediately and hard-pruned after three days unless the native source reappears first. Native imports are consumed through generated-memory recall; they are not embedded into the corpus index during import.
- **Portable memory export/import** — `daecore store export --format portable FILE` is the cross-machine generated-memory path. It produces an inspectable tar.gz with the global store's records, events, edges, bindings, conversations, and audit log after TTY confirmation and keychain re-authentication. `daecore store import archive FILE` restores and refreshes the index; `--force` is required before replacing a non-empty global memory store and does not delete unrelated project-scoped audit stores.
- **Full same-host backup/restore** — `daecore store backup DIR` snapshots the currently served index generation with an encryption-preserving SQLite/SQLCipher copy and takes coherent SQLCipher online snapshots of encrypted stores without decrypting them. `daecore store restore DIR` holds the installation maintenance boundary, restores the index as a verified generation, refuses to replace non-empty memory without `--force`, rolls back pointer/marker/index/memory state if any step fails, and requires explicit key-migration confirmation for cross-machine full restore. If automatic rollback itself fails, the recovery snapshot is retained and its path is reported instead of being deleted.
- **Operator memory inspection** — `daecore report inspect record MEMORY_ID` displays a generated-memory record, metadata, linked records, coactivation edges, and lifecycle events. The shortcut `daecore report inspect MEMORY_ID` is also accepted. Inspection is CLI-only, not exposed through MCP, and writes an `inspect_invoked` audit event under the Daecore home.
- **Recoverable forget** — `daecore store forget --workspace WORKSPACE`, `--before DATE`, and `--all` schedule generated-memory deletion after a 24-hour delay with exact typed confirmation. `daecore store forget --status` lists pending operations, `--cancel ID` aborts during the delay window, and `daecore store recover --from SNAPSHOT` restores an executed pre-forget snapshot within the 30-day recovery window. Forget is CLI-only and not exposed through MCP.
- **Security defaults** — model id allow-list, `[[sources]]` repo-root containment, MCP write-tool guard (`refresh_archive` requires `DAECORE_MCP_ALLOW_REFRESH=1`), native MCP tool deadlines (`DAECORE_MCP_TOOL_TIMEOUT_SEC`, default 30s), schema-mismatch errors with non-destructive readers, atomic build + Windows EBUSY recovery, control-char + length / threshold / `max_results` clamps on every MCP input.
- **Local query log** — MCP recalls and `brief` calls append local NDJSON to `~/.daecore/queries.jsonl` by default so Console can show recent activations and coverage. Nothing is sent to a service. Disable writes with `DAECORE_QUERY_LOG=0`, override the path with `DAECORE_QUERY_LOG_PATH`, and clear from Console settings or `daecore report observability reset` when needed.
- **Agent-use policy and conversation receipts** — server instructions and managed Claude, Codex, Cursor, Copilot, and AGENTS surfaces render one versioned policy for intent routing, bounded query repair, authoritative memory preflight, and memory lifecycle choices. Receipt-capable hosts establish bounded orientation once at SessionStart and reuse a content-free keyed receipt across retry, resume, and supported compaction. Raw host session identifiers, prompts, queries, retrieved content, and memory content are never stored in receipt state.
- **Event semantic conventions** — `mcp_events.jsonl`, `daemon_events.jsonl`, `reindex_events.jsonl`, `queries.jsonl`, and the Archon audit log share a checked event-name registry and lightweight payload validation. Runtime writers drop unknown event names for known Daecore logs, and `daecore verify events --home ~/.daecore` lints existing logs for CI or operator checks. Conversation receipts are bounded materialized state, not an event stream.
- **Operational repair helpers** — `daecore runtime hosts` detects MCP host config drift by default (`--apply` rewrites supported drifted configs), `daecore store relocate --to PATH` moves Daecore state off virtualized filesystems, and the launcher enforces an overall daemon spawn budget so broken auto-spawns fail with an explicit action hint.

## Why this exists

Long-running coding sessions accumulate hard-won knowledge: bug post-mortems, architectural decisions, governance rules, and how-tos. That knowledge often lives in markdown files that agents do not read automatically. Daecore makes those files queryable through MCP so the agent can retrieve the relevant decision or lesson before repeating old work.

Daecore indexes that markdown corpus, exposes it to your agent through MCP
tool calls, and applies observed source-file changes while the default-on live
watcher is healthy. The explicit `daecore refresh` command remains the
synchronization and rebuild escape hatch, and `daecore doctor` reports watcher
health. Drop-in via `.mcp.json`; no cloud, no API keys, no recurring cost at
query time.

## How Daecore compares

| | mem0 | LlamaIndex | Continue / Cursor `@codebase` | Obsidian | **Daecore** |
|---|---|---|---|---|---|
| Local-only by default | partial | no | no (cloud) | yes | **yes** |
| Markdown-first | no | no | code-first | yes | **yes** |
| Fixed intent-routed MCP recall | no | no | no | no | **yes** |
| Structure-aware parsers | no | partial | no | no | **yes (4 built-in)** |
| Localhost observability UI | no | no | opaque indexes | no MCP | **yes (Console)** |
| Single-user corpus assumption | yes | no | no | yes | **yes (by design)** |

None of those rows alone is novel. The combination — local, structure-aware, intent-routed recall, observable — is what Daecore is for.

## Install

```bash
pipx upgrade --install daecore  # install the seed, or update it when present
daecore update                   # converge the managed side-by-side runtime
daecore install --host detected --yes  # resolve detected hosts, then bootstrap
```

The three commands are safe to rerun as one bootstrap block. An unchanged
published runtime makes `daecore update` a true no-op, and an already-ready
workspace makes `daecore install` verify and skip current work. Keep the
`daecore update` step: running `pipx upgrade --install` changes the seed environment, while the
managed runtime used by Daecore hosts changes only through the side-by-side
updater. If an in-place package refresh has already replaced the runtime files,
install safely replaces an ownership-proven stale daemon before proving MCP
readiness. Re-running the same installed artifact leaves the serving daemon and
unchanged durable state alone. A bare `daecore update` checks PyPI for the newest
stable release and may cross a major-version boundary because the command itself
is the operator's approval. To install from a reviewed local checkout instead,
run `daecore update --source <local-tree>`.

`--yes` approves the same already-resolved binary install plan as an
interactive yes. It does not select newly detected Claude/Codex memory
sources; use `--confirm-detected` only when every detected source should be
imported. Install finishes as `ready`, `memory-ready`, or `partial` after a
live daemon + MCP readiness check rather than treating exit alone as proof.

Language note: v1 defaults are English-focused (`Alibaba-NLP/gte-modernbert-base`
embedder and `daecore/gte-reranker-modernbert` reranker). Non-English
corpora can be indexed, but semantic recall quality is not a supported
baseline; configure and evaluate a multilingual model before relying on it.

<details>
<summary>GPU acceleration and reranking</summary>

ONNX Runtime CPU, DirectML, and CUDA wheels share the same import
namespace. `fastembed` declares a dependency on the CPU package name, so
Daecore keeps the base install CPU-safe. The registered reranker has two fixed
GPU realizations: FP16 on CUDA and correctness-checked FP32 on DirectML. CUDA
is provider-only. DirectML explicitly adds CPU for the fixed graph's required
shape/control nodes while DirectML owns the substantive compute. A sustained
slow DirectML full-window path warns once but stays active. `daecore install
--host detected --yes` selects a supported runtime when none is working;
`doctor --fix --yes` applies the same repair later without replacing a healthy
DirectML or CUDA provider.

```bash
pipx upgrade --install daecore
daecore update

# Choose one only when intentionally changing providers:
daecore update --accelerator dml   # Windows DirectML
daecore update --accelerator cuda  # NVIDIA CUDA
```

Bare `daecore update` preserves the provider the active runtime actually
serves. The explicit accelerator commands build a fresh candidate, execute a
provider smoke graph in a fresh process, and switch only after it passes.

</details>

<details>
<summary>Local-only Daecore home</summary>

Daecore stores generated memory and daemon/runtime state under
`~/.daecore` by default. `daecore install` refuses network filesystems,
cloud-backed reparse points, and paths whose safety cannot be verified.
It also flags names associated with sync providers such as OneDrive,
Dropbox, or Google Drive because those layers can break the file
consistency guarantees Daecore relies on.

Move `DAECORE_HOME` to a local-only path before install. The
`--force-virtualized-fs` option overrides only the folder-name advisory;
it never overrides a network, cloud-tagged, unknown, or indeterminate
filesystem. Doctor keeps reporting the persistent
`fs_virtualization_acknowledged` warning after an advisory override.

</details>

<details>
<summary>Backups: portable memory and same-host full restore</summary>

Use `daecore store export --format portable memory-archive` as the supported
cross-machine backup for generated memory. It writes a tar.gz archive
containing the global store's records, events, edges, bindings,
conversations, and audit log after TTY confirmation and keychain
re-authentication. The archive intentionally excludes the retrieval index,
daemon pidfiles, model caches, and runtime sidecars.

Restore with:

```bash
daecore store import archive memory-archive
```

Import refuses to replace a non-empty memory store unless you pass
`--force`. After a successful import, Daecore runs `daecore refresh`
so the local index is rebuilt under the destination config. Import restores
its exact pre-operation destination snapshot on failure or interruption. If
that automatic rollback fails, the snapshot is preserved and its path is
reported for operator recovery.

Use `daecore store backup daecore-backup/` when you need a same-host full
snapshot of the served index generation and canonical generated memory. The
backup preserves index encryption and takes pinned SQLCipher online snapshots
of encrypted `store.enc` files without decrypting them. Staged stores are
published only after checkpoint, cipher-integrity, and semantic table-digest
checks. Restore with:

```bash
daecore store restore daecore-backup/
```

Restore holds the external maintenance lease and installation daemon lock and
refuses to replace existing generated memory unless you pass `--force`. If the
full backup was created on another machine, restore
requires `--confirm-key-migration` after the local encryption keys have
been migrated. Restore snapshots the destination files first and rolls
them back if any memory or index restore step fails. The current runtime
preserves that recovery snapshot and reports its path if automatic rollback
itself fails. It restores backup schema 2 only; create a new backup after the
current runtime upgrade. Older archive schemas are intentionally unsupported.

Do not use `cp -r ~/.daecore/` as a backup. That directory can contain
host-specific runtime state, SQLite WAL sidecars, model artifacts, and
files being written concurrently.

</details>

## 90-second quickstart

```bash
cd your-project/
pipx upgrade --install daecore  # safe for first install and later updates
daecore update                  # no-op when the managed runtime is current
daecore install --host detected --yes  # verifies and skips already-current work
daecore search "how to handle webhook signatures"
daecore console               # open Daecore Console in the browser
```

`daecore install` runs the normal bootstrap path. It autodetects the
source layout when `daecore.toml` is missing; repos with a `docs/`
folder are indexed automatically via the built-in default config.
A `daecore.toml` can be added at any time to pin sources, parser options, or
corpus retrieval posture; see [`docs/configuring.md`](docs/configuring.md).

`ready` means daemon, MCP, and a populated corpus index were verified.
`memory-ready` means daemon, MCP, and generated memory are usable but no
indexed corpus is available yet. `partial` names deliberate operator-selected
skips; a required step or readiness-proof failure reports `failed` instead.

See [`docs/quickstart.md`](docs/quickstart.md) for the longer walkthrough and [`docs/ai-workflow-template.md`](docs/ai-workflow-template.md) for optional source-layout patterns that make recall easier to maintain.

## Wire into an MCP host

Add to your project's `.mcp.json`:

```json
{
  "mcpServers": {
    "daecore": {
      "command": "daecore-mcp"
    }
  }
}
```

Restart your MCP host. The MCP recall surface is fixed and hand-built: `recall_risks`, `recall_decisions`, `recall_constraints`, `recall_mechanism`, `recall_procedure` (facet-routed over stamped content), `recall_timeline` (date-ordered topic evolution), `recall_history` (zero-query recency browse over corpus + written + imported memory, derived excluded), `recall_memory` (generated adaptive memory), plus `remember`, `brief`, `health`, guarded maintenance tools, and read-only `daecore://...` inventory resources. Memory-bearing recalls include visibly labeled candidates unless the caller passes `include_candidates=false`. Adding a `[[sources]]` entry to `daecore.toml` controls what gets indexed — it does not create a new tool.

The MCP write surface is intentionally narrow. `remember` writes generated memory to the portable user-home store; conflict tools write lifecycle events; `refresh_archive` rebuilds the corpus index and defaults to refusing the call unless `DAECORE_MCP_ALLOW_REFRESH=1` is set in the environment that launches the MCP server. CLI `daecore refresh` is unaffected — that path runs as the user, not the agent.

## CLI commands

| Command | Purpose |
|---|---|
| `daecore install (--host NAME ... \| --host detected \| --plan FILE) [--yes] [--confirm-detected]` | Bootstrap config, models, host setup, workspace intake (`absorb`), refresh, and doctor; verifies daemon + MCP before reporting readiness |
| `daecore runtime warm` | Stage and verify the configured embedder and reranker bundles; the default reranker is a ~300 MB CUDA model |
| `daecore setup` | Wire Daecore into agent hosts — user-scope by default (`~/.claude`, `~/.codex`, `~/.cursor`); `--scope project` for an in-repo install |
| `daecore refresh [--all [--cold]]` | Re-index the current workspace with inference reuse; `--all`/`--global` rebuilds every registered workspace, and `--cold` forces that global build to recompute facets and vectors without resuming a candidate |
| `daecore store export --format portable FILE` | Export a portable generated-memory archive |
| `daecore store import archive FILE [--force]` | Restore a portable generated-memory archive and refresh the index |
| `daecore store backup DIR [--force]` | Create a coherent same-host backup directory |
| `daecore store restore DIR [--force] [--confirm-key-migration]` | Restore a full backup directory |
| `daecore report inspect record MEMORY_ID [--format json]` | Inspect a generated-memory record with metadata, related records, edges, events, and an audit trail |
| `daecore memory sync-native [--confirm-detected]` | Resynchronize consented Claude/Codex native-memory files into generated memory |
| `daecore store forget --workspace WORKSPACE \| --before DATE \| --all` | Schedule generated-memory deletion after exact typed confirmation and a 24-hour delay |
| `daecore store forget --status [ID]` / `daecore store forget --cancel ID` | List or cancel pending forget operations |
| `daecore store recover --from SNAPSHOT` | Restore an executed pre-forget snapshot within the recovery window |
| `daecore search QUERY` | Ad-hoc retrieval against the index |
| `daecore report stats` | Index health snapshot |
| `daecore report ingestion [--workspace ID] [--path PATH] [--json]` | Verify the current generation's stored ingestion report and inspect filtered discovery, admission, and parser evidence |
| `daecore report near-dup-shadow [--events N]` | Content-free report over the near-duplicate shadow capture sink: gate decision counts, cosine distribution, producer stratification |
| `daecore doctor` | Run a findings-first health check over install/runtime, filesystem, MCP, index, and memory-store state; exits 1 on a blocking issue or required activation |
| `daecore uninstall [--yes] [--purge --confirm-purge PURGE]` | Remove host wiring and the system while preserving the encrypted memory bundle; purge requires typed intent |
| `daecore console` | Launch Daecore Console (localhost FastAPI + React UI) |
| `daecore report explain QUERY` | Show retrieval provenance and the evidence contract for each hit |
| MCP `brief(QUERY)` | Compose canonical corpus hits plus lifecycle-gated generated memory for agents |
| `daecore remember TEXT` | Write or reinforce generated short / long memory |
| `daecore brief QUERY` | Build an agent memory brief and reinforce included memories |
| `daecore memory search QUERY` | Search adaptive generated memory records |
| `daecore memory decay [--apply]` | Preview or apply adaptive forgetting |
| `daecore memory synthesize [--apply]` | Create long-term candidates from repeated coactivation; hidden from default memory help |
| `daecore memory graph [--format json]` | Inspect durable coactivation edges and memory clusters |
| `daecore memory budget [--format json]` | Report active caps, bytes, edge counts, and archive candidates |
| `daecore memory compact [--apply]` | Dry-run or apply synthesis plus low-value archive compaction |
| `daecore memory bootstrap-golden [--output FILE]` | Derive a starter memory golden set from current generated-memory records; hidden from default memory help |
| `daecore memory eval --golden FILE [--min-recall-at-k N] [--max-forbidden-hit-rate N] [--max-stale-hit-rate N]` | Score generated-memory recall, suppression, MRR/NDCG, and lifecycle leakage; hidden from default memory help |
| `daecore memory baseline --golden FILE [--output FILE]` | Save a pre-training memory baseline with eval gates, store snapshot, and training-readiness counts; hidden from default memory help |
| `daecore memory capture-context --golden FILE --output FILE` | Capture live `brief`-equivalent JSON bundles; hidden from default memory help |
| `daecore memory eval-context --golden FILE --bundle FILE` | Score saved `brief(..., format="json")` bundles for corpus-first channel ordering and memory-noise failures; hidden from default memory help |
| `daecore memory export-training [--dataset] [--output FILE]` | Export validated memory lifecycle labels, deterministic splits, and an optional manifest for future retriever/reranker tuning; hidden from default memory help |
| `daecore memory maintain --format json` | Agent-facing memory health report; hidden from default `--help`; `--apply-safe` writes generated artifacts only |

Set `DAECORE_SHOW_DEV=1` to include hidden developer/diagnostic verbs in
top-level help and hidden eval/curation verbs in `daecore memory --help`.
Hidden verbs remain callable by name.

Memory-specific model work should start with `daecore memory bootstrap-golden`, then `daecore memory baseline --golden ... --output eval/memory_baseline.json`, then `daecore memory export-training --dataset`. The eval output includes recall@k, MRR@k, NDCG@k, forbidden/stale/overload/candidate hit rates, per-type breakdowns, and gate pass/fail status. The dataset export is intended for retriever/reranker tuning.

Agents that need both durable corpus evidence and generated memory should prefer MCP `brief`. It keeps corpus and generated memory as separate channels, filters overload-flagged memories, and exposes each result's origin, standing, governance, and lifecycle labels instead of inventing a cross-channel authority score. The corpus section renders first for inspection, but results are evidence rather than a forced cross-channel ranking. Use `brief(..., format="json")` plus `daecore memory eval-context` to measure corpus-first channel ordering and memory-noise cases.

Recommended agent loop: before non-trivial planning, review, debugging, or implementation, call `brief` or a targeted recall tool (`recall_risks`, `recall_decisions`, `recall_constraints`, `recall_mechanism`, `recall_procedure`, or `recall_timeline`). During work, prefer targeted recalls over broad fan-out when the intent is clear. After discovering a durable reusable trap, pattern, decision, constraint, observation, or handoff state, call `remember`; generated memories enter lifecycle gates as lower-trust candidates and either earn recall strength or decay. If generated memory conflicts with canonical corpus evidence, investigate evidence, recency, and provenance. If the memory is wrong or stale, call `supersede_memory` to retire or replace it (reversible at any time via `revert_correction`); to fold several duplicate or fragment memories into one corrected record, call `merge_memories` (one atomic, reversible N→1 consolidation). If certainty is insufficient to supersede, call `annotate_memory` with class `conflicts_with` and put the canonical chunk id in `evidence_refs` to record the disagreement as a non-mutating signal without disposing the memory.

The checked-in context-composition baseline lives in `eval/fixtures/memory_context/golden.jsonl`, `eval/fixtures/memory_context/bundles.baseline.json`, and `eval/fixtures/memory_context/baseline.json`. Treat it as a small regression fixture for the composer, not as a broad model-quality benchmark. To get live metrics from the current index/store, run `daecore memory capture-context --golden eval/fixtures/memory_context/golden.jsonl --output eval/memory_context_live.json`, then `daecore memory eval-context --golden eval/fixtures/memory_context/golden.jsonl --bundle eval/memory_context_live.json`.

## Universal parser

Daecore's parser is fully automatic. There is no `parser =` field for users to set — shape detection runs at index time and requires no configuration. Each file's structure is classified and chunked accordingly.

The detected shapes (informational; not user-configurable) are:

| Detected shape | What it looks like |
|---|---|
| `dated_entries` | Date-stamped bullet logs: `- TYPE (YYYY-MM-DD): body` (e.g. lessons files) |
| `dated_incidents` | Dated `## YYYY-MM-DD - Title` headings with `- **Label:**` sub-bullets (e.g. error/incident logs) |
| `titled_sections` | H1 doc-title + H2 sections, with optional YAML frontmatter (e.g. ADRs) |
| `sections` | Generic `## H2` markdown (e.g. operational runbooks) |
| `jsonl_records` | `.jsonl` files — one record per line |
| `plaintext_blocks` | `.txt` and unrecognised formats — paragraph-chunked |

The only per-source tunables that affect chunking behaviour are `reconstitute` (merges sibling bullets of a dated-incident entry into one chunk at retrieval) and `[sources.parser_options] labels = [...]` (restricts which `TYPE` values are indexed for dated-entry files). See [`docs/configuring.md`](docs/configuring.md) for details.

See [`docs/ai-workflow-template.md`](docs/ai-workflow-template.md) for optional corpus-layout patterns: the four logical shapes a maintained AI knowledge corpus often contains and why splitting them improves retrieval quality.

## Architecture (one-paragraph)

Local corpus → parser → a shared SQLCipher + sqlite-vec + FTS5 index generation selected by an atomic pointer. Query routes through hybrid BM25 + dense fusion (RRF or TM2C2), then the default-on cross-encoder reranker when CUDA is available; `DAECORE_RERANK_MODE=off` disables it, and unavailable CUDA preserves fusion order with a warning. Every index generation uses a domain-separated installation key. Generated memory is canonical in one installation-global SQLCipher `store.enc` database and projected into the shared index. Default embedder: `Alibaba-NLP/gte-modernbert-base`. Default reranker: `daecore/gte-reranker-modernbert`. Both defaults are English-focused and swappable per config.

Full details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Documentation tree

| Doc | What it covers |
|---|---|
| [`docs/quickstart.md`](docs/quickstart.md) | Fastest path from zero to first useful query |
| [`docs/cli-approvals.md`](docs/cli-approvals.md) | `--yes`, typed purge intent, dry-run, and install readiness contracts |
| [`docs/ai-workflow-template.md`](docs/ai-workflow-template.md) | Optional source-layout patterns — four logical shapes, archive-rotation threshold |
| [`docs/configuring.md`](docs/configuring.md) | Every `daecore.toml` field, every parser option, every env var |
| [`docs/troubleshooting.md`](docs/troubleshooting.md) | Cryptic-error → fix table |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Durable architecture description |
| [`LIMITATIONS.md`](LIMITATIONS.md) | Explicit non-goals — single-user, English-focused default models, ~50K-100K chunk practical ceiling, Markdown-only live watching |

## At-rest encryption

SQLCipher is a base runtime dependency, and generated memory plus every
retrieval-index generation are encrypted unconditionally. There is no
plaintext storage mode or encryption toggle. The memory authority uses a fixed
installation-global derivation; the shared index uses a separate global
derivation from the same operator master key. `remember` commits the canonical
record and a payload-free projection outbox entry atomically, so no plaintext
application write queue is required. A missing or wrong key starts a locked
diagnostic/control plane and refuses content-bearing tools and resources.
Retired plaintext-store artifacts are reported and refused, never opened as a
second backend. Daemon control state and local query/event logs remain
plaintext and are not part of the memory/index encryption claim. Operators
retain control via `daecore store export --format portable` (a decrypted,
inspectable archive with TTY confirmation and keychain re-authentication) and
`daecore store backup` (a same-host encrypted backup). No data leaves the
machine; the operator's keychain is the trust root.

## License

[Apache-2.0](LICENSE).
