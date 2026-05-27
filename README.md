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
> held-out queries — 179 currently scored after substring resolution;
> 30 pending golden-set refresh); **recall@10 = 0.95**, 95% bootstrap
> CI [0.92, 0.97], on the hybrid_rerank evaluation pipeline. Runtime
> recall defaults to hybrid fusion; cross-encoder rerank is opt-in via
> `DAECORE_RERANK_MODE` when ranking latency is worth the cost.
> The `engineering-kb` template that ships with `daecore init` uses
> similar source-layout patterns. The corpus itself is not distributed;
> the optional layout guide is open and reproducible — see
> [`docs/ai-workflow-template.md`](docs/ai-workflow-template.md).

## What's in the box

- **Hybrid retrieval pipeline** — BM25 (FTS5) + dense (sqlite-vec) + RRF / TM2C2 fusion, with optional cross-encoder rerank via `DAECORE_RERANK_MODE`, all local. SQLite single-file index. Full refreshes reuse unchanged embeddings through a content-hash cache; `daecore refresh --incremental` applies source-file deltas when you want a fast opt-in update. No cloud, no API keys, no recurring cost at query time.
- **Per-source MCP tools** — `recall_lessons`, `recall_decisions`, `recall_runbooks`, … auto-generated from your `[[sources]]` blocks. The agent calls the tool whose name matches the question's shape, not a generic `search()`. `parser = "auto"` is the normal default, so users do not need to pre-format docs before indexing.
- **Daecore Console** — localhost FastAPI + React UI. 3D graph visualization of the corpus, recent activations as the agent retrieves, drag-to-pin layout, UMAP-3D embedding-space toggle, and read-only operational stats. Launch with `daecore ui`.
- **`daecore eval`** — recall@k, MRR, nDCG, hit@k, covers_all@k against a JSONL golden set with 95% bias-corrected accelerated bootstrap CIs. Three pipelines compared (`dense` / `hybrid` / `hybrid_rerank`). `schema_version=1` JSON or markdown report.
- **LoRA bundle support** — load local embedder or reranker bundles via `DAECORE_LORA_ONNX_DIR` / `DAECORE_LORA_RERANKER_DIR`, and distribute verified bundles with `daecore pull` / `daecore publish`. The trainer itself is not packaged in the current wheel.
- **`daecore pull` / `daecore publish`** — distribute LoRA bundles via GitHub Releases with SHA256 hash-pinning and a held-out lift gate (`daecore publish` refuses to write the manifest below +3pp recall@10 over the base model). Trust chain: TLS to github.com authenticates the release API response; the fetched manifest's `sha256` entries authenticate every bundle file. Mismatched or partial pulls fail closed into a `.rejected/` sibling for forensics. For strongest provenance, use immutable version tags and verify the recorded corpus / golden-set digests. Pull-source allow-list defaults to `tuan-hg`.
- **Latency layer** — vocabulary preflight short-circuits short queries with no corpus-term overlap (saves the full ~100-250ms pipeline); reranker early-exit skips the cross-encoder when no candidate has reasonable dense affinity. Both fail open.
- **Agentic maintenance + evidence** — `daecore maintain` gives MCP-aware agents a report-only memory health check; it is dev-only in default help and `--apply-safe` writes generated artifacts only. `daecore explain` returns retrieval provenance for queries and W3C PROV-style generated-memory provenance for `mem_*` ids, so agents and operators can verify context before relying on it.
- **Adaptive generated memory** — MCP `remember`, CLI `daecore remember`, `daecore brief`, and `daecore memory ...` add working / short / long memory records under the Daecore home. Legacy plaintext homes use `~/.daecore/memory/`; encrypted homes use per-project SQLCipher `store.enc` files. Memories decay over time, useful recalls reinforce strength and half-life, burst intake enters overload probation, coactivation writes durable graph edges, generated-memory conflicts can emit agent reasoning packets for any MCP-aware agent to resolve, deterministic auto-resolution remains available, and repeated graph clusters can synthesize long-term candidates without mutating canonical source docs.
- **Cross-runtime native memory import** — `daecore install` discovers dedicated Claude Code and Codex native-memory directories, asks for consent, and imports known memory files as lower-confidence Daecore generated memory with provenance metadata. The importer skips tables of contents, rollout summaries, skills, extensions, binaries, unknown filenames, and oversized files. Imported files are normalized through the universal parser, then stored as generated-memory records with parser/chunk metadata, generated-memory byte budgets, and Layer 4 scanner labels. `daecore memory sync-native` manually resynchronizes consented sources; when live reindex is enabled, the daemon also watches consented native-memory dirs, runs a daily native sync, and syncs new, changed, or removed native chunks. Removed native chunks are archived immediately and hard-pruned after three days unless the native source reappears first. Native imports are consumed through generated-memory recall; they are not embedded into the SQLite corpus index during import.
- **Portable memory export/import** — `daecore export --format portable FILE` is the cross-machine generated-memory path. Plaintext homes export records-only JSONL with local paths tokenized; encrypted homes export an inspectable tar.gz with per-project records, events, edges, bindings, and conversations after TTY confirmation and keychain re-authentication. `daecore import FILE` restores and refreshes the index; `--force` is required before replacing a non-empty memory store, and encrypted force-import replaces stale destination projects that are absent from the archive.
- **Full same-host backup/restore** — `daecore backup DIR` snapshots the SQLite index with SQLite's online backup API, copies plaintext generated-memory JSONL under the memory-store lock or encrypted per-project `store.enc` files without decrypting them, and includes the app-level write-ahead log so acknowledged pending writes survive restore. `daecore restore DIR` refuses to replace non-empty memory without `--force`, rolls back destination files if any restore step fails, and requires explicit key-migration confirmation for cross-machine full restore.
- **Operator memory inspection** — `daecore inspect record MEMORY_ID` displays a generated-memory record, metadata, linked records, coactivation edges, and lifecycle events. The shortcut `daecore inspect MEMORY_ID` is also accepted. Inspection is CLI-only, not exposed through MCP, and writes an `inspect_invoked` audit event under the Daecore home.
- **Recoverable forget** — `daecore forget --scope SCOPE`, `--before DATE`, and `--all` schedule generated-memory deletion after a 24-hour delay with exact typed confirmation. `daecore forget --status` lists pending operations, `--cancel ID` aborts during the delay window, and `daecore recover --from SNAPSHOT` restores an executed pre-forget snapshot within the 30-day recovery window. Forget is CLI-only and not exposed through MCP.
- **Security defaults** — model id allow-list, `[[sources]]` repo-root containment, MCP write-tool guard (`refresh_archive` requires `DAECORE_MCP_ALLOW_REFRESH=1`), native MCP tool deadlines (`DAECORE_MCP_TOOL_TIMEOUT_SEC`, default 25s), schema-mismatch errors with non-destructive readers, atomic build + Windows EBUSY recovery, control-char + length / threshold / `max_results` clamps on every MCP input.
- **Local query log** — MCP recalls and `prepare_*` calls append local NDJSON to `~/.daecore/queries.jsonl` by default so Console can show recent activations and coverage. Nothing is sent to a service. Disable writes with `DAECORE_QUERY_LOG=0`, override the path with `DAECORE_QUERY_LOG_PATH`, and clear from Console settings when needed.
- **Event semantic conventions** — `mcp_events.jsonl`, `daemon_events.jsonl`, `reindex_events.jsonl`, `queries.jsonl`, the Archon audit log, and `adoption-ledger.jsonl` share a checked event-name registry and lightweight payload validation. Runtime writers drop unknown event names for known Daecore logs, and `daecore verify-events --home ~/.daecore` lints existing logs for CI or operator checks.
- **Operational repair helpers** — `daecore hosts align` detects MCP host config drift, `daecore relocate-home --to PATH` moves Daecore state off virtualized filesystems, and the launcher enforces an overall daemon spawn budget so broken auto-spawns fail with an explicit action hint.

## Why this exists

Long-running coding sessions accumulate hard-won knowledge: bug post-mortems, architectural decisions, governance rules, and how-tos. That knowledge often lives in markdown files that agents do not read automatically. Daecore makes those files queryable through MCP so the agent can retrieve the relevant decision or lesson before repeating old work.

Daecore indexes that markdown corpus once, exposes it to your agent through MCP tool calls, and self-refreshes when the underlying files change. Drop-in via `.mcp.json`; no cloud, no API keys, no recurring cost at query time.

## How Daecore compares

| | mem0 | LlamaIndex | Continue / Cursor `@codebase` | Obsidian | **Daecore** |
|---|---|---|---|---|---|
| Local-only by default | partial | no | no (cloud) | yes | **yes** |
| Markdown-first | no | no | code-first | yes | **yes** |
| Per-source MCP tools | no | no | no | no | **yes** |
| Structure-aware parsers | no | partial | no | no | **yes (4 built-in)** |
| Localhost observability UI | no | no | opaque indexes | no MCP | **yes (Console)** |
| Local LoRA bundle support | no | no | no | no | **yes** |
| Hash-pinned bundle distribution | n/a | n/a | n/a | n/a | **yes (`daecore pull`)** |
| Held-out eval harness w/ bootstrap CIs | no | partial | no | no | **yes (`daecore eval`)** |
| Single-user corpus assumption | yes | no | no | yes | **yes (by design)** |

None of those rows alone is novel. The combination — local, structure-aware, per-source-tooled, observable, fine-tuneable — is what Daecore is for. `daecore pull` plumbing is shipped; the first community-curated starter LoRA bundle lands when a suitable public corpus is available.

## Install

```bash
pipx install daecore
daecore install --yes  # one-shot: config + warm + setup + refresh + doctor
```

Language note: v1 defaults are English-focused (`BAAI/bge-base-en-v1.5`
embedder and `jinaai/jina-reranker-v1-turbo-en` reranker). Non-English
corpora can be indexed, but semantic recall quality is not a supported
baseline; configure and evaluate a multilingual model before relying on it.

<details>
<summary>GPU acceleration for cold rebuilds</summary>

ONNX Runtime CPU, DirectML, and CUDA wheels share the same import
namespace. `fastembed` declares a dependency on the CPU package name, so
Daecore keeps the base install CPU-safe. `daecore install --yes` switches
GPU-capable machines before refresh starts; `doctor --fix --yes` runs the
same remediation when you diagnose an existing install.

```bash
pipx install daecore
daecore install --yes                  # installs DirectML/CUDA before refresh
```

Manual equivalent:

```bash
python -m pip install onnxruntime
python -m pip install --force-reinstall --no-deps onnxruntime-directml
# Linux/NVIDIA: use onnxruntime-gpu for the second command instead.
```

</details>

<details>
<summary>Local-only Daecore home</summary>

Daecore stores generated memory and daemon/runtime state under
`~/.daecore` by default. `daecore install` refuses to run when that home
is under a known virtualized filesystem such as OneDrive, Dropbox, or
Google Drive because those layers can break the file consistency
guarantees Daecore relies on.

Move `DAECORE_HOME` to a local-only path before install. If you
deliberately accept the data-integrity risk, pass
`--force-virtualized-fs`; doctor will keep reporting the persistent
`fs_virtualization_acknowledged` warning for that home.

</details>

<details>
<summary>Backups: portable memory and same-host full restore</summary>

Use `daecore export --format portable memory-archive` as the supported
cross-machine backup for generated memory. Plaintext homes write
records-only JSONL and replace local absolute paths with portable
tokens. Encrypted homes write a tar.gz archive containing per-project
records, events, edges, bindings, and conversations after TTY
confirmation and keychain re-authentication. Both formats intentionally
exclude the SQLite index, daemon pidfiles, model caches, and runtime
sidecars.

Restore with:

```bash
daecore import memory-archive
```

Import refuses to replace a non-empty memory store unless you pass
`--force`. A non-empty App-WAL write queue also counts as existing
memory: forced import clears the queue so stale acknowledged writes
cannot replay into the imported store. After a successful import,
Daecore runs `daecore refresh` so the local index is rebuilt under
the destination config.

Use `daecore backup daecore-backup/` when you need a same-host full
snapshot, including the SQLite index, generated memory, and pending
app-WAL writes. On encrypted homes the backup copies encrypted
`store.enc` files without decrypting them. Restore with:

```bash
daecore restore daecore-backup/
```

Restore refuses to replace existing generated memory unless you pass
`--force`. If the full backup was created on another machine, restore
requires `--confirm-key-migration` after the local encryption keys have
been migrated. Restore snapshots the destination files first and rolls
them back if any memory, index, or App-WAL restore step fails.

Do not use `cp -r ~/.daecore/` as a backup. That directory can contain
host-specific runtime state, SQLite WAL sidecars, model artifacts, and
files being written concurrently.

</details>

## 90-second quickstart

```bash
cd your-project/
pipx install daecore         # once per machine
daecore install --yes        # config + warm + setup + refresh + doctor
daecore search "how to handle webhook signatures"
daecore ui                   # open Daecore Console in the browser
```

`daecore install` runs the normal bootstrap path. It calls the same
content-aware config flow that `daecore init --auto` exposes for advanced
or diagnostic use: empty repos get starter `docs/` files, existing repos
get detected source layout plus a golden-set seed. For deterministic
config generation: `daecore init --template engineering-kb` (or any of
`default`, `js-monorepo`, `ml-research`, `obsidian-vault`, `python-package`).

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

Restart your MCP host. The MCP tools `recall_<source>` (one per `[[sources]]` block in your `daecore.toml`) plus `recall_memory`, `remember`, `prepare_brief`, `prepare_context`, `prepare_agent_context`, `health`, guarded maintenance tools, and read-only `daecore://...` inventory resources are now available.

The MCP write surface is intentionally narrow. `remember` writes generated memory to the portable user-home store; conflict tools write lifecycle events; `refresh_archive` rebuilds the corpus index and defaults to refusing the call unless `DAECORE_MCP_ALLOW_REFRESH=1` is set in the environment that launches the MCP server. CLI `daecore refresh` is unaffected — that path runs as the user, not the agent.

## CLI commands

| Command | Purpose |
|---|---|
| `daecore install [--yes]` | Happy-path bootstrap: config, model warm, host setup, refresh, and doctor |
| `daecore init [--auto] [--template]` | Advanced/diagnostic config scaffold; hidden from default `--help` but callable by name |
| `daecore warm` | Warm local cache with embedder + reranker bundles (~150 MB) |
| `daecore setup` | Wire Daecore into agent hosts (.claude/, .codex/, .cursor/, AGENTS.md) |
| `daecore refresh [--incremental]` | Re-index source files; default is a full metadata rebuild with content-hash embedding reuse, `--incremental` applies source-file deltas |
| `daecore export --format portable FILE` | Export a portable generated-memory archive |
| `daecore import FILE [--force]` | Restore a portable generated-memory archive and refresh the index |
| `daecore backup DIR [--force]` | Create a WAL-safe same-host backup directory |
| `daecore restore DIR [--force] [--confirm-key-migration]` | Restore a full backup directory |
| `daecore migrate schema-v2 [--home DIR]` | Normalize generated-memory JSONL records to the current v2 schema |
| `daecore inspect record MEMORY_ID [--format json]` | Inspect a generated-memory record with metadata, related records, edges, events, and an audit trail |
| `daecore memory sync-native [--confirm-detected]` | Resynchronize consented Claude/Codex native-memory files into generated memory |
| `daecore forget --scope SCOPE \| --before DATE \| --all` | Schedule generated-memory deletion after exact typed confirmation and a 24-hour delay |
| `daecore forget --status [ID]` / `daecore forget --cancel ID` | List or cancel pending forget operations |
| `daecore recover --from SNAPSHOT` | Restore an executed pre-forget snapshot within the recovery window |
| `daecore search QUERY` | Ad-hoc retrieval against the index |
| `daecore stats` | Index health snapshot |
| `daecore doctor` | Run health checks, including install/runtime, filesystem, MCP, index, and memory-store state; exits 1 on any FAIL |
| `daecore ui` | Launch Daecore Console (localhost FastAPI + React UI) |
| `daecore bootstrap-golden-set` | Advanced eval helper; walk H2 chunks, ask the user for surfacing questions, write `eval/golden_set.jsonl` |
| `daecore eval --golden FILE` | Score retrieval quality against a golden set with bootstrap CIs |
| `daecore explain QUERY` | Show retrieval provenance and the evidence contract for each hit |
| MCP `prepare_agent_context(QUERY)` | Compose canonical corpus hits plus lifecycle-gated generated memory for agents |
| `daecore remember TEXT` | Write or reinforce generated working / short / long memory |
| `daecore brief QUERY` | Build an agent memory brief and reinforce included memories |
| `daecore memory search QUERY` | Search adaptive generated memory records |
| `daecore memory decay [--apply]` | Preview or apply adaptive forgetting |
| `daecore memory conflicts [--format json]` | Emit structured conflict packets for the primary agent to reason over |
| `daecore memory apply-resolution --decision FILE` | Apply a primary-agent conflict decision with confidence and reasoning guardrails |
| `daecore memory resolve-conflicts [--apply]` | Auto-resolve generated-memory conflicts |
| `daecore memory synthesize [--apply]` | Create long-term candidates from repeated coactivation; hidden from default memory help |
| `daecore memory graph [--format json]` | Inspect durable coactivation edges and memory clusters |
| `daecore memory budget [--format json]` | Report active caps, bytes, edge counts, and archive candidates |
| `daecore memory compact [--apply]` | Dry-run or apply synthesis plus low-value archive compaction |
| `daecore memory bootstrap-golden [--output FILE]` | Derive a starter memory golden set from current generated-memory records; hidden from default memory help |
| `daecore memory eval --golden FILE [--min-recall-at-k N] [--max-forbidden-hit-rate N] [--max-stale-hit-rate N]` | Score generated-memory recall, suppression, MRR/NDCG, and lifecycle leakage; hidden from default memory help |
| `daecore memory baseline --golden FILE [--output FILE]` | Save a pre-training memory baseline with eval gates, store snapshot, and training-readiness counts; hidden from default memory help |
| `daecore memory capture-context --golden FILE --output FILE` | Capture live `prepare_agent_context`-equivalent JSON bundles; hidden from default memory help |
| `daecore memory eval-context --golden FILE --bundle FILE` | Score saved `prepare_agent_context(..., format="json")` bundles for canonical-precedence and memory-noise failures; hidden from default memory help |
| `daecore memory export-training [--dataset] [--output FILE]` | Export validated memory lifecycle labels, deterministic splits, and an optional manifest for future retriever/reranker tuning; hidden from default memory help |
| `daecore maintain --json` | Agent-facing memory health report; hidden from default `--help`; `--apply-safe` writes generated artifacts only |
| `daecore train` | Archived developer entry point; hidden from default `--help`; exits with guidance |
| `daecore pull NAMESPACE/NAME[@TAG]` | Fetch + verify a LoRA bundle from a GitHub Release |
| `daecore publish DIR` | Publisher-only; hidden from default `--help`; stamp `manifest.json` after a held-out lift gate |

Set `DAECORE_SHOW_DEV=1` to include hidden developer/diagnostic verbs in
top-level help and hidden eval/curation verbs in `daecore memory --help`.
Hidden verbs remain callable by name.

Memory-specific model work should start with `daecore memory bootstrap-golden`, then `daecore memory baseline --golden ... --output eval/memory_baseline.json`, then `daecore memory export-training --dataset`. The eval output includes recall@k, MRR@k, NDCG@k, forbidden/stale/overload/candidate hit rates, per-type breakdowns, and gate pass/fail status. The dataset export is intended for retriever/reranker tuning; it is not the same format as the corpus-level LoRA golden-set pipeline.

Agents that need both durable corpus evidence and generated memory should prefer MCP `prepare_agent_context`. It keeps canonical corpus and generated memory as separate channels, filters unvalidated overload/candidate memories, and labels generated memory as lower-authority context. Use `prepare_agent_context(..., format="json")` plus `daecore memory eval-context` to measure canonical-precedence and memory-noise cases.

Recommended agent loop: before non-trivial planning, review, debugging, or implementation, call `prepare_agent_context` or a targeted `recall_<source>` tool. During work, use targeted recalls instead of broad fan-out when the intent is clear. After discovering a durable reusable trap, pattern, decision, constraint, observation, or handoff state, call `remember`; generated memories enter lifecycle gates as lower-trust candidates and either earn recall strength or decay. If generated memory conflicts with canonical corpus evidence, use `flag_conflict` and then `resolve_conflict` after verification.

The checked-in context-composition baseline lives in `eval/fixtures/memory_context/golden.jsonl`, `eval/fixtures/memory_context/bundles.baseline.json`, and `eval/fixtures/memory_context/baseline.json`. Treat it as a small regression fixture for the composer, not as a broad model-quality benchmark. To get live metrics from the current index/store, run `daecore memory capture-context --golden eval/fixtures/memory_context/golden.jsonl --output eval/memory_context_live.json`, then `daecore memory eval-context --golden eval/fixtures/memory_context/golden.jsonl --bundle eval/memory_context_live.json`.

## Built-in parser

Most users can omit `parser` or leave `parser = "auto"`. Daecore detects Markdown variants, JSONL, and plain text at index time. Named parsers remain available as advanced overrides when you need to pin behavior.

| Parser | Recognises |
|---|---|
| `auto` | Universal dispatcher for common Markdown shapes, JSONL records, and plain text blocks. Default. |
| `markdown_section` | Generic `## H2` chunker. |
| `markdown_h1_h2` | `# title` + `## section` chunker. ADR-style frontmatter optional. |
| `bullet_lessons` | `- TRAP/PATTERN/REVIEW_PATTERN (date): …` form (configurable label set). |
| `bullet_errors` | `## YYYY-MM-DD - Title` + `- **Label:**` bullets. Auto-reconstitutes sibling bullets at retrieval time. |

See [`docs/ai-workflow-template.md`](docs/ai-workflow-template.md) for optional corpus-layout patterns: the four logical shapes a maintained AI knowledge corpus often contains, why those shapes help retrieval, and when pinning a named parser is worth it.

## Architecture (one-paragraph)

Markdown corpus → parser → SQLite + sqlite-vec + FTS5 single file. Query routes through hybrid BM25 + dense fusion (RRF or TM2C2), with optional cross-encoder rerank when `DAECORE_RERANK_MODE` is set, then MCP response. Default index storage path is per-repo at `<repo_root>/.daecore/index.db` (override via `[index].path` or `DAECORE_INDEX`). Generated memory lives under the Daecore home: legacy plaintext homes use `~/.daecore/memory/`, while encrypted homes use per-project `store.enc` databases. Default embedder: `BAAI/bge-base-en-v1.5`. Default reranker: `jinaai/jina-reranker-v1-turbo-en`. Both defaults are English-focused and swappable per config; `daecore/...` model ids route to local LoRA bundles or bundles fetched with `daecore pull`.

Full details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Documentation tree

| Doc | What it covers |
|---|---|
| [`docs/quickstart.md`](docs/quickstart.md) | Fastest path from zero to first useful query |
| [`docs/why-daecore.md`](docs/why-daecore.md) | What problem this solves, who should care |
| [`docs/ai-workflow-template.md`](docs/ai-workflow-template.md) | Optional source-layout patterns behind the `engineering-kb` template — four logical shapes, archive-rotation threshold, golden-set bootstrap |
| [`docs/configuring.md`](docs/configuring.md) | Every `daecore.toml` field, every parser option, every env var |
| [`docs/lora-bundles.md`](docs/lora-bundles.md) | `daecore pull` / `daecore publish`, manifest schema (`schema_version=1`), trust chain, lift-gate semantics |
| [`docs/building-a-golden-set.md`](docs/building-a-golden-set.md) | JSONL schema, minimum size, question-type taxonomy |
| [`docs/fine-tuning-lora.md`](docs/fine-tuning-lora.md) | LoRA training notes and bundle-loading guidance |
| [`docs/troubleshooting.md`](docs/troubleshooting.md) | Cryptic-error → fix table |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Durable architecture description |
| [`LIMITATIONS.md`](LIMITATIONS.md) | Explicit non-goals — single-user, English-focused default models, ~50K-100K chunk practical ceiling, markdown only |

## At-rest encryption

Encrypted canonical storage is bundled in the default install: SQLCipher is a base runtime dependency, and loaded configs default `security.encrypt_at_rest` to `true` for fresh homes. Existing plaintext homes are not silently upgraded; run `daecore migrate-to-encrypted --no-dry-run` to preserve and move their JSONL memory into per-project SQLCipher databases under `<home>/projects/<id>/store.enc`. Stores are keyed via per-project HKDF derivation from an operator master key in the OS keychain. Daemon operational state stays plaintext for transparency. Operators retain control via `daecore export --format portable` (decrypted inspectable archive with TTY confirmation and keychain re-authentication) and `daecore backup` (same-host encrypted backup that never decrypts `store.enc`). No data leaves the machine; the operator's keychain is the trust root.

## License

[Apache-2.0](LICENSE).
