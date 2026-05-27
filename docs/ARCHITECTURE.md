# Daecore — architecture


Long-term memory for MCP-aware agents: hybrid BM25 + dense retrieval over markdown corpora, adaptive generated memory under a portable user-home store, optional cross-encoder rerank, served via MCP, configured via `daecore.toml`.

This doc describes the durable shape of the system. For the user-facing
walkthrough see [`quickstart.md`](quickstart.md); for the full config
surface see [`configuring.md`](configuring.md); for what daecore does
NOT do see [`../LIMITATIONS.md`](../LIMITATIONS.md).

## Pipeline

```
markdown corpus (per daecore.toml [[sources]])
       │
       ├─ universal parser — auto-dispatches Markdown variants,
       │                     JSONL records, and plain text blocks
       ▼
   retrieval.indexer.build_index()  ← content-hash cache; cold ~2 min on DML GPU,
       │                              warm ~5s; atomic backup-and-restore on failure
       │
       └─ build_index_incremental() ← opt-in source-file delta planner for
                                      `daecore refresh --incremental`
       ▼
   SQLite + sqlite-vec + FTS5 single file
       │  default: <repo_root>/.daecore/index.db
       │  index db schema = 4      (distinct from the user-facing
       │                            `schema_version = 1` in daecore.toml)
       ▼
   retrieval.searcher.hybrid_search()  → BM25 + dense → RRF/TM2C2 fusion
       │                                 → optional graph-1hop expansion
       │                                 → optional cross-encoder rerank
       ▼
   server.py  → FastMCP stdio
                + auto-registers `recall_<source>` per [[sources]] entry
                + generated-memory write/recall tools
                + generic prepare_context / prepare_agent_context / health
                + read-only inventory resources
```

## Configuration

`daecore.toml` at the repo root drives everything. The full schema lives in
[`configuring.md`](configuring.md); a minimum example:

```toml
schema_version = 1

[[sources]]
name = "docs"
path = "docs"
recursive = true
glob = "*.md"
parser = "auto"
```

When no `daecore.toml` exists, daecore falls back to a built-in default
matching the schema above (`docs/**/*.md`, parser auto-detection).

Built-in templates ship under `<package>/templates/`:
- `default.toml`
- `python-package.toml`
- `js-monorepo.toml`
- `engineering-kb.toml`
- `ml-research.toml`
- `obsidian-vault.toml`

The normal path is `daecore install`, which delegates to content-aware
config generation when `daecore.toml` is missing. Use
`daecore init --template <name>` directly only when you need a
deterministic config scaffold, or `daecore init --auto` for diagnostic
sparse/adopt setup.

## Built-in parsers

| Name | Recognizes | Emits |
|---|---|---|
| `auto` | Markdown variants, JSONL records, and plain text blocks | dispatches to the best-fit built-in parser and records parser trace metadata |
| `bullet_lessons` | `- TYPE (date): body` bullets, configurable label set | one chunk per bullet |
| `bullet_errors` | `## YYYY-MM-DD - Title` + `- **Label:**` bullets | one chunk per bullet; `reconstitute = true` merges siblings at retrieval |
| `markdown_section` | Generic `## H2` chunker | one chunk per section + preamble |
| `markdown_h1_h2` | H1 doc-title + H2 sections + optional YAML frontmatter | one chunk per section, all carry doc title + date |

Add parsers via `@register("name")` in `daecore/parsers/`; use named parsers directly only for advanced overrides.

## MCP tool surface

Auto-registered per `[[sources]]` entry in `daecore.toml`:

- `recall_<source_name>(query, threshold, max_results)` — one per source. Per-call K contract: `max_results=K` is the cap on this single tool invocation, not on the agent's per-question budget. Cross-source orchestration is the agent's responsibility. Default `max_results=20` matches the eval framework's hit@K target so agents reading top-K see the same set evals score against.

Always present:

- `recall_memory(query, max_results, scope?)` — peer recall over the generated adaptive memory channel. Same per-call K shape as `recall_<source>`. By default, candidates are included so freshly written memories can surface and feed the distinct-query promotion gate; pass `include_candidates=false` for stricter promoted-memory-only recall. Under `[scope].mode = "strict"`, omitted `scope` is resolved to the current workspace scope; explicit `scope=` can still query another workspace, and `[scope].mode = "all"` restores cross-workspace recall. Overload-flagged memories are suppressed. Recall is itself a lifecycle event (recall_count++); the tool bypasses the result cache for this reason.
- `remember(content, types, tier?, scope?, tags?, confidence?)` — generated-memory write path for reusable traps, patterns, decisions, constraints, observations, and handoff state. Records are stamped with MCP producer attribution, scoped to the current repo by default, stored under the portable memory home, and inserted as lower-trust candidates until lifecycle gates promote them. A success response is a confirmed persistence acknowledgement; lock, disk, or fsync failures return an explicit unpersisted-write error instead of silently dropping the memory.
- `daecore export --format portable FILE` / `daecore import FILE [--force]` — cross-machine generated-memory backup path. Plaintext homes use records-only JSONL with local absolute paths tokenized. Encrypted homes use an inspectable tar.gz archive with per-project records, events, edges, bindings, and conversations, and export requires TTY confirmation plus fresh keychain re-authentication. Import refuses to overwrite existing records, project stores, or pending App-WAL entries without `--force`, replaces stale encrypted destination projects on forced restore, and runs a full `daecore refresh`.
- `daecore backup DIR [--force]` / `daecore restore DIR [--force] [--confirm-key-migration]` — same-host full backup path. Backup uses SQLite's online backup API for the index, snapshots plaintext generated-memory JSONL under the memory-store lock or encrypted per-project `store.enc` files without decrypting them, and includes the app-level WAL/tombstone files so acknowledged pending writes survive restore. Restore refuses non-empty memory without `--force`, snapshots destination files before mutation, rolls them back if any restore step fails, clears stale SQLite/app-WAL sidecars, writes the ECS marker for encrypted restores, and requires key-migration confirmation when the backup manifest names another machine.
- `daecore inspect record MEMORY_ID [--format json]` — operator-only generated-memory inspection path. It displays the record, metadata, linked records, coactivation edges, and lifecycle events, and appends an `inspect_invoked` audit event under the Daecore home. The shortcut `daecore inspect MEMORY_ID` resolves to record inspection. This is intentionally not exposed through MCP.
- `daecore forget --scope SCOPE | --before DATE | --all` / `daecore recover --from SNAPSHOT` — operator-only recoverable deletion path for generated memory. Forget records the selected memory ids, requires exact typed confirmation, waits 24 hours before execution, writes `forget_*` audit events under the Daecore home, journals `executing` with the recovery snapshot before deleting records and related graph edges, and resumes interrupted executions idempotently from that journal. `daecore forget --status` lists pending/in-flight operations; `--cancel ID` aborts during the delay window before execution begins.
- `daecore verify-events [--home PATH] [--format markdown|json]` — operator/CI lint for local event logs. It checks Daecore's semantic event-name registry and payload schemas for MCP, daemon, reindex, query, audit, and adoption-ledger logs without sending logs anywhere.
- `prepare_context(file_path, max_results=25)` — load any markdown file, query every source with extracted terms, and return up to `max_results` context items per source.
- `prepare_brief(query, max_per_source)` — corpus-only cross-source sweep. Runs `query` against every `[[sources]]` entry in parallel; returns chunks grouped by source label. No memory channel and no cross-source rerank — the source label is the semantic dimension.
- `prepare_agent_context(query, max_corpus, max_memory, source_profile?)` — composed context packet. Default budget **10 canonical corpus + 10 generated memory = 20 chunks total**. Corpus side pools all `[[sources]]` and picks top-`max_corpus` by composite score (no per-source quota). Memory side returns up to `max_memory` lifecycle-gated items and follows `[scope].mode = "strict"` by default so generated memory is limited to the current workspace unless the config opts into all-scope memory recall. Authority precedence (canonical > memory) is enforced at composition / render time, not at the per-source recall layer. Legacy `max_per_source` parameter is accepted as a deprecated alias and maps to `max_corpus = max_per_source × len(sources)` to preserve pre-2026-05-08 behavior. Automatic injectors may pass `source_profile="reflex_actionable"` to search lessons/errors only, or `source_profile="reflex_planning"` to prefer decisions/rules/docs plus a small trap budget for planning and corroborated research prompts; handoffs are intentionally excluded from both profiles unless the caller asks for handoff-specific recall directly.
- `flag_conflict(memory_record_id, canonical_chunk_id, note)` / `resolve_conflict(memory_record_id, resolution, note)` — conflict sidecars for generated-memory versus canonical-corpus disagreement. They feed confidence/lifecycle signals rather than deleting records directly.
- `refresh_archive()` — rebuild the index in-process (cache-hot)
- `health()` — diagnostic: chunk_count, embedder, schema_version, fusion mode, per-source breakdown

Every MCP tool is wrapped by the server-side runtime guard. The default
deadline is 25 seconds (`[mcp].tool_timeout_sec` or
`DAECORE_MCP_TOOL_TIMEOUT_SEC`), with `0` reserved for explicit local
debugging. Timeout and saturated-worker events are written to
`~/.daecore/mcp_events.jsonl`.

### K-contract and authority

Per-call K means: each tool invocation returns up to its own `max_results`. An agent calling three `recall_*` tools for one question receives up to 3K chunks total — the cumulative budget is the agent's responsibility. Hit@K eval metrics are measured per tool call.

Authority is signalled at two layers. Per-source recall tools (`recall_<source>`, `recall_memory`) return raw items with their own `authority` field — `canonical` for corpus, `generated_memory` for memory. The composer (`prepare_agent_context`) is the only path that enforces authority precedence in the rendered output: canonical chunks rank above memory on conflict, and the rendered bundle visibly labels each section's authority. Agents that bypass the composer and call `recall_memory` directly must remember that memory chunks are lower-authority than canonical evidence on the same topic.

## Storage layer

Single SQLite file with three coordinated tables:

| Table | Role |
|---|---|
| `chunks` | canonical chunk content + provenance (source, source_path, section_path, date, type, title) |
| `chunks_fts` | FTS5 virtual table over `chunks.content` for BM25 lookup |
| `vec_chunks` | sqlite-vec virtual table holding the dense embeddings |
| `chunk_references` | optional cross-reference graph; one row per outgoing `(src_chunk_id, dst_source_path, ref_type)` edge |
| `daecore_meta` | versioned metadata: schema_version, embedder_model, embedder_dim, indexed_at, config_hash |

Schema migrations live in `storage.init_schema`. Drift is detected via
`daecore_meta.schema_version` and either auto-rebuilds (server path) or
surfaces a hard `SchemaMismatchError` (CLI search path).

The cache layer in `retrieval.indexer.build_index` keys on the stable
chunk id (`content + source_path + section_path`), so default
`daecore refresh` rewrites index metadata while only re-embedding chunks
whose identity changed. `daecore refresh --incremental` is narrower: it
first verifies the existing index schema, embedder, and config hash, then
applies `delta_update_for_file` to changed, newly discovered, and deleted
source files. If any structural drift is detected, it falls back to the
normal full rebuild.

## CLI surface

| Command | Purpose |
|---|---|
| `daecore install [--yes]` | Happy-path bootstrap: config, model warm, host setup, refresh, and doctor |
| `daecore init [--template] [--auto]` | Advanced/diagnostic config scaffold; hidden from default `--help` but callable by name |
| `daecore warm` | Warm local cache with embedder + reranker bundles (~150 MB) |
| `daecore setup` | Wire Daecore into agent hosts (.claude/, .codex/, .cursor/, AGENTS.md) |
| `daecore refresh [--incremental]` | Re-index source files; default is a full metadata rebuild with content-hash embedding reuse, `--incremental` applies source-file deltas |
| `daecore export --format portable FILE` | Export a portable generated-memory archive |
| `daecore import FILE [--force]` | Restore a portable generated-memory archive and refresh the index |
| `daecore backup DIR [--force]` | Create a WAL-safe same-host backup directory |
| `daecore restore DIR [--force] [--confirm-key-migration]` | Restore a full backup directory |
| `daecore inspect record MEMORY_ID [--format json]` | Inspect a generated-memory record with metadata, related records, edges, events, and an audit trail |
| `daecore forget --scope SCOPE \| --before DATE \| --all` | Schedule generated-memory deletion after exact typed confirmation and a 24-hour delay |
| `daecore forget --status [ID]` / `daecore forget --cancel ID` | List or cancel pending forget operations |
| `daecore recover --from SNAPSHOT` | Restore an executed pre-forget snapshot within the recovery window |
| `daecore search QUERY` | Ad-hoc retrieval against the index |
| `daecore stats` | Index health snapshot |
| `daecore doctor` | Health checks for Python, deps, config, filesystem placement, models, GPU runtime, schema, sample query, MCP wiring, and memory-store state |
| `daecore bootstrap-golden-set --target N` | Advanced eval helper; hidden from default `--help` but callable by name |
| `daecore maintain --json` | Dev-only memory maintenance report; hidden from default `--help` but callable by name |
| `daecore train` | Archived developer entry point; hidden from default `--help`; exits with guidance |

Set `DAECORE_SHOW_DEV=1` to include hidden developer/diagnostic verbs in
top-level help and hidden eval/curation verbs in `daecore memory --help`.

## Performance envelope

Empirical on a ~2,500-chunk markdown corpus, 768-dimensional embeddings:

|  | CPU only | DML (RTX 3060 Ti) |
|---|---|---|
| Cold rebuild | ~7 min | ~50 sec |
| Warm rebuild (≤10 changed chunks) | ~3-5 sec | same (cache-bound) |
| Warm query (hybrid + rerank) | ~1.5 sec | (query path stays on CPU) |

`strategy.select_index_strategy()` defines tier thresholds. Tier 2
(parallel embedding pool) activates when cold rebuild exceeds 4 h or
peak RAM exceeds 8 GB — implementation deferred until a corpus hits
those bounds.

## Trust boundaries

- **Source paths.** All `[[sources]]` paths must resolve inside `repo_root`. Escape hatch: `DAECORE_ALLOW_OUTSIDE_REPO=1` (NOT recommended — anything indexed becomes recallable via MCP).
- **Model identifiers.** Embedder + reranker model names go through an allow-list (`storage.ALLOWED_EMBEDDER_MODELS` / `ALLOWED_RERANKER_MODELS`). Override with `DAECORE_ALLOW_ARBITRARY_MODELS=1` if you trust the source.
- **MCP inputs.** `query` capped at 4000 chars, `threshold` clamped to `[0, 1]` (NaN/Inf rejected), `max_results` clamped to `[1, 100]`.
- **MCP runtime.** Tool execution has a native server-side deadline so hosts without their own timeout do not hang indefinitely. Launcher proxy sessions append open/close/failure records to `mcp_events.jsonl`; `mcp_connections.json` is best-effort active/recent state. Daemon pidfiles and `/health` include a runtime fingerprint derived from the installed package metadata; auto-mode launchers reject stale fingerprints and replace the daemon after same-version reinstalls or side-by-side runtime flips. `daecore status --live` consumes `/health`, connection state, and recent event summaries for the operator view.
- **Event logs.** Known Daecore log files use `observability.semconv` for event-name registration and lightweight payload validation. Runtime writers drop unknown event names before appending; `daecore verify-events` scans existing local logs and exits non-zero on unknown names, malformed JSON, or missing required schema fields.
- **LoRA bundles.** Files inside `DAECORE_LORA_ONNX_DIR` / `DAECORE_LORA_RERANKER_DIR` are loaded as ONNX models; the dirs must contain trusted bundles (no hash-pin yet).

## Storage paths

| Path | Purpose | Override |
|---|---|---|
| `<repo_root>/.daecore/index.db` | Default index location | `[index] path = ...` in daecore.toml, or `DAECORE_INDEX` env |
| `~/.cache/huggingface/hub/` | Default HF model cache | `HF_HOME` / `HUGGINGFACE_HUB_CACHE` env |
| `<repo>/eval/golden_set.jsonl` | Default golden-set location | `--golden` flag on `daecore eval`; common input to external LoRA training |
| `<repo>/models/<repo>-lora/` | Conventional local LoRA bundle output | `DAECORE_LORA_ONNX_DIR` or `daecore pull` |

## What Daecore is NOT

- A vector database (use Qdrant/Milvus past ~100K chunks; sqlite-vec brute-force degrades).
- Multilingual quality guarantees (the default embedder/reranker are English-focused).
- A cloud service (single-machine, single-file storage; no multi-tenant story).
- An LLM (optional cross-encoder rerankers are classifiers, not generative models, in the retrieval path).

See [`../LIMITATIONS.md`](../LIMITATIONS.md) for the explicit non-goals list.
