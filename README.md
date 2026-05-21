# Daecore

[![PyPI](https://img.shields.io/pypi/v/daecore.svg)](https://pypi.org/project/daecore/)
[![CI](https://github.com/tuan-hg/daecore/actions/workflows/test.yml/badge.svg)](https://github.com/tuan-hg/daecore/actions/workflows/test.yml)
[![Python](https://img.shields.io/pypi/pyversions/daecore.svg)](https://pypi.org/project/daecore/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Personal AI memory for MCP-aware agents, with a localhost workbench.**
Local-only semantic recall over your project's markdown corpus —
lessons, ADRs, runbooks, glossaries, post-mortems — served via the
Model Context Protocol (MCP), with a built-in browser dashboard
(*Daecore Cortex*) for observing what your agent retrieves and curating
the corpus over time.

The package on PyPI is still [`daecore`](#install) for continuity;
the project itself is just **Daecore**. Any MCP-aware host that loads the
server sees the same tool surface, init instructions, and portable
generated-memory store. Claude Code, Codex, Cursor, and other MCP
clients should treat Daecore as an active memory layer, not a generic
search box.

> **Validated on a real corpus.** ~8 months of daily use on a private
> dev-tooling corpus (~2,500 chunks, 209 authored
> held-out queries — 179 currently scored after substring resolution;
> 30 pending golden-set refresh); **recall@10 = 0.95**, 95% bootstrap
> CI [0.92, 0.97], on the hybrid_rerank evaluation pipeline. Runtime
> recall defaults to hybrid fusion; cross-encoder rerank is opt-in via
> `DAECORE_RERANK_MODE` when ranking latency is worth the cost.
> The `engineering-kb` template that ships with `daecore init` uses
> similar source-layout patterns. The corpus stays private; the
> optional layout guide is open and reproducible — see
> [`docs/ai-workflow-template.md`](docs/ai-workflow-template.md).

## What's in the box

- **Hybrid retrieval pipeline** — BM25 (FTS5) + dense (sqlite-vec) + RRF / TM2C2 fusion, with optional cross-encoder rerank via `DAECORE_RERANK_MODE`, all local. SQLite single-file index. No cloud, no API keys, no recurring cost at query time.
- **Per-source MCP tools** — `recall_lessons`, `recall_decisions`, `recall_runbooks`, … auto-generated from your `[[sources]]` blocks. The agent calls the tool whose name matches the question's shape, not a generic `search()`. `parser = "auto"` is the normal default, so users do not need to pre-format docs before indexing.
- **Daecore Cortex** — localhost FastAPI + React dashboard. 3D brain visualization of the corpus graph, recent activations as the agent retrieves, drag-to-pin layout, UMAP-3D embedding-space toggle. The agent is the *user*; the human *curates*; Cortex is the bridge. Launch with `daecore ui`.
- **`daecore eval`** — recall@k, MRR, nDCG, hit@k, covers_all@k against a JSONL golden set with 95% bias-corrected accelerated bootstrap CIs. Three pipelines compared (`dense` / `hybrid` / `hybrid_rerank`). `schema_version=1` JSON or markdown report.
- **`daecore train`** — fine-tune a corpus-specific embedder LoRA in ~8 minutes on a consumer GPU (DirectML or CUDA). Merge → ONNX export → drop-in via `DAECORE_LORA_ONNX_DIR`. Typical lift: +5pp recall@10 on a well-curated golden set.
- **`daecore pull` / `daecore publish`** — distribute LoRA bundles via GitHub Releases with SHA256 hash-pinning and a held-out lift gate (`daecore publish` refuses to write the manifest below +3pp recall@10 over the base model). Trust chain: TLS to github.com authenticates the release API response; the fetched manifest's `sha256` entries authenticate every bundle file. Mismatched or partial pulls fail closed into a `.rejected/` sibling for forensics. For strongest provenance, use immutable version tags and verify the recorded corpus / golden-set digests. Pull-source allow-list defaults to `tuan-hg`.
- **Latency layer** — vocabulary preflight short-circuits short queries with no corpus-term overlap (saves the full ~100-250ms pipeline); reranker early-exit skips the cross-encoder when no candidate has reasonable dense affinity. Both fail open.
- **Agentic maintenance + evidence** — `daecore maintain` gives MCP-aware agents a report-only memory health check; `--apply-safe` writes generated artifacts only. `daecore explain` returns retrieval provenance (`chunk_id`, source path, content hash, index signature, pipeline, score) so agents can verify context before relying on it.
- **Adaptive generated memory** — MCP `remember`, CLI `daecore remember`, `daecore brief`, and `daecore memory ...` add working / short / long memory records under `~/.daecore/memory/` by default. Memories decay over time, useful recalls reinforce strength and half-life, burst intake enters overload probation, coactivation writes durable graph edges, generated-memory conflicts can emit agent reasoning packets for any MCP-aware agent to resolve, deterministic auto-resolution remains available, and repeated graph clusters can synthesize long-term candidates without mutating canonical source docs.
- **Security defaults** — model id allow-list, `[[sources]]` repo-root containment, MCP write-tool guard (`refresh_archive` requires `DAECORE_MCP_ALLOW_REFRESH=1`), schema-mismatch errors with non-destructive readers, atomic build + Windows EBUSY recovery, control-char + length / threshold / `max_results` clamps on every MCP input.
- **Local query log** — MCP recalls and `prepare_*` calls append local NDJSON to `~/.daecore/queries.jsonl` by default so Cortex can show recent activations and coverage. Nothing is sent to a service. Disable writes with `DAECORE_QUERY_LOG=0`, override the path with `DAECORE_QUERY_LOG_PATH`, and clear from Cortex settings when needed.

## Why this exists

Long-running coding sessions accumulate hard-won knowledge: bug post-mortems, architectural decisions, governance rules, how-tos. That knowledge usually lives in markdown files no agent reads automatically. By the third time the agent asks "how was X handled again?" you remember writing it down somewhere — but neither you nor the agent finds the right file fast enough to use it.

Daecore indexes that markdown corpus once, exposes it to your agent through MCP tool calls, and self-refreshes when the underlying files change. Drop-in via `.mcp.json`; no cloud, no API keys, no recurring cost at query time.

## How Daecore compares

| | mem0 | LlamaIndex | Continue / Cursor `@codebase` | Obsidian | **Daecore** |
|---|---|---|---|---|---|
| Local-only by default | partial | no | no (cloud) | yes | **yes** |
| Markdown-first | no | no | code-first | yes | **yes** |
| Per-source MCP tools | no | no | no | no | **yes** |
| Structure-aware parsers | no | partial | no | no | **yes (4 built-in)** |
| Localhost observability UI | no | no | opaque indexes | no MCP | **yes (Cortex)** |
| BYO LoRA fine-tune in CLI | no | no | no | no | **yes (~8 min/GPU)** |
| Hash-pinned bundle distribution | n/a | n/a | n/a | n/a | **yes (`daecore pull`)** |
| Held-out eval harness w/ bootstrap CIs | no | partial | no | no | **yes (`daecore eval`)** |
| Single-user corpus assumption | yes | no | no | yes | **yes (by design)** |

None of those rows alone is novel. The combination — local, structure-aware, per-source-tooled, observable, fine-tuneable — is what Daecore is for. `daecore pull` plumbing is shipped; the first community-curated starter LoRA bundle lands when a suitable public corpus is available.

## Install

```bash
pip install daecore
daecore install  # one-shot: init + warm + setup + refresh + doctor
```

<details>
<summary>GPU acceleration for cold rebuilds</summary>

ONNX Runtime CPU, DirectML, and CUDA wheels share the same import
namespace. Install only one runtime variant; if `fastembed` already
pulled in the CPU runtime, remove it before installing a GPU extra.

```bash
pip install daecore
pip uninstall onnxruntime              # remove the CPU runtime fastembed pulled in
pip install 'daecore[gpu-directml]'  # Windows / any DX12 GPU
# or
pip install 'daecore[gpu-cuda]'      # NVIDIA CUDA 12 + cuDNN 9
```

</details>

## 90-second quickstart

```bash
cd your-project/
daecore init --auto          # detects sparse vs existing workspace, branches
daecore warm                 # one-time: warm local model cache
daecore refresh              # build the index
daecore search "how to handle webhook signatures"
daecore doctor               # surface anything broken
daecore ui                   # open Daecore Cortex in the browser
```

`daecore init --auto` makes the right call for both empty repos (seeds starter `docs/` files) and existing repos (detects source layout and writes a golden-set seed). For deterministic init: `daecore init --template engineering-kb` (or any of `default`, `js-monorepo`, `ml-research`, `obsidian-vault`, `python-package`).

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
| `daecore init [--auto] [--template]` | Scaffold `daecore.toml` from a template, or run the content-aware auto-detect flow |
| `daecore warm` | Warm local cache with embedder + reranker bundles (~150 MB) |
| `daecore setup` | Wire Daecore into agent hosts (.claude/, .codex/, .cursor/, AGENTS.md) |
| `daecore refresh` | Re-index source files (incremental via content-hash cache) |
| `daecore search QUERY` | Ad-hoc retrieval against the index |
| `daecore stats` | Index health snapshot |
| `daecore doctor` | Run health checks; exits 1 on any FAIL |
| `daecore ui` | Launch Daecore Cortex (localhost FastAPI + React dashboard) |
| `daecore bootstrap-golden-set` | Walk H2 chunks, ask the user for surfacing questions, write `eval/golden_set.jsonl` |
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
| `daecore memory synthesize [--apply]` | Create long-term candidates from repeated coactivation |
| `daecore memory graph [--format json]` | Inspect durable coactivation edges and memory clusters |
| `daecore memory budget [--format json]` | Report active caps, bytes, edge counts, and archive candidates |
| `daecore memory compact [--apply]` | Dry-run or apply synthesis plus low-value archive compaction |
| `daecore memory bootstrap-golden [--output FILE]` | Derive a starter memory golden set from current generated-memory records |
| `daecore memory eval --golden FILE [--min-recall-at-k N] [--max-forbidden-hit-rate N] [--max-stale-hit-rate N]` | Score generated-memory recall, suppression, MRR/NDCG, and lifecycle leakage against expected/forbidden memories |
| `daecore memory baseline --golden FILE [--output FILE]` | Save a pre-training memory baseline with eval gates, store snapshot, and training-readiness counts |
| `daecore memory capture-context --golden FILE --output FILE` | Capture live `prepare_agent_context`-equivalent JSON bundles from the current index/store |
| `daecore memory eval-context --golden FILE --bundle FILE` | Score saved `prepare_agent_context(..., format="json")` bundles for canonical-precedence and memory-noise failures |
| `daecore memory export-training [--dataset] [--output FILE]` | Export validated memory lifecycle labels, deterministic splits, and an optional manifest for future retriever/reranker tuning |
| `daecore maintain --json` | Agent-facing memory health report; `--apply-safe` writes generated artifacts only |
| `daecore train` | Fine-tune a LoRA against a golden set (requires `[training]` extras) |
| `daecore pull NAMESPACE/NAME[@TAG]` | Fetch + verify a LoRA bundle from a GitHub Release |
| `daecore publish DIR` | Publisher-only: stamp `manifest.json` after a held-out lift gate |

Memory-specific model work should start with `daecore memory bootstrap-golden`, then `daecore memory baseline --golden ... --output eval/memory_baseline.json`, then `daecore memory export-training --dataset`. The eval output includes recall@k, MRR@k, NDCG@k, forbidden/stale/overload/candidate hit rates, per-type breakdowns, and gate pass/fail status. The dataset export is intended for retriever/reranker tuning; it is not the same format as the corpus-level `daecore train` golden-set pipeline.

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

Markdown corpus → parser → SQLite + sqlite-vec + FTS5 single file. Query routes through hybrid BM25 + dense fusion (RRF or TM2C2), with optional cross-encoder rerank when `DAECORE_RERANK_MODE` is set, then MCP response. Default index storage path is per-repo at `<repo_root>/.daecore/index.db` (override via `[index].path` or `DAECORE_INDEX`). Default generated-memory storage is `~/.daecore/memory/` (override via `DAECORE_MEMORY_HOME`). Default embedder: `BAAI/bge-base-en-v1.5`. Default reranker: `jinaai/jina-reranker-v1-turbo-en`. Both swappable per-config; `daecore/...` model ids route to a local LoRA bundle produced by `daecore train` or pulled via `daecore pull`.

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
| [`docs/fine-tuning-lora.md`](docs/fine-tuning-lora.md) | When to train, training cost, evaluation methodology |
| [`docs/troubleshooting.md`](docs/troubleshooting.md) | Cryptic-error → fix table |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Durable architecture description |

## Release / mirror parity

`tools/daecore` inside `sample-project` is the canonical source. The sibling OSS repo at `C:\Users\you\projects\daecore` is a downstream mirror. Before publishing or tagging the public repo, run:

```bash
python scripts/sync_to_public.py --check
python scripts/sync_to_public.py --dry-run
```

`--check` exits non-zero when the public mirror has missing, changed, or stale files in the release sync scope. `--dry-run` shows what the one-way canonical-to-public sync would write.
| [`LIMITATIONS.md`](LIMITATIONS.md) | Explicit non-goals — single-user, English-only embedders by default, ~50K-100K chunk practical ceiling, markdown only |

## License

[Apache-2.0](LICENSE).
