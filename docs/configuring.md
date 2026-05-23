# Configuring daecore

Every `daecore.toml` field, every parser option, every environment variable.

If you just want a working setup fast, run `daecore install` and edit the
generated file afterward. This doc is the reference for tuning, not the
recommended starting point.

## Resolution order

1. `daecore --config <path>` CLI flag (highest priority)
2. `$DAECORE_CONFIG` environment variable
3. `<repo_root>/daecore.toml` (the conventional location)
4. Built-in default (ships in the package; targets `docs/**/*.md`)

If multiple `daecore.toml` files exist in your tree, only the one matching
the resolution above is loaded — daecore does not merge configs.

## Top-level structure

```toml
schema_version = 1                   # required; current schema = 1

[index]
path = "<repo_root>/.daecore/index.db"    # default

[embedder]
model = "BAAI/bge-base-en-v1.5"      # default

[reranker]
model = "jinaai/jina-reranker-v1-turbo-en"   # default

[fusion]
mode = "rrf"                          # "rrf" (default) | "tm2c2"
alpha = 0.6                           # only used by tm2c2

[[sources]]                           # ≥1 required
name = "docs"                         # required; becomes recall_<name> MCP tool
path = "docs"                         # required (or path_glob)
recursive = true                      # walk subdirectories
glob = "*.md"                         # pattern within `path` directory
parser = "auto"                       # optional; default universal parser
reconstitute = false                  # bullet_errors-specific; default false

[sources.parser_options]              # parser-specific dict; see per-parser tables
labels = ["TRAP", "PATTERN"]          # bullet_lessons example

[graph]
enabled = false                        # default
[[graph.patterns]]
type = "code"                          # "code" | "path" | "slug"
regex = '\b(ADR|IDR)-(\d{3,4})\b'

[prepare_context]
term_patterns = ["api/[a-z][\\w-]*"]   # patterns scraped from a loaded file
                                       # by the prepare_context MCP tool
```

## Sections in detail

### `[index]`

| Field | Type | Default | Purpose |
|---|---|---|---|
| `path` | string | `<repo_root>/.daecore/index.db` | Where to write the SQLite index. Path is `~`-expanded. Override with `DAECORE_INDEX` env var (env wins). |

### `[embedder]`

| Field | Type | Default | Purpose |
|---|---|---|---|
| `model` | string | `BAAI/bge-base-en-v1.5` | Embedder model identifier. Override with `DAECORE_EMBED_MODEL` env var (env wins; warning logged at config load if env shadows toml). |

Allowed values are constrained to a built-in allow-list
(`storage.ALLOWED_EMBEDDER_MODELS`) plus any name starting with
`daecore/` (treated as a local LoRA bundle path-by-convention).
Set `DAECORE_ALLOW_ARBITRARY_MODELS=1` to bypass the allow-list (only
do this if you trust the source).

For local LoRA bundles, set `DAECORE_LORA_ONNX_DIR` to the bundle directory.

### `[reranker]`

| Field | Type | Default | Purpose |
|---|---|---|---|
| `model` | string | `jinaai/jina-reranker-v1-turbo-en` | Cross-encoder reranker. Override with `DAECORE_RERANKER` env var. Same allow-list semantics as the embedder. |

For local reranker LoRA bundles, set `DAECORE_LORA_RERANKER_DIR`.

### Model selection — defaults vs LoRA opt-in

By default, Daecore uses fastembed-shipped models on the CPU path:

- Embedder: `BAAI/bge-base-en-v1.5`
- Reranker: `jinaai/jina-reranker-v1-turbo-en`

Both defaults are English-focused. Non-English corpora can be indexed,
but configure and evaluate a multilingual model before relying on
semantic recall quality.

To opt in to LoRA-finetuned bundles (advanced — requires producing a
bundle separately):

```
DAECORE_EMBED_MODEL=daecore/<bundle-name>
DAECORE_LORA_ONNX_DIR=<path-to-embedder-bundle>
DAECORE_RERANKER=daecore/<bundle-name>
DAECORE_LORA_RERANKER_DIR=<path-to-reranker-bundle>
```

The LoRA-path modules (`lora_bundle`, `lora_embedder`, `lora_reranker`)
are **dormant in v1.0**: retrieval research did not demonstrate a
quality lift over the fastembed defaults on the daecore eval set, so
the wheel does not ship a default bundle and the trainer is not packaged.
The wiring is retained so externally produced bundles remain usable.

### `[fusion]`

How BM25 + dense scores combine into a single ranking.

| Field | Type | Default | Purpose |
|---|---|---|---|
| `mode` | string | `"rrf"` | `"rrf"` (Reciprocal Rank Fusion) or `"tm2c2"` (linear blend after [0,1] rescale). |
| `alpha` | float | `0.6` | Used only when `mode = "tm2c2"`. Weight on the dense score; BM25 gets `1 - alpha`. |
| `rrf_k` | int | `60` | Rank-fusion smoothing constant for `rrf`. The canonical paper value; rarely worth tuning. |

`rrf` is robust to score-scale mismatch and recommended unless you've
tuned `tm2c2` against a golden set.

### `[[sources]]`

One block per logical corpus. Order matters only for display
(per-source breakdown in `health()` and `stats`).

| Field | Type | Required | Purpose |
|---|---|---|---|
| `name` | string | yes | MCP tool name `recall_<name>`. Must match `^[a-z][a-z0-9_]{0,31}$` — lowercase letters/digits/underscores, starting with a letter. |
| `path` | string | one of | Single file or directory under repo root. |
| `path_glob` | string | one of | Posix-style glob from repo root (e.g. `"packages/*/README.md"`). |
| `glob` | string | no | Pattern within `path` directory (e.g. `"*.md"`). Ignored if `path` is a single file. |
| `recursive` | bool | no | Walk subdirectories of `path`. Default `false`. |
| `parser` | string | no | Parser-registry name. Default: `auto`. Advanced overrides: `markdown_section`, `markdown_h1_h2`, `bullet_lessons`, `bullet_errors`, `jsonl_records`, `plaintext_blocks`. |
| `reconstitute` | bool | no | `bullet_errors`-specific. When `true`, sibling Issue/Fix bullets merge into one chunk at retrieval time. |
| `parser_options` | table | no | Parser-specific dict; see per-parser tables. |

**Containment.** Source paths must resolve inside `repo_root`. Setting
`DAECORE_ALLOW_OUTSIDE_REPO=1` disables the check (NOT recommended —
anything indexed becomes recallable via MCP).

**Duplicate names rejected.** `daecore.toml` with two sources sharing
`name = "lessons"` fails at config-load.

Most users should keep `parser = "auto"` or omit the field. The universal parser detects common Markdown shapes, JSONL records, and plain text at index time. Pin a named parser only when you have a repeatable misclassification or want a strict legacy contract.

#### Parser: `auto`

Universal dispatcher. It classifies each indexed file and emits parser-trace metadata so downstream induction and diagnostics can explain what shape was detected.

| Option | Type | Default | Purpose |
|---|---|---|---|
| (none) | | | No options. |

#### Parser: `markdown_section`

Generic `## H2` chunker. Each H2 section becomes one chunk; preamble
before the first H2 becomes one chunk.

| Option | Type | Default | Purpose |
|---|---|---|---|
| (none) | | | No options. |

#### Parser: `markdown_h1_h2`

H1 doc-title + H2 section + optional YAML frontmatter. All chunks in a
file inherit the H1 doc-title and the frontmatter `date:` field if
present. Better for ADR-style docs where the title matters.

| Option | Type | Default | Purpose |
|---|---|---|---|
| (none) | | | No options. |

#### Parser: `bullet_lessons`

`- TYPE (YYYY-MM-DD): body` bullet list. Each bullet becomes one chunk.

| Option | Type | Default | Purpose |
|---|---|---|---|
| `labels` | list[str] | `["TRAP", "PATTERN", "REVIEW_PATTERN"]` | Allowed `TYPE` values. Bullets with other prefixes are skipped. |

#### Parser: `bullet_errors`

`## YYYY-MM-DD - Title` heading + `- **Label:**` bullets per error
write-up. With `reconstitute = true`, sibling bullets (Issue, Root Cause,
Fix, Verification, Test Added) merge into one chunk at retrieval time.

| Option | Type | Default | Purpose |
|---|---|---|---|
| (none) | | | No options. |

### `[graph]`

Cross-reference extraction at index time. Captures `(src_chunk, dst_path, ref_type)` edges so retrieval can optionally expand to linked
chunks ("graph-1hop").

| Field | Type | Default | Purpose |
|---|---|---|---|
| `enabled` | bool | `false` | Master switch. |
| `patterns` | array of `{type, regex}` | `[]` | One per pattern. |

Pattern fields:

| Field | Type | Purpose |
|---|---|---|
| `type` | string | `"code"` (literal identifiers like ADR-0014), `"path"` (file references), or `"slug"` (free-form, e.g. `[[wiki-link]]` targets). |
| `regex` | string | First captured group is the slug. The pattern matches per chunk; multiple matches → multiple edges. |

Graph expansion is **off by default at query time** even when extraction
is enabled — the eval harness can flip `--graph-expand=N` for ablation,
but production queries today don't use it. Indexing the graph is cheap
(~1 s on 2K chunks); leaving extraction on is fine.

### `[prepare_context]`

Patterns for the `prepare_context(file_path)` MCP tool to scrape from
a loaded markdown file when building a cross-source query.

| Field | Type | Default | Purpose |
|---|---|---|---|
| `term_patterns` | list[str] | `[]` | Regexes. Captured groups (or full matches) become query terms. |

Examples:

```toml
[prepare_context]
term_patterns = [
  "api/[a-z][\\w-]*",       # API endpoint paths
  "GH-(\\d{4,5})",          # GitHub issue/PR refs
  "[A-Z]{2,4}-\\d{3,4}",    # generic ticket IDs
]
```

## Environment variables

Env wins over `daecore.toml` for every setting where both are honored.
Daecore emits a warning at config load when env shadows a different toml
value.

| Var | Purpose |
|---|---|
| `DAECORE_HOME` | Override the default Daecore runtime/memory home (`~/.daecore`). Must be local-only; install refuses OneDrive, Dropbox, and Google Drive paths unless `--force-virtualized-fs` is passed. |
| `DAECORE_CONFIG` | Absolute path to the `daecore.toml` to load. |
| `DAECORE_INDEX` | Override `[index] path`. |
| `DAECORE_EMBED_MODEL` | Override `[embedder] model`. |
| `DAECORE_LORA_ONNX_DIR` | Local ONNX bundle dir for embedder LoRAs (`daecore/<name>` model id). |
| `DAECORE_RERANKER` | Override `[reranker] model`. |
| `DAECORE_LORA_RERANKER_DIR` | Local ONNX bundle dir for reranker LoRAs. |
| `DAECORE_FUSION_MODE` | `rrf` or `tm2c2`. |
| `DAECORE_FUSION_ALPHA` | Dense weight for tm2c2. |
| `DAECORE_USE_GPU` | `dml` (DirectX 12) or `cuda`. Bulk indexer only — query path stays on CPU. |
| `DAECORE_EMBED_BATCH_SIZE` | Default 32. |
| `DAECORE_ALLOW_OUTSIDE_REPO` | `1` to disable repo-root containment on `[[sources]]` paths. NOT recommended (anything indexed becomes recallable via MCP). |
| `DAECORE_ALLOW_ARBITRARY_MODELS` | `1` to bypass the embedder/reranker model allow-list. Only do this if you trust the source. |
| `HF_HOME` / `HUGGINGFACE_HUB_CACHE` | Hugging Face model cache dir (passed through). |

## Templates

Daecore ships 6 ready-made `daecore.toml` templates under
`<package>/templates/`:

| Template | Targets |
|---|---|
| `default` | Generic `docs/**/*.md` corpus, universal parser. |
| `python-package` | Python package layout: `docs/`, root `README.md` + `CHANGELOG.md`. |
| `js-monorepo` | pnpm/turborepo: `apps/*/README.md`, `packages/*/README.md`, `docs/rfcs/`. |
| `engineering-kb` | Lessons + errors + ADRs + runbooks + rules. Best for long-running team knowledge bases. |
| `ml-research` | `experiments/<run>/notes.md`, `papers/`, `models/`, `EXPERIMENT_LOG.md`. |
| `obsidian-vault` | Flat or nested `*.md` vault with `[[wiki-link]]` extraction. |

```bash
daecore init --template engineering-kb   # writes daecore.toml + golden seed
```

Each template ships with a matching `golden_set.example.jsonl` — 5–7
illustrative entries demonstrating the schema. They reference
*placeholder* paths (your repo won't have a `docs/auth.md` with HMAC
content) — overwrite with `daecore bootstrap-golden-set` once you have
real chunks.

## Common config pitfalls

- **Source path resolves outside the repo.** Daecore refuses by default. The error message tells you the resolved path. Either move the source inside the repo, or (carefully) set `DAECORE_ALLOW_OUTSIDE_REPO=1`.
- **Daecore home is under a virtualized filesystem.** Move `DAECORE_HOME` / `~/.daecore` out of OneDrive, Dropbox, or Google Drive. `--force-virtualized-fs` exists only for operators who explicitly accept data-integrity risk, and leaves a persistent doctor warning.
- **`recursive = false` + no `glob`.** `path = "docs"` with no glob and no recursive flag indexes only files directly under `docs/` — nested files are skipped silently. Add `recursive = true` and `glob = "*.md"`.
- **`name` regex rejection.** `name = "How-To"` fails because of the uppercase + hyphen. Use `name = "how_to"`.
- **Two sources writing to the same file.** Allowed but produces duplicate chunks. Daecore does not deduplicate across `[[sources]]` blocks.
- **`schema_version = 2`.** The schema constant is currently `1`. A higher number errors at config load — your file is from a version of daecore newer than what's installed.
