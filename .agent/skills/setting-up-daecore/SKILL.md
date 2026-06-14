---
name: setting-up-daecore
description: Use when the user asks you to set up, install, configure, or "get started with" Daecore semantic recall. Works for repos with or without existing docs — `daecore install` auto-detects and writes a config. Run the deterministic CLI commands; do not invent flags.
---

# Setting up Daecore

You're helping the user wire up Daecore — local-only semantic recall over their markdown corpus, served via MCP. The CLI does the heavy lifting. Run the commands below in order and translate the output to the user.

## Step 1: confirm the install

```bash
daecore --help
```

If the command isn't on PATH:

```bash
pip install daecore
```

For GPU-accelerated cold rebuilds (optional, ~20× speedup on large corpora):

```bash
pip install 'daecore[gpu-directml]'   # Windows / any DX12 GPU
# OR
pip install 'daecore[gpu-cuda]'       # NVIDIA CUDA 12 + cuDNN 9
```

## Step 2: run `daecore install`

```bash
daecore install
```

This writes a `daecore.toml` (if one doesn't exist), wires AI-assistant hosts
(`.claude/`, `.codex/`, `.cursor/`, `AGENTS.md`), downloads the embedder +
reranker models (~150 MB), and builds the SQLite index. A repo with a `docs/`
folder works without any manual config — the internal default indexes
`docs/**/*.md` and root `*.md` files.

If the user already has a `daecore.toml`, `daecore install` respects it.
If they want to customise which directories are indexed, create or edit
`daecore.toml` directly using the `[[sources]]` format in
[`docs/configuring.md`](../docs/configuring.md).

## Step 3: verify models + index

`daecore install` runs these automatically. If any step was skipped (e.g.
`--skip warm` or `--skip refresh`), run them individually:

```bash
daecore setup     # ~150 MB: bge-base embedder + jina-reranker
daecore refresh   # build the SQLite index
```

If `daecore refresh` reports `chunks: 0`, the source paths in `daecore.toml` don't match anything. The CLI prints the resolved paths + globs — review them with the user, fix the config, re-run.

## Step 4: validate with `daecore doctor`

```bash
daecore doctor
```

Runs 10 checks: Python version, sqlite-vec, config validity, env-vs-toml shadow, embedder/reranker cache, GPU provider, index file, schema version, sample query.

- **All OK** → setup is good; move to Step 5.
- **WARN only** → non-blocking, but tell the user what each WARN means (typically: missing model cache → run `daecore setup`, or no GPU provider → fine for query-time, slower for cold rebuilds).
- **Any FAIL** → block. Fix before continuing. Common FAILs:
  - schema mismatch → run `daecore refresh` to rebuild
  - sqlite-vec import → reinstall daecore
  - LoRA bundle missing → unset `DAECORE_EMBED_MODEL` env var or point `DAECORE_LORA_ONNX_DIR` at a valid bundle dir

## Step 5: wire into the MCP host

Tell the user to add this to `.mcp.json` at the repo root:

```json
{
  "mcpServers": {
    "daecore": {
      "command": "daecore-mcp"
    }
  }
}
```

Then restart their MCP host (Claude Code, Cursor, Continue, etc.). The host will register one `recall_<source>` tool per `[[sources]]` entry in their `daecore.toml`, plus `recall_memory`, `recall_learnings` (past failures and reusable patterns), `recall_design` (design rationale and structure), `brief` (canonical corpus + generated memory in one budget-aware bundle), `remember`, `refresh_archive`, and `health` tools.

## Step 6 (optional): evaluate retrieval quality

When the user has accumulated real chunks, an evaluation set lets them
measure recall objectively. Author a JSONL file with
`{"query": "...", "expected": ["substring of expected chunk", ...]}` entries,
then run:

```bash
pip install 'daecore[eval]'    # adds scipy for bootstrap CIs
daecore memory eval --golden eval/golden_set.jsonl --output results.json
```

~30 entries gives a usable signal floor; ~100+ gives statistically tight
bootstrap CIs. Use `daecore search` for quick spot-checks when no golden
set exists yet.

## Failure modes you should catch

- **User on Python < 3.12:** Daecore requires 3.12+. Tell them and stop.
- **No GPU + huge corpus (>10K markdown files):** cold rebuild is CPU-bound and slow. Suggest the GPU extras.
- **`daecore install` wrote a config but source paths match nothing:** `daecore stats` shows `chunks: 0`. The CLI prints resolved paths — review them with the user, add a `[[sources]]` block to `daecore.toml` with the correct path + glob, re-run `daecore refresh`.
- **Cross-encoder reranker fails to load mid-query:** Daecore logs a warning once and falls back to fusion-only ranking. Quality drop is small. Surface the warning to the user, suggest `daecore setup` to re-cache.

## What NOT to do

- Don't skip `daecore doctor`. It catches >80% of "it doesn't work" cases before they happen.
- Don't recommend `DAECORE_ALLOW_OUTSIDE_REPO=1` to bypass path-containment errors. Anything outside the repo becomes recallable via MCP — security boundary, not bureaucracy.
- Don't `--force` over an existing `daecore.toml` without showing the user what's changing.
- Don't paste the user's `daecore.toml` source paths into the conversation if they look like internal infra paths — repo-local docs are fine, but don't echo S3 buckets / credentials embedded in paths.
