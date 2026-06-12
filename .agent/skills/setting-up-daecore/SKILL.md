---
name: setting-up-daecore
description: Use when the user asks you to set up, install, configure, or "get started with" Daecore semantic recall. Works for both empty/sparse repos (scaffold mode — Daecore helps build a corpus) and existing repos with accumulated docs (adopt mode — Daecore auto-detects structure). Run the deterministic CLI commands; do not invent flags.
---

# Setting up Daecore

You're helping the user wire up Daecore — local-only semantic recall over their markdown corpus, served via MCP. The differentiator: Daecore grows with the project from day-1 and (optionally) trains a custom embedder LoRA on the user's own docs in ~8 minutes.

The CLI does the heavy lifting. Your job is to choose the right entry-point, translate output to the user, and decide whether to escalate (e.g. install GPU extras, train LoRA) based on their setup.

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

## Step 2: run the AI-driven init

```bash
daecore init --ai
```

This auto-detects whether the workspace is sparse (< 5 markdown files in `docs/`, `.agent/`, `ADR/`, root README/CHANGELOG) and branches:

- **Scaffold mode (Persona A):** the user has nothing yet. Daecore prompts for which categories to seed (`lessons`, `decisions`, `how-to`, `glossary`, `runbooks`, `changelog`), writes starter `docs/<name>.md` files with parser headers + 1–2 placeholder entries, and writes a matching `daecore.toml`. The user replaces placeholder content as they accumulate real notes.

- **Adopt mode (Persona B):** the user already has a corpus. Daecore prompts for the best-matching template (`default`, `python-package`, `js-monorepo`, `engineering-kb`, `ml-research`, `obsidian-vault`), writes `daecore.toml` from that template, and writes a matching `eval/golden_set.example.jsonl` seed.

If the user wants to force a mode: `daecore init --ai --mode scaffold` or `--mode adopt`.

For non-interactive setup (you're running it yourself): add `--no-prompt`. Daecore will accept the defaults — for adopt mode that's the `default` template; for scaffold mode that's `lessons` + `decisions` + `how-to` categories.

## Step 3: pre-download models + build the index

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
  - LoRA bundle missing → either install the bundle dir or unset `DAECORE_EMBED_MODEL` env var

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

## Step 6 (optional, only when the corpus is mature): bootstrap a real golden set

Skip this on first install — the example golden set from Step 2 demonstrates the JSONL shape but doesn't reference real chunks. When the user has accumulated ~100+ real chunks (typically a few weeks of writing), offer:

```bash
daecore bootstrap-golden-set --target 30
```

This walks H2-anchored chunks from the index and asks the user "what question would surface this?" for ~30 of them. Output: `eval/golden_set.jsonl`. Auto-classifies question type from phrasing.

## Step 7 (optional, with GPU + ≥100 chunks): train a custom LoRA

When the user has both:
- A real golden set with ≥100 entries
- A working CUDA or DirectML GPU

Offer:

```bash
pip install 'daecore[lora,training]'
daecore train --golden eval/golden_set.jsonl --output models/<repo>-lora
```

~8 min on a consumer GPU. Lifts recall@5 by ~5pp over the bge-base baseline on the user's own corpus. After training, point `daecore.toml` at the new bundle:

```toml
[embedder]
model = "daecore/<your-name>"   # any value starting with `daecore/` is treated as a local LoRA bundle
```

And set `DAECORE_LORA_ONNX_DIR=<path-to-output-dir>` in the user's environment (or `.mcp.json` env block).

## Failure modes you should catch

- **User on Python < 3.12:** Daecore requires 3.12+. Tell them and stop.
- **No GPU + huge corpus (>10K markdown files):** cold rebuild is CPU-bound and slow. Suggest the GPU extras.
- **`daecore init --ai` picks adopt mode but the templates don't fit:** offer to run `daecore init --template <name>` non-`--ai` and let them browse the 6 templates manually. Tell them the template files are at `<site-packages>/daecore/templates/*.toml` if they want to inspect.
- **Cross-encoder reranker fails to load mid-query:** Daecore logs a warning once and falls back to fusion-only ranking. Quality drop is small. Surface the warning to the user, suggest `daecore setup` to re-cache.

## What NOT to do

- Don't skip `daecore doctor`. It catches >80% of "it doesn't work" cases before they happen.
- Don't recommend `DAECORE_ALLOW_OUTSIDE_REPO=1` to bypass path-containment errors. Anything outside the repo becomes recallable via MCP — security boundary, not bureaucracy.
- Don't `--force` over an existing `daecore.toml` without showing the user what's changing.
- Don't suggest `daecore train` until the user has both a real golden set ≥100 entries AND a GPU. Without those, training overfits.
- Don't paste the user's `daecore.toml` source paths into the conversation if they look like internal infra paths — repo-local docs are fine, but don't echo S3 buckets / credentials embedded in paths.
