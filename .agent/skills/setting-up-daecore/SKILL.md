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
pipx upgrade --install daecore
daecore update
```

To select a GPU runtime explicitly:

```bash
daecore update --accelerator dml   # Windows DirectML
# OR
daecore update --accelerator cuda  # NVIDIA CUDA
```

## Step 2: run `daecore install`

```bash
daecore install
```

This wires AI-assistant hosts (Claude Code, Codex, Cursor — **user-scope by
default**, so one setup reaches every workspace; plus a section merged into an
existing `AGENTS.md`/`CLAUDE.md`), downloads the embedder + reranker models
(~150 MB), and builds the SQLite index. Daecore does **not** write a
`daecore.toml`: a repo with a `docs/` folder works with no config at all (the
internal default indexes `docs/**/*.md` and root `*.md` files); create one only
to customise `[[sources]]`.

If the user already has a `daecore.toml`, `daecore install` respects it.
If they want to customise which directories are indexed, create or edit
`daecore.toml` directly using the `[[sources]]` format in
[`docs/configuring.md`](../../../docs/configuring.md).

## Step 3: verify models + index

`daecore install` runs these automatically. If any step was skipped (e.g.
`--skip warm` or `--skip refresh`), run them individually:

```bash
daecore runtime warm   # cache the gte-modernbert embedder + gte reranker bundles
daecore refresh        # build the SQLite index
```

If `daecore refresh` reports `chunks: 0`, the source paths in `daecore.toml` don't match anything. The CLI prints the resolved paths + globs — review them with the user, fix the config, re-run.

## Step 4: validate with `daecore doctor`

```bash
daecore doctor
```

Runs a battery of checks across install/runtime, environment variables, config, embedder/reranker/classifier cache, GPU provider, index file + schema + generation, host wiring, and memory-store state.

- **All OK** → setup is good; move to Step 5.
- **INFO** → useful context, not a defect (for example, a machine with no GPU or an operator-customized host file). It may include optional guidance, but it never blocks setup or triggers `--fix`.
- **WARN only** → non-blocking, but tell the user what each WARN means (typically: missing model cache → run `daecore setup`, or GPU hardware present without the matching runtime → fine for query-time, slower for cold rebuilds).
- **Any FAIL** → block. Fix before continuing. Common FAILs:
  - schema mismatch → run `daecore refresh` to rebuild
  - sqlite-vec import → reinstall daecore
  - LoRA bundle missing → unset `DAECORE_EMBED_MODEL` env var or point `DAECORE_LORA_ONNX_DIR` at a valid bundle dir

## Step 5: MCP wiring

`daecore install` (Step 2) already registers the MCP server for the detected
hosts — **user-scope by default** (`~/.claude.json`, `~/.codex/config.toml`,
`~/.cursor/mcp.json`), so one setup reaches every workspace and nothing is
written into the repo. Do **not** hand-write a project `.mcp.json`: a committed
project-scope entry shadows the user-scope one. Use `daecore setup --scope
project` only for a deliberately team-shared, in-repo install.

Then restart their MCP host (Claude Code, Cursor, Codex, etc.). The recall surface is fixed and intent-routed — `[[sources]]` entries control what gets indexed, not what tools exist. Pick by the question being answered, and use several proactively before any planning, review, or debug session:

| Tool | Answer it gives |
|------|-----------------|
| `recall_decisions(query)` | ADRs and decision rationale — *why* a decision was made |
| `recall_constraints(query)` | Active rules, policies, conventions, and invariants that must be followed |
| `recall_mechanism(query)` | How a system works — how a system, component, schema, or API is structured, connected, or behaves |
| `recall_procedure(query)` | How to perform an operation — sequenced steps, commands, or checklists for a task, runbook, or migration |
| `recall_risks(query)` | Past failures (TRAPs), resolved errors with root cause + fix, known pitfalls |
| `recall_memory(query)` | Generated adaptive memory — "is there an active note on X?" |
| `recall_timeline(query)` | Date-ordered stream — "what changed around a given time?" |
| `recall_history()` | Parameter-less recency — "what was I just working on?" (most-recently-modified corpus + written + imported memory; derived excluded) |
| `brief(task)` | Cross-source canonical + memory packet in one budget-aware bundle; default for planning, review, and debug |
| `remember(content, ...)` | Durable free-form write — call proactively after discovering a trap, pattern, or decision; no type labels required (the classifier stamps the facets) |
| `refresh_archive` | Re-index the corpus after config changes |
| `health` | Server liveness and index stats |

## Step 6 (optional): evaluate retrieval quality

When the user has accumulated real chunks, an evaluation set lets them
measure recall objectively. In a Daecore source checkout, author a JSONL file
with `{"query": "...", "expected": ["substring of expected chunk", ...]}`
entries, then run the repository-owned harness:

```bash
python eval/run_eval.py --golden-path eval/golden_set.jsonl --output results.md
```

~30 entries gives a usable signal floor; ~100+ gives statistically tight
bootstrap CIs. Installed Daecore deliberately has no eval command; use
`daecore search` for quick spot-checks when no source checkout or golden set
is available.

## Failure modes you should catch

- **User on Python < 3.12:** Daecore requires 3.12+. Tell them and stop.
- **No GPU + huge corpus (>10K markdown files):** cold rebuild is CPU-bound and slow. Suggest a GPU runtime: `daecore update --accelerator dml` (Windows DirectML) or `--accelerator cuda` (NVIDIA).
- **`daecore install` wrote a config but source paths match nothing:** `daecore reports stats` shows `chunks: 0`. The CLI prints resolved paths — review them with the user, add a `[[sources]]` block to `daecore.toml` with the correct path + glob, re-run `daecore refresh`.
- **Cross-encoder reranker fails to load mid-query:** Daecore logs a warning once and falls back to fusion-only ranking. Quality drop is small. Surface the warning to the user, suggest `daecore setup` to re-cache.

## What NOT to do

- Don't skip `daecore doctor`. It catches >80% of "it doesn't work" cases before they happen.
- Don't recommend `DAECORE_ALLOW_OUTSIDE_REPO=1` to bypass path-containment errors. Anything outside the repo becomes recallable via MCP — security boundary, not bureaucracy.
- Don't `--force` over an existing `daecore.toml` without showing the user what's changing.
- Don't paste the user's `daecore.toml` source paths into the conversation if they look like internal infra paths — repo-local docs are fine, but don't echo S3 buckets / credentials embedded in paths.
