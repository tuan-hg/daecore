# Troubleshooting

A quick lookup for common errors. If your problem isn't here, run
`daecore doctor` first — its output is usually enough to diagnose.

## First-resort: `daecore doctor`

```bash
daecore doctor
```

Runs 10 checks (Python version, sqlite-vec, config, env-shadow,
embedder/reranker cache, GPU, index file, schema, sample-query).
Exits 1 on any FAIL. Most "it doesn't work" cases produce a FAIL line
with a fix hint.

## Install / setup

### `ModuleNotFoundError: No module named 'sqlite_vec'`

**Cause:** install incomplete, or you're running the CLI from a different Python than the one daecore was installed into.

**Fix:**

```bash
which daecore && which python
pip show daecore | grep -i location
```

If the `daecore` CLI and `python` resolve to different envs, activate the
right one or `pip install daecore` into the env you're using.

### `pip install` resolves `onnxruntime` and `onnxruntime-directml` (or `-gpu`) together

**Cause:** `fastembed` depends on the CPU distribution name
`onnxruntime`, while DirectML/CUDA wheels ship parallel packages that
provide the same import module. Removing CPU `onnxruntime` entirely makes
the GPU provider work but leaves Python package metadata broken.

**Fix:**

```bash
daecore doctor --fix --yes
```

Manual equivalent:

```bash
python -m pip install onnxruntime
python -m pip install --force-reinstall --no-deps onnxruntime-directml
# Linux/NVIDIA: use onnxruntime-gpu for the second command instead.
```

Verify with `daecore doctor` → the `gpu` line should report a non-CPU
provider.

### `daecore warm` fails: `ERROR: model 'foo/bar' is not in the allow-list`

**Cause:** allow-list of permitted embedder/reranker model names rejected
your config.

**Fix:** either pick a model from the allow-list (default
`BAAI/bge-base-en-v1.5` for embedder, `jinaai/jina-reranker-v1-turbo-en`
for reranker) or set `DAECORE_ALLOW_ARBITRARY_MODELS=1` if you trust the
source. Local LoRA bundles (any `daecore/<name>` model id) are always
allowed and don't need the env override.

## Refresh / indexing

### When to use `daecore refresh --incremental`

Use `--incremental` when you already have a healthy index and only a few
source files changed. It applies file-level deltas and re-embeds only
new chunk ids. If the index is missing, unreadable, schema-stale, built
with another embedder, or built under a different `daecore.toml` index
signature, Daecore falls back to a normal full refresh.

### `daecore refresh` reports `chunks: 0`

**Cause:** your `[[sources]]` paths in `daecore.toml` don't match anything.

**Fix:** look at the per-source list daecore prints right after the
`chunks: 0` line:

```
configured sources:
  [[sources]] name='docs' path='docs' glob='*.md' recursive=False
```

Common issues:

- `path` doesn't exist as a directory in the repo. Fix the path.
- `recursive = false` and the markdown is nested. Set `recursive = true`.
- `glob = "*.md"` but the files are `.markdown`. Adjust the glob.
- `path = "/etc"` (absolute) → daecore rejects with a containment error before this; fix per the next entry.

### `ValueError: source path resolves to ... outside repo_root`

**Cause:** you set `path = "~/some/dir"` or an absolute path that
resolves outside your repo root. Daecore blocks this — anything indexed
becomes recallable via MCP, so cross-repo paths are a security
boundary.

**Fix (recommended):** move or copy the source files inside the repo,
then `daecore refresh` again. (Symlinks don't work as a workaround:
`Path.resolve()` follows them and the containment check uses the
real, post-resolve path.)

**Fix (escape hatch, not recommended):** `DAECORE_ALLOW_OUTSIDE_REPO=1
daecore refresh`. Only do this if you trust every consumer of the index
(your MCP host + every prompt that calls a recall tool).

### `OSError: [Errno 16] Resource busy: index.db.bak`

**Cause:** Windows had a stale `index.db.bak` from a crashed prior
refresh.

**Fix:**

```bash
# Close any process holding the index (Claude Code, daecore-mcp).
del "%USERPROFILE%\.claude\daecore\index.db.bak"   # PowerShell / CMD
# OR
rm <repo_root>/.daecore/index.db.bak                  # bash
daecore refresh
```

If the `.bak` keeps reappearing on every refresh, the build is failing
midway and the backup-restore is firing every time. Run with `-v`
verbosity to find the underlying error (typically OOM or model
download failure).

### MCP recall times out and `index.db` has 0 chunks while `index.db.bak` is populated

**Cause:** an older Daecore process was killed during a legacy in-place
full rebuild. The rebuild had already reset `index.db`, but the exception
handler that restores `index.db.bak` never ran because the process exited
hard. The result is a valid but empty active index and a populated backup.

**Fix:** upgrade to a build with the atomic MCP rebuild path. Current
Daecore restores a populated `.bak` over an empty active index before
opening recall. Stale MCP reads serve the existing snapshot by default;
they do not start rebuild work unless `DAECORE_AUTO_REFRESH_ON_STALE=1`
is explicitly set. If you must repair manually, stop `daecore-mcp`/daemon
processes first, back up the empty `index.db`, then copy the populated
`index.db.bak` to `index.db`.

### Refresh hangs at "embedding chunks..."

**Cause:** model download in progress. fastembed/HF lazy-fetch on first
use, so the process can look idle while the model downloads.

**Fix:** wait. If you want determinism, run `daecore warm` first
(it pre-downloads). For repeated indexing without re-download, `HF_HOME`
or `HUGGINGFACE_HUB_CACHE` should point at a persistent location.

## Search / retrieval

### `daecore search "..."` returns "(no matches above threshold)"

**Causes (most → least common):**

1. The default `--threshold 0.30` is too strict for your query. Try `--threshold 0.20`.
2. The query is outside the default English-focused model distribution.
3. The corpus genuinely doesn't contain the answer.
4. You're querying with `--source <name>` and the chunks are in a different source.

**Fix:** the CLI now prints a hint after this message. Try
`--threshold 0.20`, `--pipeline dense`, or omit `--source`.

### Search results have score 0.998 for an irrelevant chunk

**Cause:** if the query and a chunk happen to share a long prefix
(e.g. both start with `# Title`), dense similarity inflates. This is
rare with bge-base but can happen on short queries.

**Fix:** either lengthen the query (more discriminative tokens), or
switch to `--pipeline hybrid` (the default), which uses BM25 to
penalize over-specific dense matches.

### Reranker logs a warning, then results are noticeably worse

**Cause:** the cross-encoder reranker failed to load. Daecore falls back
to fusion-only ranking and logs the failure once per process.

**Fix:** `daecore warm` re-caches the reranker. If the warning persists,
check the reranker model name in `daecore.toml` is in the allow-list.
After ~60 s daecore retries automatically (`_RERANKER_RETRY_SECONDS`).

## Schema / index lifecycle

### `SchemaMismatchError: index schema_version=3, package expects 4`

**Cause:** you upgraded daecore and the on-disk index is from an older
schema.

**Fix:**

```bash
daecore refresh   # rebuilds against current schema
```

The cache layer reuses chunk-content embeddings, so the rebuild is
fast — typically < 10 s for an existing 2K-chunk index.

### `ValueError: ... must match ^[a-z][a-z0-9_]{0,31}$`

**Cause:** a `[[sources]] name = "..."` value has uppercase letters,
hyphens, or starts with a digit. Daecore names become MCP tool names
(`recall_<name>`), and MCP tool names must be valid Python identifiers.

**Fix:** rename. `"how-to"` → `"how_to"`, `"How"` → `"how"`,
`"3rd-party"` → `"third_party"`.

### `ConfigError: daecore.toml schema_version=2 but this daecore expects 1`

**Cause:** your `daecore.toml` was written for a newer daecore
than what's installed.

**Fix:** either upgrade daecore (`pip install -U daecore`) or
reset `schema_version = 1` in your toml. The schema rarely changes;
this error usually means you copied a config from a future-version repo.

## MCP wiring

### Tools don't appear after `.mcp.json` edit

**Cause:** the MCP host caches server registrations. A fresh registration
needs a full host restart; reloading the current window is not enough.

**Fix:** quit Claude Code (or whatever host) entirely and reopen.
Verify the `daecore-mcp` console-script is on `PATH`:

```bash
which daecore-mcp
```

If not, `pip install daecore` likely installed into a venv your host
isn't using. Either run `daecore setup --upgrade` from the installed
runtime or use a full path to the installed console script in
`.mcp.json`:

```json
{
  "mcpServers": {
    "daecore": {
      "command": "/full/path/to/daecore-mcp",
      "args": []
    }
  }
}
```

### Tools still behave like the old install after reinstalling Daecore

**Cause:** an existing MCP connection can keep talking to the daemon that
was already running. Daecore does not mutate a live Python process in
place. Current launchers compare the daemon pidfile and `/health` runtime
fingerprint against the installed package and replace stale daemons on the
next MCP attach.

**Fix:** run `daecore doctor --fix`, then reconnect or restart the MCP host
so it starts a fresh launcher. `doctor --fix` terminates the localhost
daemon whose `/health.runtime_fingerprint` belongs to an older runtime and
refreshes host alignment state. If doctor cannot map the listener to an
owning PID, it reports `prompt-required` instead of pretending the runtime
was replaced. Source-checkout edits alone should not affect a normal
non-editable daemon; reinstall or upgrade the package when you want the user
runtime to absorb OSS changes.

### `prepare_context` returns "ERROR: file_path must be a non-empty string"

**Cause:** the agent passed an empty string or non-string.

**Fix:** the agent (your prompt) needs to pass a real markdown path.
This is usually a prompt issue, not a daecore issue. The
`setting-up-daecore` skill describes the right invocation pattern.

### `recall_<source>` returns "(no matching ... found above threshold)"

**Cause:** same as `daecore search`'s "no matches" — threshold too strict
or query out of distribution.

**Fix:** lower the threshold via the tool's `threshold` parameter
(default 0.20 for MCP tools, 0.30 for CLI). The agent can do this
without asking the user.

### MCP tool call hangs or times out

**Cause:** the daemon is reachable, but a tool handler or proxy session
is not completing. Codex may show its own tool timeout; hosts without a
client-side deadline can appear to hang indefinitely.

**Fix:** Daecore enforces a native per-tool deadline through
`DAECORE_MCP_TOOL_TIMEOUT_SEC` or `[mcp].tool_timeout_sec` (default 25s).
When it fires, inspect:

```bash
daecore doctor
```

and check `~/.daecore/mcp_events.jsonl` for `mcp_tool_timed_out`,
`mcp_tool_busy`, `mcp_tool_timeout_hard_exit`, or `mcp_connection_failed`.
Active/recent proxy state is best-effort in
`~/.daecore/mcp_connections.json`. When a tool exceeds the native deadline,
Daecore returns a structured timeout error immediately. If the worker is still
running after the hard-exit grace
(`DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC`, default 5s), the daemon terminates so the
launcher can respawn a clean process instead of leaving a runaway Python worker
burning CPU/RAM.

For a live operator view, run:

```bash
daecore status --live
```

The live status view reads daemon `/health`, MCP connection state, and
recent event summaries. It shows runtime fingerprint, in-flight request
count, drain state, connected MCP clients, last index duration, and the
last auto-update/check signal without requiring direct log inspection
for the common case.

## LoRA training (source builds)

The current wheel does not package a LoRA trainer. These notes apply
only to source-build or external training workflows that produce a
bundle for Daecore to load.

### `ImportError: No module named 'transformers'`

**Cause:** trainer dependencies are not installed.

**Fix:**

Install the trainer dependency set described in
[`fine-tuning-lora.md`](fine-tuning-lora.md).

### OOM during LoRA training

**Cause:** GPU memory too small for the configured batch size.

**Fix:** lower `--batch-size` (try 16, then 8). If 8 still OOMs, your
GPU has < 4 GB usable — training is impractical. Use the off-the-shelf
embedder.

### Training loss is `NaN`

**Causes:**

1. Learning rate too high → lower to `1e-4`.
2. Empty `expected[]` arrays in the golden set → fix or remove those entries.
3. Single-entry golden set → contrastive training needs at least 2 distinct query/positive pairs in a batch.

### Training reports `0/N entries resolved`

**Cause:** the `matches_substring` values in your golden set don't
match any chunks in the index.

**Fix:** rebuild the index first (`daecore refresh`), then verify
matches manually:

```bash
daecore search "<some matches_substring snippet>"
```

If the search returns the expected chunk, the issue is likely a
substring formatting mismatch (smart-quotes, normalized whitespace).
Re-run `daecore bootstrap-golden-set` to regenerate against current
chunks.

## "Everything seems to work but retrieval feels off"

In rough order of effectiveness for typical corpora:

1. **Run `daecore eval`** against a golden-set JSONL to get recall@k,
   MRR, nDCG, latency, and bootstrap confidence intervals. Use
   `daecore search` for quick spot-checks when you do not have a golden
   set yet.
2. **Try `mode = "tm2c2"` with `alpha = 0.7-0.8`.** If your corpus has well-titled chunks, dense-leaning fusion often outperforms RRF.
3. **Train a LoRA** if you have a real golden set ≥ 100 entries and a GPU. See [`fine-tuning-lora.md`](fine-tuning-lora.md).
4. **Audit parser traces and source layout.** Keep `parser = "auto"` unless a repeatable misclassification shows up. If lesson bullets are being indexed as generic sections, tighten the bullet shape or pin `bullet_lessons` as an advanced override.
5. **Run `daecore stats`** and check the per-source chunk count. If one source dominates 10:1 over others, queries get crowded out by the dominant source.

## Where to file bugs

[https://github.com/tuan-hg/daecore/issues](https://github.com/tuan-hg/daecore/issues)

Include the full output of `daecore doctor`, your `daecore.toml`, and the
exact command + error.
