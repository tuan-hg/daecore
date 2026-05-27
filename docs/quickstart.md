# Quickstart

From zero to your first useful query in under 2 minutes. Anything in
this doc that fails should produce an actionable error message — if it
doesn't, [open an issue](https://github.com/tuan-hg/daecore/issues).

## Prerequisites

- Python ≥ 3.12 (`python --version`)
- `pipx` for the recommended isolated CLI install (`python -m pip install --user pipx`)
- A repository with at least one `.md` file you'd like indexed
- ~150 MB of disk for the embedder + reranker (downloaded once)

GPU is optional — a DirectML or CUDA GPU speeds up cold-rebuild ~20×
on big corpora, but `daecore` works on CPU end-to-end.

## Install

```bash
pipx install daecore
```

If you have a compatible GPU, `daecore install` detects CPU-only ONNX
Runtime before refresh starts and offers to install the matching DirectML
or CUDA runtime. For noninteractive installs, pass `--yes`:

```bash
daecore install --yes
```

The fixer keeps `fastembed`'s `onnxruntime` dependency metadata satisfied,
then installs the GPU runtime last so the active ONNX provider becomes
DirectML on Windows or CUDA on Linux/NVIDIA. Existing installs can run the
same remediation with `daecore doctor --fix --yes`.

Keep Daecore's home on local storage. `daecore install` refuses
`DAECORE_HOME` / `~/.daecore` paths under OneDrive, Dropbox, or Google
Drive unless you explicitly pass `--force-virtualized-fs`; forced installs
leave a persistent `fs_virtualization_acknowledged` doctor warning. To move
an existing home, run `daecore relocate-home --to <local-path>`.

## The one command

```bash
cd your-project/
daecore install --yes   # one-shot: config + warm + setup + refresh + doctor
```

That's it — `daecore install --yes` walks the full bootstrap. Re-run any time;
each step is idempotent (skips when already done).

For an interactive install, omit `--yes` and answer prompts directly:

```bash
daecore install
```

Language note: v1 defaults to English-focused embedding and reranking
models. Non-English corpora can be indexed, but configure and evaluate a
multilingual model before relying on semantic recall quality.

For CI / scripting, keep `--yes` to skip interactive prompts:

```bash
daecore install --yes --host all
```

### The individual verbs (for power users)

`daecore install` is a thin orchestrator. Each step is a callable verb if
you want to drive them individually. `daecore init` is hidden from
default top-level help because `install` is the normal path, but it
still works by name:

```bash
daecore init --auto     # 1. Scaffold daecore.toml + a golden-set seed.
daecore warm            # 2. Pull embedder + reranker bundles (~150 MB, one-time).
daecore setup           # 3. Wire .claude/ .codex/ .cursor/ AGENTS.md hosts.
daecore refresh         # 4. Index your markdown corpus.
daecore doctor          # 5. Health checks; exits 1 on any [FAIL].

daecore search "how to handle webhook signatures"
```

Use `daecore refresh --incremental` when the index already exists and
you want to update only changed, new, or deleted source files. If the
index is missing or structurally stale, Daecore falls back to the normal
full refresh.

Skip a step in the orchestrator with `--skip`:

```bash
daecore install --skip warm        # if models already cached
daecore install --skip init --skip refresh   # re-wire hosts only
```

## Wire to your MCP host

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

Restart Claude Code, Codex, Cursor, Continue, or any MCP host. The agent
now sees one `recall_<source>` tool per `[[sources]]` block in your
`daecore.toml`, plus:

- `recall_memory(query, max_results=20, scope?)` — peer recall over the
  generated adaptive memory channel. Lifecycle-gated; lower-authority
  than canonical recalls. In strict scope mode, omitted `scope` means
  the current workspace; pass explicit `scope=` to query another
  workspace's generated memory.
- `remember(content, types, tier?, scope?, tags?, confidence?)` —
  write reusable generated memory under the Daecore home. Legacy plaintext
  homes use `~/.daecore/memory/`; encrypted homes use per-project
  SQLCipher `store.enc` files. Records start as lower-trust candidates
  and are promoted only by lifecycle signals.
  A success response means the memory write was persisted; unconfirmed
  lock/disk failures are returned as explicit errors.
- `prepare_brief(query, max_per_source=5)` — corpus-only cross-source
  sweep when you don't know which `recall_<source>` fits.
- `prepare_context(file_path, max_results=25)` — pre-load related
  context across all sources for a markdown file. It searches each
  source up to `max_results` and reports how many total context items
  were retrieved.
- `prepare_agent_context(query, max_corpus=10, max_memory=10)` — one
  smart packet (10 canonical corpus + 10 memory chunks = 20 total)
  with authority precedence rendered. Its generated-memory channel
  follows the configured scope mode.
- `flag_conflict(...)` / `resolve_conflict(...)` — record
  generated-memory versus canonical-corpus disagreements and feed the
  lifecycle gradient after verification.
- `health()` and read-only `daecore://...` resources — status and
  inventory checks. `refresh_archive()` is a guarded write op.

**K-contract.** Every tool's `max_results` (or `max_per_source` /
`max_corpus`) is per-call: it caps that single tool invocation, not
the agent's per-question budget. An agent calling three `recall_*`
tools for one question receives up to 3 × `max_results` chunks total.
The default recall `max_results=20` matches the eval framework's hit@K
target. `prepare_context` is the exception: its `max_results=25`
default is per source because the tool intentionally sweeps every
configured source.

### Shared daemon for parallel-subagent fanout (optional)

The setup-generated launcher (`python -m daecore.scripts.mcp_launcher`)
runs in auto mode. It uses one shared daemon when possible and exits
non-zero if the daemon path cannot be made safe. For parallel subagent
fanout (Codex, GSD orchestrators), this avoids every spawned subagent
paying a fresh ONNX model load and index hydration. On Windows, setup
uses `pythonw.exe` for the MCP stdio bridge when available so GUI
hosts do not leave a visible console window open for the session.

To share one warm process across every MCP client on the host:

```sh
daecore serve --host 127.0.0.1 --port 7424 --idle-timeout-sec 3600
```

Then either keep the existing stdio config (the launcher auto-probes
the daemon, spawns it if absent, and proxies stdio↔HTTP) or point
clients directly at the daemon:

```toml
# Codex ~/.codex/config.toml
[mcp_servers.daecore]
url = "http://127.0.0.1:7424/mcp"
```

```jsonc
// Claude Code .mcp.json
{ "mcpServers": { "daecore": { "type": "http", "url": "http://127.0.0.1:7424/mcp" } } }
```

The daemon self-exits after `--idle-timeout-sec` with no in-flight
requests; the next client call respawns it transparently via the
launcher. Localhost-bind is enforced unless `--allow-remote` —
Daecore has no auth/CSRF and exposes the full write surface.

Env overrides on the launcher side:

| Env | Default | Effect |
|---|---|---|
| `DAECORE_DAEMON_MODE` | `auto` | `auto` (probe-then-spawn-then-proxy) / `off` (in-process stdio, pre-daemon) / `force` (proxy or fail) |
| `DAECORE_DAEMON_URL` | (from pidfile) | Override target URL |
| `DAECORE_DAEMON_PORT` | `7424` | Port hint when no pidfile exists yet |
| `DAECORE_SPAWN_TIMEOUT` | `30` | Seconds to wait for spawn before falling back to in-process |
| `DAECORE_HOME` | `~/.daecore` | Pidfile + spawn-lock directory |

## What `daecore init --auto` actually did

`daecore install` delegates to the same config generator when
`daecore.toml` is missing. The generator has two cases:

- **Existing repo with ≥ 5 markdown files** → adopt mode. Picked a
  template (`default`, `python-package`, `js-monorepo`,
  `engineering-kb`, `ml-research`, `obsidian-vault`), wrote
  `daecore.toml` with `parser = "auto"`, wrote
  `eval/golden_set.example.jsonl`.
- **Empty / sparse repo (< 5 markdown files)** → scaffold mode.
  Created starter `docs/lessons.md`, `docs/decisions.md`, `docs/how-to.md`
  (defaults; user can multi-select more), each with a 2-line header
  comment and 1-2 placeholder entries to replace.
  Wrote `daecore.toml` matching the chosen categories.

You can override:

```bash
daecore init --auto --mode scaffold   # force scaffold mode
daecore init --auto --mode adopt      # force adopt mode
daecore init --template python-package --no-prompt   # deterministic, no AI flow
```

See [`configuring.md`](configuring.md) for every flag and every
`daecore.toml` field.

## What to do next

Pick one based on where you are:

### "Install succeeded; retrieval looks reasonable."

You're done. Use it for a few weeks. Come back when:

1. You've accumulated ~100+ real chunks AND
2. You have a GPU AND
3. You feel that some questions are missing the right doc.

Then read [`fine-tuning-lora.md`](fine-tuning-lora.md).

### "Install succeeded; retrieval misses obvious matches."

Two diagnostics first:

```bash
daecore doctor
daecore stats
```

Common fixes:

- `daecore doctor` reports `[FAIL] schema` → run `daecore refresh` to rebuild against the current schema.
- `daecore stats` shows `chunks: 0` → your `[[sources]]` paths in `daecore.toml` don't match anything. The CLI prints the resolved paths + globs; review them.
- `daecore search` returns "(no matches above threshold)" → try `--threshold 0.20` (the default 0.30 is conservative) or `--pipeline dense` to skip BM25 fusion.

If those don't help, [`troubleshooting.md`](troubleshooting.md) has
more.

### "Need a real golden set to evaluate against."

```bash
daecore bootstrap-golden-set --target 30
```

Walks you through ~30 H2-anchored chunks from the index, asks
"what question would surface this?" for each. Auto-classifies the
question type. Output: `eval/golden_set.jsonl`.

See [`building-a-golden-set.md`](building-a-golden-set.md) for the
schema, minimum-size argument, and what makes a question useful.

**Recommended agent loop.** Before non-trivial planning, review,
debugging, or implementation, call `prepare_agent_context` or a targeted
`recall_<source>` tool. During work, prefer targeted recalls over broad
fan-out when the intent is clear. After discovering a durable reusable
trap, pattern, decision, constraint, observation, or handoff state, call
`remember`; generated memories are lower-trust candidates until
future recall traffic proves they are useful. Treat any unpersisted-write
error as a failed save and retry intentionally after fixing the underlying
store issue. If generated memory
conflicts with canonical corpus evidence, flag and resolve the conflict
instead of deleting either side.

### "Wiring daecore into existing tooling."

The MCP server is the supported interface. Direct Python imports
(`from daecore.retrieval.searcher import SemanticSearcher`) work but the API
shape is not stable across minor versions.

For an agent-driven setup walkthrough, see [`/.agent/skills/setting-up-daecore/SKILL.md`](../.agent/skills/setting-up-daecore/SKILL.md) — invokable from any MCP host.
