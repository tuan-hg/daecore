---
name: setting-up-daecore
description: Use when a user asks to install, configure, repair, verify, or get started with Daecore; add a workspace; change indexed sources or ignore policy; wire an MCP host; or diagnose a Daecore installation.
---

# Setting up Daecore

Use the CLI to drive setup. Inspect command output, explain any approval in
plain language, and stop on a failed verification instead of claiming setup is
complete.

## 1. Confirm the managed runtime

```bash
daecore --help
```

If Daecore is absent or stale:

```bash
pipx upgrade --install daecore
daecore update
```

`daecore update` publishes the managed runtime used by MCP hosts. To select an
accelerated runtime explicitly:

```bash
daecore update --accelerator dml
# or, for NVIDIA CUDA
daecore update --accelerator cuda
```

Daecore requires Python 3.12 or newer. Keep `DAECORE_HOME` on local storage;
installation refuses unsafe or indeterminate filesystem locations.

## 2. Bootstrap the workspace

Run from the repository to index:

```bash
cd path/to/workspace
daecore install --host detected --yes
```

Omit `--yes` for interactive approval. `--yes` accepts the displayed plan; it
does not consent to newly detected Claude Code or Codex native-memory sources.
Use `--confirm-detected` only when the user explicitly approves every detected
source.

Native discovery is a closed catalog (currently Claude Code and Codex). After
installation, bare `daecore sync` checks the full catalog immediately and the
default-on daily pass repeats that check. Startup only refreshes consented
roots. Newly detected sources remain unconsented until the user approves the
exact `daecore sync connect SOURCE` action printed by `sync status`.

The install orchestrator prepares models, wires selected hosts, registers the
workspace, refreshes the shared index, and runs readiness checks. Its final
verdict is meaningful:

- `ready`: daemon, MCP, and a populated corpus were verified.
- `memory-ready`: daemon and generated-memory recall were verified, but no
  corpus is indexed yet.
- `partial`: an explicitly skipped stage remains incomplete.
- `failed`: setup did not complete; fix the reported stage before continuing.

For a new workspace, install may consume repository-local `daecore.toml` and
`.daecoreignore` once as migration inputs. It imports valid source and ignore
policy into the workspace's stable-ID stanza. Those repository files are inert
after intake; later edits do not configure Daecore.

The component commands remain available when a specific stage must be rerun:

```bash
daecore setup
daecore absorb
daecore refresh
daecore doctor
```

Model preparation belongs to `daecore install` and `daecore update`. When a
required model bundle is missing, `daecore doctor` and the daemon's readiness
refusal print the exact recovery command to run.

## 3. Configure the single authority

All live operator configuration is in:

```text
~/.daecore/daecore.toml
```

`DAECORE_HOME` relocates the whole installation and therefore this file.
`~/.daecore/config.toml` is the machine-written workspace registry; never put
operator settings there.

`daecore absorb` writes each registered workspace's stanza into the global
authority (`~/.daecore/daecore.toml`), keyed by the workspace ID minted for
that root. If the ID must be mapped back to a root, read the machine-written
registry; do not edit it. Make the policy change only in the matching stanza of
the global authority:

```toml
schema_version = 2

[ignore]
patterns = ["node_modules/", "dist/"]

[workspace."ws-example"]

[workspace."ws-example".ignore]
patterns = ["docs/archive/", "!docs/archive/INDEX.md"]

[[workspace."ws-example".sources]]
name = "notes"
path = "docs/notes"
glob = "*.md"
recursive = true
exclude_globs = ["docs/notes/private/*"]
```

Every registered workspace, including a disabled one, must have exactly one
stanza. A stanza accepts `sources`, `ignore`, and `discovery`; model, index,
daemon, retrieval, and setup settings are installation-wide only. The schema
is closed and typed, so unknown or misspelled keys fail rather than being
ignored.

Read [`docs/configuring.md`](../../../docs/configuring.md) before making a
non-trivial edit. Important policy details:

- top-level ignore rules run before workspace ignore rules; last match wins;
- ignore rules govern discovery, not explicitly declared sources;
- use `exclude_globs` to remove paths from a declared source;
- source paths must remain inside the registered workspace;
- no `--config`, `DAECORE_CONFIG`, or containment-bypass selector exists.

Daecore's embedder, reranker, and classifier are fixed by the installed
release. Do not add `[embedder]`, `[reranker]`, `lora_dir`, or
model-selector settings; the authority rejects model substitution.
`daecore status` shows the bounded model-serving posture and
`daecore doctor --verbose` shows exact per-bundle evidence with the
applicable repair command.

## 4. Understand save behavior

The daemon polls the authority once per second and requires two stable
observations. A normal save is classified in roughly one to two seconds.

- Comment, formatting, or explicit-default-only edit: no rebuild.
- One workspace's sources, ignore, or discovery: automatic cache-aware scoped
  rebuild.
- Global ignore or several workspace policies: one
  cache-aware all-workspace generation build.
- Index path: staged for plain `daecore refresh`; refresh selects the required
  all-workspace cold swap internally.
- Process-stable setting: staged for `daecore restart` while a daemon runs.
- Host setup setting: staged for `daecore setup`.

Automatic builds reuse compatible work and publish with an atomic generation
pointer flip. Recall keeps serving the last verified generation until the new
one is ready. Do not add `--cold` merely because a hard config edit requires a
cold swap; plain `daecore refresh` selects it. Reserve
`daecore refresh --all --cold` for an explicit clean-room repair that discards
reusable work.

An invalid save does not replace the served generation. It pauses automatic
corpus work until the file is fixed and saved again. Generated memory and
consented native-memory mirroring continue independently. Daecore's mirrored
records live in its generated/imported-memory channel; their lifecycle never
mutates or deletes the host's native-memory files.

## 5. Verify the result

```bash
daecore sync status
daecore doctor
daecore reports stats
```

Treat `FAIL` as blocking. Explain `WARN` and the exact recovery command.
`INFO` is context, not a defect. Verify a refresh with a read such as
`daecore reports stats`; a successful build process alone does not prove the
new generation was published.

Useful recovery paths:

- Config save pending: run `daecore sync` for an explicit cache-aware catch-up.
- Hard configuration staged: run plain `daecore refresh`.
- Process setting staged: run `daecore restart`.
- Host wiring staged: run `daecore setup`.
- Zero chunks: inspect the workspace stanza's source paths and globs, correct
  the global authority, then run `daecore sync` or `daecore refresh` as
  reported by status.

## 6. MCP host wiring

`daecore install` runs `daecore setup` for the selected hosts. User scope is
the default, so one setup can serve all workspaces without repository churn.
Use `daecore setup --scope project` only when the user deliberately wants
team-shared in-repository wiring. Restart the MCP host after setup changes.

The fixed read surface is `recall` (relevance across canonical sources and
owned memory in one ranked packet), `recall_timeline` (chronology),
`recall_history` (recent continuity), and `inspect_memory` (one exact record),
alongside the generated-memory lifecycle tools. `recall` takes a `focus` that
shapes presentation only; the same query returns the same evidence under every
focus. Workspace source stanzas control indexed content, not which tools exist.
Generated and imported memory remains installation-global; `workspace_id` is
provenance rather than membership.

## Avoid retired or unsafe advice

- Do not edit a repository `daecore.toml` or `.daecoreignore` as live config.
- Do not use or suggest `--config`, `DAECORE_CONFIG`,
  `DAECORE_LORA_ONNX_DIR`, or `DAECORE_LORA_RERANKER_DIR`.
- Do not hand-edit `~/.daecore/config.toml`.
- Do not bypass workspace containment or index outside a workspace without an
  explicit supported source.
- Do not claim readiness without `doctor` and a read-side index check.
- Do not use `--force` or `--cold` as a generic repair shortcut.
