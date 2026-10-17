# Troubleshooting

A quick lookup for common errors. If your problem isn't here, run
`daecore doctor` first — its output is usually enough to diagnose.

## First-resort: `daecore doctor`

```bash
daecore doctor
```

Runs the full diagnostic checks and shows nine areas, expanding problems and
next steps. Use `--verbose` for individual checks and evidence, or `--json` for
a machine-readable result. Doctor does not repair or rebuild anything.

Doctor waits for active conflicting work; Ctrl-C cancels only Doctor. Search,
recall and inspection stay available while it checks. Missing keys or unreadable
resources leave dependent checks unavailable while independent checks finish.
Temporary GPU pressure also leaves model checks unavailable; wait for that work
or memory pressure to clear, then rerun Doctor. This does not mean the models need
to be downloaded again.
A failed or incomplete diagnosis exits 1, attention alone exits 0, and
cancellation exits 130. A large installation can take longer to verify.

## Install / setup

### `daecore` is not found after installation

Check the application directory reported by pipx and whether it is on the PATH
used by your terminal. Run `pipx ensurepath`, then close and reopen the terminal
so it inherits the updated environment.

You can diagnose a missing command through the Python interpreter in Daecore's
pipx virtual environment. Use the actual environment path reported by pipx,
not an unrelated system Python. For example, in PowerShell, replace the quoted
path before running:

```powershell
& 'PATH/TO/DAECORE-VENV/Scripts/python.exe' -m daecore doctor --verbose
```

Module invocation selects the same managed runtime as the installed command.
After correcting PATH, reopen your terminal and try `daecore doctor` normally.

### Setup refuses an editable runtime

Host connections must not change whenever a source checkout is edited. Use a
normal pipx installation for everyday use. For deliberate Daecore development,
`daecore setup --allow-editable-runtime` opts into editable host wiring.
`daecore setup --check` remains available from a checkout because it only
inspects managed files.

If pip reported "Defaulting to user installation", the package went into a
per-user Python directory that cannot supply the managed runtime setup needs.
Use pipx or a virtual environment instead of that installation.

### Setup refuses a cloud-synced or network home

Daecore requires local filesystem behavior for its encrypted store and service
state. Setup refuses a network filesystem, cloud-backed reparse point, or a
location it cannot verify. A folder name associated with a sync service is a
separate advisory.

For a fresh installation, choose a local, non-synced `DAECORE_HOME`. Setting that
variable does not move existing files. For an existing installation, use the
reported relocation action, `daecore relocate --to PATH`, with your chosen
local destination.

`--force-virtualized-fs` on full setup accepts only the folder-name advisory.
It does not override a network, cloud-tagged or unverifiable filesystem, and
Doctor continues to show that the advisory was acknowledged.

### Doctor reports access by another account

If you deliberately granted another Windows account access to Daecore's home,
relay directory or pidfile, list only that trusted account in `daecore.toml`:

```toml
[posture]
trusted_principals = ['COMPUTER\Reader']
```

Replace the example with the intended account name or Windows SID, then run
`daecore restart`. This acknowledges trusted Windows accounts and grants them
read access to newly published daemon pidfiles. It does not repair existing
directory permissions. The setting has no effect on POSIX permission checks.

When Daecore manages Codex, its local `CodexSandboxUsers` read grant is already
recognized and reported as the Codex sandbox. You do not need to add that group
manually. Do not treat an unfamiliar account as trusted just to clear a finding.

### An update takes a long time or a source build fails

Update shows the current step while checking packages, preparing acceleration,
backing up data, checking models and restarting service. The first source build
of the compiled core can take several minutes to build its encryption dependency.
Later builds reuse compiler caches. Accelerator preparation and full runtime
installs reuse the shared uv cache when a runtime carries uv, reading uv's own
index settings rather than pip's; filling that cache for the first time still
needs downloads.

A failed build shows its last error lines and saves the complete output in
the path printed under `~/.daecore/update-errors/`. The latest five failures
have separate logs; successful steps do not erase them. Copy a log elsewhere
if you need longer retention. Retrying update preserves
the normal recovery checks rather than bypassing them.

### `daecore uninstall --purge --yes` refuses before removing anything

**Cause:** purge needs a separate typed-intent token. Generic `--yes` is only
the affirmative half of the unattended contract.

**Fix:** preview without confirmation, or supply both unattended flags:

```bash
daecore uninstall --purge --dry-run
daecore uninstall --purge --yes --confirm-purge PURGE
```

For an interactive purge, omit both flags and type `PURGE` when prompted.
`--confirm-purge PURGE` alone does not bypass the normal interaction contract.

### Index uses the retired vector storage

Index schema 25 keeps generation metadata separate from shared encrypted text,
vectors and keyword pages. Each vector remains a float32 scale followed by one
signed byte per dimension. An older
index must be rebuilt; its vectors cannot be reused by
this runtime. The rebuild re-embeds every unique passage, so its duration depends
on corpus size and the serving device. Budget for a complete rebuild, not a
package-only update.

The updater can read the predecessor's metadata to plan that work. Serving and
memory projection refuse the old layout with a rebuild message. For explicit
repair, run `daecore refresh --all`. No old-format converter ships in the runtime.

### Recall reports a rejected relevance calibration

`calibration_rejected` means a packaged mapping is unreadable, malformed, or
belongs to a different selector policy. Recall returns at most three best-available
results without calibrated confidence; the MCP notice and `health` name the fault.
Repair the package through the normal update process. Rejected loads are retried.

`calibration_unavailable` instead means no mapping is packaged for the exact model,
runtime, and ranking pipeline in use. It makes the same small fallback explicit.
A mapping for one provider is never borrowed by another.

### `pip install` resolves multiple ONNX Runtime packages together

**Cause:** `fastembed` depends on the CPU distribution name
`onnxruntime`, while the CUDA wheel ships a parallel package that
provide the same import module. Removing CPU `onnxruntime` entirely makes
the GPU provider work but leaves Python package metadata broken.

**Fix:**

```bash
daecore setup --accelerator auto
```

To select the execution profile explicitly, use the troubleshooting setup path:

```bash
daecore setup --accelerator auto  # re-resolve for this machine
daecore setup --accelerator vulkan # Vulkan on Windows/Linux x64
daecore setup --accelerator cuda  # NVIDIA CUDA
```

If the execution-profile record is unreadable or damaged, run `daecore doctor
--verbose` for evidence. Profile changes refuse that state and preserve the record;
retrying the same change cannot repair it. Restore access or recover the verified
record from the runtime transaction before retrying. Do not delete it to force a
fresh configuration.

Verify with `daecore status` for the bounded serving posture and `daecore
doctor --verbose` for the exact execution-profile evidence. Doctor names the
active profile. Ettin serves with CUDA's `cuda-fp16` realization or the qualified
Vulkan graph. CPU-only profiles preserve fused order without Ettin reranking
and report that state in the result packet. A later plain `onnxruntime` install that shadows
the CUDA distribution is a distinct Doctor finding
(`runtime_provider_shadowed`) with the same repair. The transition verifies
the replacement runtime in a fresh interpreter and prepares its models
before activation; if anything fails, the previous runtime, its models, and
the profile record remain active and untouched.

Vulkan uses the CPU ONNX Runtime package plus a separately versioned native
WebGPU plugin, explicitly configured for Vulkan. An unavailable plugin is also
reported as an unfinished accelerator setup; use the same managed update to
repair it.

### Doctor shows a pending profile transition

**Cause:** an update stopped after it recorded the new execution profile as
pending and before it committed. A profile that changes corpus embedding
execution rebuilds the index inside the update, before the runtime pointer
moves, so one generation never mixes corpus vectors from different
realizations; until the update commits, the previous runtime and index keep
serving.

**Fix:**

```bash
daecore update
```

The update recovers its interrupted transaction, finishing it or restoring the
previous runtime, profile record and index; re-running it converges.
`daecore refresh` refuses while a transition is pending and names this command.

### Update refuses an encrypted-state schema

**Cause:** the staged runtime found an old pre-release `meta.enc` or
`erasure.enc` shape that it does not know how to interpret safely. Candidate
validation opens existing encrypted state read-only before activation, so this
refusal leaves both the state and the current runtime unchanged.

**Fix:** continue with the runtime that owns that state and do not edit, delete,
or relabel the encrypted file. This build intentionally ships no predecessor
reader or conversion command for those unsupported pre-release schemas.

### Configuration fails because `[embedder]` or `[reranker]` selects a model

**Cause:** model selection is release-managed. Daecore's embedder, reranker,
and classifier are evaluated as one product stack and bound to immutable
artifact manifests.

**Fix:** remove `[embedder]`, `[reranker]`, and any `lora_dir` settings, then
run `daecore update --models`. Official model changes arrive with a Daecore
update, which keeps the previous runtime's exact bundles protected until the
update verifies and commits; an update that cannot complete restores that
previous runtime and its bundles automatically. If that automatic restoration
itself cannot finish, the update says so distinctly and preserves its
transition journal — re-run `daecore update` to resume recovery.

### Preparing models after the cache isolation update

Newly prepared model bundles use private copies of verified cache bytes. Their
storage identity differs from older bundles that shared hard links. Before
activating a runtime with this contract, prepare its models with
`daecore update` and allow enough free space for the separate copies. Keep the previous runtime and its bundles until the
update is verified; existing model files are not converted in place.

### Doctor says model cache collection is constrained

**Cause:** collection cannot prove that an installed runtime has stopped using
one or more bundles. Missing, unreadable, malformed, or manifest-inconsistent
lease evidence fails safe; Daecore keeps the bytes instead of risking an
offline rollback or another installation sharing `DAECORE_MODELS_HOME`.

**Fix:** run `daecore update --models` in each installation sharing that model home.
It replaces a missing or invalid lease with the exact bundles it can prove
now. An older installed runtime may predate ownership records; in that
case collection stays safely constrained until that runtime is replaced or
collected. Do not delete a lease merely to recover disk space. The exact reason
and path appear in the `model-cache` finding of `daecore doctor --verbose`.

When a previously leased runtime disappears, Daecore records that observation
and keeps protecting its bundles. The lease is removed only if a later cleanup
still finds the runtime absent after seven days; returning in between resets
the absence window.

## Refresh / indexing

### When to use `daecore sync`, `refresh`, and `--cold`

Ordinary source edits should not require a rebuild command. Automatic sync is
on by default and watches every enabled registered corpus plus consented
native-memory mirrors. It also replays edits and deletions that happened while
the daemon was being replaced. Check it with `daecore sources`.

Run bare `daecore sync` for an explicit complete catch-up. It reconciles every
enabled registered corpus and consented native-memory mirror, uses the normal
cache-aware build path, never selects `--cold`, and checks the full built-in
native provider catalog for newly available sources. The default-on daily pass
performs the same discovery; new sources still require explicit `sync connect`
consent. `daecore sync --auto`
catches up first and enables automatic sync only after every source succeeds;
`daecore sync --off` turns both automatic lanes off while leaving the daemon,
MCP, and manual reads available.

A bare `daecore refresh` re-indexes ONLY the current workspace (the repo
resolved from your cwd); `daecore refresh --all` rebuilds
every registered workspace. Both normally reuse compatible classifier facets
and vectors, so a refresh with no source changes may perform no model
inference; an embedder or classifier change invalidates the corresponding
cache.

`daecore refresh --all --cold` is the clean-room diagnostic path. It discards
any unserved resumable candidate and recomputes classifier facets, corpus
vectors, and generated-memory vectors. It is intentionally more expensive and
is not needed for routine synchronization. The currently served generation
remains readable until the cold candidate passes verification and the atomic
pointer flips.

An interrupted ordinary refresh preserves exact-contract work in its unserved
candidate and adopts it on the next run; use `--cold` only when intentionally
discarding that work. Before inference starts, refresh reports exact reusable
and newly generated vector counts. A determinate phase shows one bar without a
spinner. Remaining-time ETA stays hidden until throughput is stable and is
removed if the estimate becomes unreliable — it must not begin low and count up.

The watcher is a low-latency delivery path, not a long-build watchdog or the
publication authority. Bounded per-domain queues coalesce saves, retry
temporary maintenance failures with backoff, and escalate repeated failures
to an authoritative workspace/native-source recovery.

The daemon separately polls `~/.daecore/daecore.toml` once per second and acts
after two stable observations. A workspace-policy edit normally queues its
cache-aware generation build within one to two seconds. Global ignore or
global-ignore changes queue one all-workspace cached build. Invalid authority bytes
leave the current generation readable and pause corpus synchronization only;
fixing and saving the file resumes automatically. Native and mirrored-memory
work is not part of that pause, and Daecore never applies mirror lifecycle
changes to the live host files. Offline authority edits are reconciled at the
next daemon start, and an unavailable workspace resumes automatically when its
root returns.

Model, index-path, LoRA, or other hard geometry changes do not half-apply in
the background. Run plain `daecore refresh` to apply them; it automatically
selects the required all-workspace cold build.
The previous generation remains readable until the verified pointer flip.

### Doctor reports an owed classifier transition

Run:

```bash
daecore memory reclassify
```

Use this only for the journal-bound transition Doctor reports. The command
refuses when no classifier transition is owed; it is not a general restamp
control. An owed transition restamps corpus facets and generated-memory records
under the active classifier contract without rebuilding source chunks or
re-embedding vectors.

### `daecore refresh` reports `chunks: 0`

**Cause:** the workspace stanza's `[[sources]]` paths in
`~/.daecore/daecore.toml` do not match anything.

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

There is no containment override. Add the external material to a registered
workspace of its own, or place an intentional copy inside this workspace.

### Refresh hangs at "embedding chunks..."

**Cause:** model download in progress. fastembed/HF lazy-fetch on first
use, so the process can look idle while the model downloads.

**Fix:** wait. If you want determinism, run `daecore update --models` first: it
downloads and verifies any missing model before indexing needs it. For repeated indexing of fastembed-native models without
re-download, `HF_HOME` or `HF_HUB_CACHE` should point at a
persistent location; the managed default bundles live under
`~/.daecore/models/managed/` regardless.

### `daecore doctor` warns `build-residency`: an automatic index rebuild was deferred

**Cause:** the daemon planned a background whole-index rebuild, but the
memory probe found that the embedder and classifier cannot fit beside live
serving on this host. The daemon never takes the installation offline on
its own: it records a durable skip marker and keeps serving the previous
generation. `daecore status` shows the same marker.

**Fix:**

```bash
daecore refresh --all
```

The refresh re-evaluates available memory at admission. If a live build now
fits, it runs normally; if not, the rebuild enters exclusive offline
maintenance automatically — no flag needed — stopping the daemon for the
window and restarting it afterward. A successful whole-index rebuild clears
the marker.

### `daecore doctor` fails `index-generation`: publication did not complete

**Cause:** a refresh was interrupted between the atomic pointer flip and
the post-flip source reconciliation (crash, power loss, Ctrl-C). The
served generation is newer than the one it replaced and keeps serving;
only its completion is missing.

**Fix:**

```bash
daecore refresh --all
```

The whole-index refresh detects the incomplete publication and finishes it
in place — source reconciliation plus the completion receipt — instead of
running a full rebuild. If completion is withheld again (sources kept
changing during reconciliation), the generation still keeps serving and a
rerun retries the completion.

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

**Cause:** the cross-encoder reranker failed to load or failed mid-serving
(driver reset, out-of-memory) under a profile that serves it. Daecore retires
the failed session, keeps serving fusion order, marks the response and
`/health` degraded, and retries under one bounded shared circuit-breaker —
repeated consecutive failures latch the role suspect instead of hammering a
failing device. Under the CPU profile, fusion-only is the designed serving
posture, not a degradation.

**Fix:** run `daecore doctor --verbose` for the exact failed role. When it
reports a missing or damaged model, run `daecore update --models`: it verifies the
model with a real maximum-shape inference, then restarts Daecore, which
clears the breaker. If the active execution profile itself is wrong, use `daecore setup --accelerator auto` (or
the exact profile Doctor names). Model identities come from the Daecore
release and cannot be overridden in `~/.daecore/daecore.toml`. No profile
change or index rebuild happens automatically on a steady-state GPU failure.

## Schema / index lifecycle

### `SchemaMismatchError: index schema_version does not match this runtime`

**Cause:** the on-disk index was built by a different schema owner than the
current runtime.

**Fix:**

```bash
daecore refresh --all   # builds one current-schema global generation
```

Refresh reuses only byte-identical text under the complete embedding contract.
The preflight prints exact reusable and new-vector counts; runtime depends on
the misses, active provider, and classifier work, so no fixed duration is
promised. Only the current schema serves: an index on any other version
refuses both retrieval lanes until the rebuild completes, so plan the refresh
before recall is needed rather than during.

### `ValueError: ... must match ^[a-z][a-z0-9_]{0,31}$`

**Cause:** a `[[sources]] name = "..."` value has uppercase letters,
hyphens, or starts with a digit. Source names are stable provenance and
diagnostic identifiers, so Daecore restricts them to a portable identifier
grammar.

**Fix:** rename. `"how-to"` → `"how_to"`, `"How"` → `"how"`,
`"3rd-party"` → `"third_party"`.

### `AuthorityConfigError: schema_version = 2 is required`

**Cause:** the installation authority at `~/.daecore/daecore.toml` is from an
older layout or its required schema marker was edited or removed.

**Fix:** this release reads only the current configuration authority and has no
automatic converter. If the marker was hand-edited, restore
`schema_version = 2`, then run `daecore doctor`. If the whole authority is an
older layout, restore a verified current-schema backup or perform a clean install;
do not relabel old bytes as schema 2. Repository schema-1 files are bounded
workspace-intake inputs, not live installation configuration.

## MCP wiring

### Tools don't appear after an MCP config edit

**Cause:** the MCP host caches server registrations. A fresh registration
needs a full host restart; reloading the current window is not enough.

**Fix:** quit the host entirely and reopen. Then confirm the registration
Daecore actually owns is present — `mcpServers.daecore` in the active Claude
profile's `.claude.json`, `~/.cursor/mcp.json`, or the Copilot CLI and Agent
Host `mcp-config.json` target(s), or
`[mcp_servers.daecore]` in `<CODEX_HOME>/config.toml` — each carrying a
`_daecore_owned` sentinel.

```bash
daecore setup --check
```

If a row is stale or missing, run `daecore setup --refresh-templates` from the
installed runtime rather than hand-editing the file: setup renders the relay
command, its stable script path, and the daemon environment together, and a
hand-written entry drifts from them on the next update.

### Tools still behave like the old install after reinstalling Daecore

**Cause:** an existing MCP connection can keep talking to the daemon that
was already running. Daecore does not mutate a live Python process in
place. Current launchers compare the daemon pidfile and `/health` runtime
fingerprint against the installed package and replace stale daemons on the
next MCP attach.

**Fix:** run `daecore restart`, then try a Daecore tool again. Existing MCP
connections reattach automatically after a compatible daemon restart or update;
no manual host reconnection is needed. Daecore also replaces a proven stale local
daemon automatically on the next attach. If it cannot prove ownership of the
listener, it leaves it untouched and reports the exact blocker. Source-checkout
edits alone do not change a normal non-editable daemon; reinstall or update the
package when you want the user runtime to absorb source changes.

### A recall tool returns "(no matching ... found above threshold)"

**Cause:** same as `daecore search`'s "no matches" — threshold too strict
or query out of distribution.

**Fix:** lower the threshold via the tool's `threshold` parameter
(default 0.20 for MCP tools, 0.30 for CLI). The agent can do this
without asking the user.

### The daemon cannot bind its port

`cannot bind 127.0.0.1:7424` means another Daecore daemon or another program
already listens on the port. Run `daecore status` first: when it reports a
running daemon, restart it with `daecore restart` rather than stopping a process
by hand. When another program owns the port, choose a free one in
`~/.daecore/daecore.toml`:

```toml
[setup.daemon]
port = 7431
```

Run `daecore setup` to refresh the selected agent connections, then
`daecore restart`. Start new sessions in those agents so they load the updated
connection settings. A plain `daecore serve` uses the configured port; an explicit
`--port` or `DAECORE_DAEMON_PORT` overrides it. Keep those overrides consistent
with the connection you intend to use.

### Tool call or CLI search hangs or times out

**Cause:** the daemon is reachable, but a tool handler or proxy session
is not completing. Codex may show its own tool timeout; hosts without a
client-side deadline can appear to hang indefinitely.

**Fix:** MCP tools and CLI search share a 30-second execution deadline.
CLI startup and attachment have a separate preparation budget (default 30
seconds), followed by a fresh 45-second response allowance. A daemon timeout
prints `Search failed` with `Retrieval timed out after 30 seconds`; JSON mode
returns a retryable `deadline_exceeded` envelope. Both modes exit 1. A full
worker pool instead returns `operation_refused` and asks you to retry shortly.
When a timeout repeats, inspect:

```bash
daecore doctor
```

and check `~/.daecore/mcp_events.jsonl` for `mcp_tool_timed_out`,
`mcp_tool_busy`, `mcp_tool_timeout_hard_exit`, or `mcp_connection_failed`.
For CLI search, check `~/.daecore/daemon_events.jsonl` for `retrieval.runtime`
with outcome `timed_out`, `busy`, `late_finished` or `hard_exit`.
Active/recent proxy state is best-effort in
`~/.daecore/mcp_connections.json`. When a tool exceeds the native deadline,
Daecore returns a structured timeout error immediately. If the worker is still
running after the hard-exit grace
(`DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC`, default 5s), the daemon terminates so the
launcher can respawn a clean process instead of leaving a runaway Python worker
burning CPU/RAM. The same containment applies to CLI retrieval. Zero grace,
watchdog creation failure or connection loss can prevent the timeout reply
from arriving. A client response timeout says the request may still be running;
it does not establish that the daemon is unavailable. Attachment release still
gets its own two-second attempt and never replaces the search outcome.

`mcp_connection_closed` is connection-lifecycle telemetry, including sessions
that the stable relay deliberately replaces before reconnecting. It remains in
the raw event log, but it is not current status and does not by itself make
Doctor warn.
Recent `mcp_connection_failed` and `mcp_tool_timeout_hard_exit` events remain
actionable; recovered hard-exit history ages out of the default doctor view.

For the current operator view, run:

```bash
daecore status
```

Status takes one bounded snapshot. It reads the daemon pid/heartbeat and at
most one short local `/health` response, plus bounded workspace, sync, model,
index, and maintenance owners. It never starts the daemon, tails logs, waits
for another operation, or changes state. Use `daecore doctor` for explanation
and `daecore doctor` for complete evidence.

## Installation maintenance

### Commands refuse because maintenance is active

**Cause:** an offline operation is running, or a previous operation stopped
before it could safely reopen the installation. The durable barrier prevents
new writes, daemon background mutation, and content serving from racing a
partially completed restore, import, migration, relocation, or uninstall.

**Fix:** inspect the sealed state first:

```bash
daecore status
```

When the journal proves exactly one safe continuation or rollback, the next
admitted mutation or daemon/MCP demand start applies it automatically before
doing its own work. If status reports corrupt, ambiguous, or incompatible
evidence, preserve the files and run the named owning command with the
compatible runtime. Do not delete the barrier merely to make commands run;
that can expose a partially cut-over installation.

## "Everything seems to work but retrieval feels off"

In rough order of effectiveness for typical corpora:

1. **Use `daecore search`** for quick spot-checks. Run `daecore doctor`
   to check integrity, and `daecore status` to see indexed workspace totals.
   Use `daecore sources` to check each source's connection and catch-up state.
2. **Read the search notices.** Missing workspace scope, an unavailable model,
   or incomplete index coverage can narrow the result. Resolve the named cause
   before judging relevance.
3. **Audit the stored source evidence and layout.** Run `daecore doctor` to verify the current generation's report. Use `daecore sources --workspace WORKSPACE --path RELATIVE_PATH` for one file's stored admission and parser disposition. `WORKSPACE` is its name, or the copyable `NAME@SUFFIX` form printed when names collide. If the file was assigned the wrong shape, adjust its structure (for example, ensure dated-entry bullets follow `- TYPE (YYYY-MM-DD): body`) and refresh the index.
4. **Check scope.** Compare `daecore search QUERY -w WORKSPACE` with the same
   query across `--all` workspaces. This can reveal an overly broad corpus;
   file counts alone do not establish a relevance problem.

## Where to file bugs

[https://github.com/tuan-hg/daecore/issues](https://github.com/tuan-hg/daecore/issues)

Include the full output of `daecore doctor`, the relevant redacted stanza from
`~/.daecore/daecore.toml`, and the exact command + error.

## Restoring from a checkpoint

Ordinary restore requires an authenticated version-2 checkpoint. Its manifest
binds the complete inventory, capture metadata, installation identity, and key
envelopes to the installation key. Even empty backups require initialized key
custody; run `daecore setup` before creating the first backup.

Before installing this format change, preserve existing backups and the runtime
that can recover them. Create and verify a new authenticated checkpoint from the
intact installation before relying on ordinary restore. Older checkpoints remain
untouched and require explicit offline recovery or conversion in a separate
trusted environment; ordinary restore does not convert them automatically.

Use restore only for necessary recovery, such as integrity damage. It is hidden
from ordinary help but remains callable when Doctor cannot run. Preview a trusted
same-installation backup first:

```text
daecore memory restore daecore-backup/ --dry-run
daecore memory restore daecore-backup/ --dry-run --json
```

Daecore verifies the backup and reports its identity, contents and destination.
Preview replaces nothing, starts no daemon and takes no maintenance fence. Full
verification uses temporary scratch; read-only SQLite may create empty WAL/SHM
coordination files. Installation content and backup bytes stay unchanged.
If the backup cannot be verified, or the live installation's key, identity or
erasure record cannot be proved, preview reports a refusal and leaves both
untouched. A live store whose content is damaged is listed with the reason
instead: restore replaces it and keeps what it holds once restore stops
Daecore in `~/.daecore/recovery/damaged-<id>/`, which you can delete once you
no longer need it. Forgetting memory later does not reach that copy. If the
store is too damaged to show which erasures it recorded, the preview says so:
memory erased after the checkpoint then stays erased only if the erasure ledger
still records it.

Run without `--dry-run` to review and approve the replacement. JSON application
requires `--yes`; there is no `--force`. Restore rechecks the backup and live state,
holds the maintenance fence while replacing canonical state and rebuilding the
index, then verifies before reopening. Permanently erased memories stay erased.
A failed restore rolls canonical state and the index back together. If rollback
also fails, its recovery snapshot is retained and the error names the recovery action.
An empty backup means the restored installation will contain no saved memory.

### Preparing for pinned daemon transport

The local daemon now requires HTTPS pinned to the certificate in its private
identity file. A runtime using this protocol cannot adopt an older HTTP daemon.
Before installing it, stop the previous daemon through its owning runtime,
prepare the candidate runtime and models, refresh the stable relay, and reconnect
MCP hosts. Do not disable certificate verification or change an HTTPS URL to HTTP
to bypass an identity failure. These are preparation steps for an authorized
installation; source validation does not perform them.

On Windows, newly published credentials receive private ACLs before their bytes
are written. Explicitly trusted readers and managed host sandboxes retain access.
If the credential directory lets an untrusted principal replace files, publication
refuses and reports the directory to repair. Existing user-authored configuration
grants require an explicit repair; they are not silently rewritten.
