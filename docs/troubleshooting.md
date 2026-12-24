# Troubleshooting

This guide finds a problem by its symptom and gives the fix. Start with the
line the failing command printed, or with Doctor. To install, see the
[quickstart](quickstart.md); for routine work, [everyday use](usage.md).

> [!IMPORTANT]
> Keep Daecore's files and logs as they are before trying a repair: recovery
> often needs them.

| Area | What you see |
|---|---|
| **Install and setup** | [`daecore` is not found after installing](#daecore-is-not-found-after-installation) · [Setup waits for memory or stops at the model check](#setup-waits-for-memory-at-the-model-check) · [Setup refuses a source checkout or per-user install](#setup-refuses-an-editable-runtime) · [Setup refuses a cloud-synced or network folder](#setup-refuses-a-cloud-synced-or-network-home) · [Doctor reports access by another Windows account](#doctor-reports-access-by-another-account) |
| **Updates and settings** | [An update or model download fails, or stopped mid-run](#an-update-or-model-preparation-fails) · [An update stops because it cannot read a workspace](#an-update-stops-because-it-cannot-read-a-workspace) · [A setting or stored format is refused](#configuration-or-a-stored-format-is-refused) · [An unattended `uninstall --purge` is refused](#purge-refuses-an-unattended-request) |
| **Indexing** | [Unsure whether to run `sync`, `refresh` or `--cold`](#when-to-use-daecore-sync-refresh-and---cold) · [A file is missing from search or marked left out](#a-file-is-missing-or-refresh-finds-no-passages) · [PDF, Word, PowerPoint and HTML files are not read](#pdf-word-powerpoint-and-html-files-are-not-read) |
| **Search** | [Search results look wrong or incomplete](#results-look-wrong-or-incomplete) · [Search reports `unconfirmed_no_reranker`, or reranks only part of its results](#a-search-reports-unconfirmed_no_reranker-or-reranks-only-part-of-its-results) · [A question is refused as too long](#a-question-is-refused-as-too-long) · [An exact-word search misses a saved memory](#an-exact-word-search-misses-a-memory) |
| **Agent connection** | [Daecore's tools do not appear in your agent, or identity fails](#tools-do-not-appear-or-the-connection-has-the-wrong-identity) · [The service cannot bind its port](#the-daemon-cannot-bind-its-port) · [A tool call or CLI search hangs or times out](#tool-call-or-cli-search-hangs-or-times-out) |
| **Maintenance and disk** | [Commands refuse because maintenance or recovery is active](#commands-refuse-because-maintenance-is-active) · [Daecore uses more disk space than expected](#understanding-disk-use) · [Status warns that retained files need attention](#status-warns-that-retained-files-need-attention) |
| **Moving and recovery** | [An export file does not open, or its code was not shown](#an-export-file-does-not-open) · [The other device still uses a change you undid](#the-other-device-still-uses-a-change-you-undid) · [An import was interrupted](#an-import-was-interrupted) · [The old folder stays behind or the service stopped after a move](#the-old-folder-is-still-being-removed-after-a-move) · [You need to restore saved memory from a checkpoint](#restoring-from-a-checkpoint) |

## Start here: `daecore doctor`

When a step fails, Daecore names the next step, usually on a line that starts
with `fix:`. Follow it first. For example, when another Windows account can
change files in Daecore's folder, the failure ends with:

```text
fix: remove other accounts' write access to that folder, then run the command again
```

When there is no such line, or something seems wrong without an error, check the
installation:

```bash
daecore status
daecore doctor
```

- **`daecore status`** reads a quick snapshot without starting the service or
  repairing anything. When the service refuses agents' reads, for example
  during an integrity breach or with a search index it cannot use, status
  says why on the state row, names the fix and ends with `▲`. It also ends
  with `▲` whenever the state row says `needs attention`, or when an update,
  restore or similar work stopped part way and needs recovery. For example,
  `runtime ownership unresolved` can mean that the service was killed and left
  its record behind; run `daecore restart`.
- **`daecore doctor`** runs its checks and reports each problem with its fix; it
  never repairs or rebuilds. `daecore doctor -v` shows every check. Some checks
  wait for conflicting work, and Ctrl-C stops Doctor without cancelling that
  work.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/terminal/doctor-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/terminal/doctor-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/terminal/doctor-dark.svg">
  <img src="../assets/terminal/doctor-light.svg" alt="daecore doctor lists nine areas. Eight pass. Backups &amp; recovery failed because no verified backup exists, and the row beneath it gives the fix." width="640">
</picture>

*Example of a run that found one problem. Times are left out.*

Doctor checks that Daecore works, not what memory holds: `daecore memory health`
lists the memories whose sources need a second look.

- A completed Doctor run exits `3` for a left-out file that you can repair, a
  file that has waited more than 24 hours for a read, or a folder that Daecore
  has been unable to list for more than 24 hours. This includes an indexed file
  that is waiting for Daecore to read an edit. Run `daecore sources` for the
  paths. Other findings that only need attention exit `0`. A failed or
  incomplete diagnosis exits `1`, and an interrupted one exits `130`.
- Missing keys or unreadable files can leave dependent checks unavailable while
  the others finish.
- Temporary GPU pressure can leave model checks unavailable without meaning the
  models need downloading again.

A connected agent can run these checks for you. Setup installs the
`daecore-management` skill for
[agent apps that load skills](integrations/README.md#setup-skill-and-other-mcp-hosts),
so you can ask in your own words, for example
**"Why can't Daecore find docs/previews.md?"** or
**"Review this workspace's flagged files."** The agent reads the same reports
as this page and applies a repair only when your request covers it.

### When an agent diagnoses a call

An agent can call Daecore's `health` tool for a compact report of readiness, the
memory waiting to become searchable, and each model's routes, current failure
and recovery. Its outcome is `healthy`, `degraded` or `unavailable`; a healthy
report does not show that particular evidence exists.

- A problem count, such as pending search updates, appears only when it is not
  zero, so a missing count means none. A count that could not be read is null.
- On a readable index, `content.corpus_chunks` counts the passages recall can
  return; an unknown count is null. With no workspace registered, memory alone
  is a normal setup and the count is 0.
- Add `include: ["telemetry"]` only when latency, faults, disk, capacity or index
  figures help; `citations` and `code_references` add the two
  [review queues](reference/mcp-results.md#review-queues).
- `health` does not run the models or replace Doctor's checks.

### Reading agent activity in status

Status counts the MCP requests agent apps and scripts made, including retries,
refusals and failures, so one batch inspection can add many calls for a single
chat message. Agent apps appear under
[the names their clients recorded](integrations/README.md#how-agents-are-named).

Failed calls from the last 24 hours appear as **Agent tool errors**, grouped by
tool. `daecore status -v` adds each group's error code, or
`no error code recorded` for an older counter. They are past failures, not a
current fault.

## Installation and setup

### `daecore` is not found after installation

1. Check that the application folder your installer reported is on the
   terminal's PATH. Run `uv tool update-shell` or `pipx ensurepath`, then close
   and reopen the terminal. A terminal inside VS Code or another editor gets the
   PATH the editor started with, so close every window of the editor and start
   it again; reopening only its terminal is not enough.
2. In PowerShell, `Get-Command daecore -All` shows competing commands. If more
   than one installation remains, follow
   [switching installers](quickstart.md#switching-installers).
3. To diagnose without the command, run Python from Daecore's tool environment,
   using the path uv or pipx reported rather than a system Python. In
   PowerShell, replace the quoted path first:

   ```powershell
   & 'PATH/TO/DAECORE-VENV/Scripts/python.exe' -m daecore doctor -v
   ```

   This selects the same managed runtime as the installed command.

After fixing PATH, reopen the terminal and run `daecore doctor` normally.

### Setup refuses an editable runtime

Host connections must not change whenever a source checkout is edited, so setup
refuses to connect agent apps to Daecore run from one. Run setup through the
installed `daecore` command instead. `daecore setup --check` still works from a
checkout, because it only inspects managed files.

Setup also refuses with "Daecore was installed into Python's per-user folder"
when pip put the package there, for example after reporting "Defaulting to user
installation". Setup cannot build its managed runtime from that copy, and
changes nothing. Run `pip uninstall daecore daecore-core`, then reinstall with
uv or pipx.

### Setup refuses a cloud-synced or network home

Daecore's encrypted store and service state need a local filesystem. Setup
refuses a network filesystem, a cloud-backed placeholder folder, or a location it
cannot verify. A folder name associated with a sync service is a separate
advisory.

- **A new installation:** run setup once with `DAECORE_HOME` set to a folder on a
  fixed local drive. Setup records that folder as Daecore's location, so clear
  the variable afterwards.
- **An existing installation:** run `daecore relocate PATH` with a local folder.
  Setting `DAECORE_HOME` never moves existing files.

Relocation renames the folder when the destination is on the same drive, and
otherwise copies it and checks the copy. Daecore stops briefly, records the new
location and starts again there, and agent apps reconnect by themselves.

- Before copying, it checks the space it needs; a shortfall leaves the original
  folder untouched.
- If the move is interrupted before the new location is recorded, the original
  folder stays in use. Once it is recorded, the move is completed rather than
  undone.
- Agent app files you edited by hand to start Daecore from inside its folder are
  not changed. The result lists them so you can use the connection command
  from `daecore setup`.
- The old folder is removed once nothing uses it; see
  [the old folder is still being removed](#the-old-folder-is-still-being-removed-after-a-move).

Relocation refuses when:

- `DAECORE_HOME` is set, in the terminal or saved for your account, because the
  variable outranks the recorded location. The refusal says how to clear it.
- `DAECORE_MODELS_HOME` names a folder inside Daecore's folder.
- The installed `daecore` command is older than the runtime. Run `daecore update`
  first.

`--force-virtualized-fs` on full setup accepts only the folder-name advisory. It
does not override a network, cloud-backed or unverifiable filesystem, and Doctor
keeps showing that the advisory was acknowledged.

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

### Setup waits for memory at the model check

Setup checks each model by loading it once, so the check needs free memory while
it runs. When other programs hold that memory, the model's row shows
`waiting for free memory`, or `waiting for free GPU memory`, with the free and
needed figures, such as `325/432 MiB`. The check tries again as memory frees.

A first setup run at a terminal keeps waiting until memory frees or you press
Ctrl-C. A setup run with `--yes` or without a terminal, or one on an installation
whose models already passed, stops waiting after three minutes for each model.
When setup turns on GPU acceleration before this check, the GPU check also stops
waiting after three minutes; setup then checks the models on the CPU, which waits
as above, and ends **Set up in part**. Daecore then runs on the CPU, and running
`daecore setup` again tries the GPU once more.

Setup tests the models a second time at the end, while Daecore runs, so that
test needs the same memory again. If it is not free, setup shows
`Waiting to test the models again`, waits up to three minutes and checks once
more.

If setup stops with **Models — not enough free memory**, close programs that use
a lot of memory, such as browsers, virtual machines or other model servers, then
run `daecore setup` again. Finished steps are kept, and a first setup connects
your agents only after the models pass. Until then, `daecore status` reports
`needs attention · setup not finished`.

Before it downloads anything, setup compares what the models need with the
device:

- **This device does not have enough memory for Daecore's models** means the
  installed memory is below what the models need, so nothing was downloaded.
  [What to expect](../README.md#what-to-expect) lists the measured figures.
- **Free memory is low for the model check** is a warning: setup continues and
  waits at the check.

The background service waits the same way when it starts while memory is
short. `daecore status` then shows a **Warming** row with the same figures, agents
are told to retry shortly, and the service finishes starting by itself once
memory frees.

### Setup keeps the CPU on a device with a GPU

With automatic acceleration, the default, setup times the GPU against the CPU
on Daecore's own models. The reranker's speed decides the result. A clear GPU
win selects the GPU, and a tie or a slower GPU selects the CPU. If the timing
cannot finish or varies too much to decide, setup keeps the same GPU profile
if it was already serving, or uses the CPU. `daecore status` shows the result
and reason below **Compute**.

When the CPU is faster, Daecore deletes the GPU software it downloaded for the
comparison. A later comparison downloads it again.

In automatic mode, `daecore update` also compares the two devices when it
has no usable measurement or detects a different GPU, driver or runtime.
Even an update to the same version can download GPU software and take several
minutes. A switch can require rebuilding the index. Model-only updates skip
the comparison.

- **The GPU cannot run Daecore's models on this driver** means the GPU driver
  refused the models, so the CPU serves. Update the GPU driver, then run
  `daecore setup --accelerator auto`. Automatic setup retries when it detects
  a change to the GPU, driver or GPU runtime. After an update it cannot see,
  such as a new Linux graphics stack, choose the route by name, as below.
- **GPU timing out of date**, in status, Doctor or an update, means the GPU,
  its driver or Daecore's GPU runtime changed since the timing, the timing did
  not finish, or a different route is now serving. Run
  `daecore setup --accelerator auto` to repeat an inconclusive check. If the
  comparison cannot finish during an update, Daecore warns you and keeps the
  working device if it still passes verification. The same inconclusive result
  does not trigger a new download on every update. Slower live searches alone
  do not trigger a new comparison.
- To choose the route yourself, run
  `daecore setup --accelerator <cuda|vulkan|metal|cpu>`. Setup keeps that
  choice and does not time it.

### An update or model preparation fails

Read the failed step and the saved log path. Update prepares the new runtime
before selecting it, so a failed preparation does not mean the new runtime
became active. Check `daecore status` and the reported recovery action before
retrying.

Until a later update, full `daecore setup` or `daecore setup --accelerator`
succeeds, `daecore status` shows why the newest update did not finish under
**Last update**, with its fix. If an update stops before it
changes anything, Daecore closes it as undone. If it stops after its rollback
copy, the next service start undoes it and serves the version already installed
so agent apps are not kept waiting; run `daecore update` again to retry. An
update you run yourself finishes that earlier update instead.

A successful model download alone cannot clear a failed software update.
If status cannot verify the latest update result, run `daecore doctor`.

- Package preparation can need downloads, and a core build toolchain when no
  matching wheel exists; see
  [core builds](https://github.com/tuan-hg/daecore/blob/main/core/README.md).
- When the reported action calls for repairing the pinned models, run
  `daecore update --models`.
- Setup's `--accelerator` option selects an execution profile; it does not choose
  a model.
- If the profile record itself is unreadable or inconsistent, keep it and follow
  Doctor's evidence. Deleting it to force a new profile can discard the state
  recovery needs.

### An update stops because it cannot read a workspace

Some updates change how Daecore splits or stores files, so it must read every
file again to rebuild the index. If an indexed workspace is disabled or its
folder cannot be read, the new index would lose it. The update then stops before
it pauses Daecore, changes nothing and names the workspace.

- If its folder is on a drive that is not connected, reconnect it.
- If the folder moved, run `daecore add NEW_PATH`.
- If the folder was replaced at the same path, such as by a fresh clone, run
  `daecore add PATH`.
- If the workspace is disabled, run `daecore enable WORKSPACE`. No rebuild can run
  while every workspace is disabled.
- If you no longer need the workspace, run `daecore remove WORKSPACE`. Saved
  memories and the original files stay.
- If the workspace is not registered, someone deleted it from `workspaces.toml` by
  hand. Run the `daecore remove` command that the update shows.

Then run `daecore update` again. Other updates keep what the index already holds
for such a workspace. `daecore refresh --all --cold` always needs every indexed
workspace.

### Update progress and duration

An update that installs a runtime or changes stored data has six numbered steps,
shown as `step 4 of 6`: check the installation, pause Daecore, save a recovery
copy, prepare the new version or data, test it and restart Daecore. When nothing
is to restart, the last step finishes the installation instead. Each finished
step keeps its time, and a step that fails shows its cause.

- When an update rebuilds the index in the foreground, each workspace shows its
  current step (**Finding files**, **Looking for changes**, **Indexing files**)
  with the current folder or file, followed by **Indexing memories**. An update
  that changes how text is split into search words starts with **Updating
  keyword search**.
- When new settings leave workspace indexing to automatic sync, update reports
  that workspace files are queued and points to `daecore status --watch`, where
  the **Workspace files** row shows the background progress.

An update from source compiles the core only when its build inputs change, and
otherwise reuses a verified cached core. Missing or incompatible cache evidence
means a build; it never skips validation.

### Configuration or a stored format is refused

Fix the file and key the command names, using [settings](configuring.md).

- A `daecore.toml` or `.daecoreignore` inside a repository has no effect; only
  the installation's settings file counts.
- Model names, index locations and other choices a release owns cannot be set.
- An unknown key and a near-miss key are reported differently. Read the actual
  message rather than assuming an ignored key took effect.

For a stored-format mismatch, keep the data and the runtime that can read it. An
index may need rebuilding, while unsupported memory or recovery state needs the
recovery path the message names.

> [!WARNING]
> No version-number edit, delete-and-retry or converter makes every old format
> readable. Deleting or relabeling the data can lose it.

### Purge refuses an unattended request

Purge requires both affirmative approval and the exact destructive token.
Preview first; consult the [purge contract](reference/approvals.md#uninstall-and-purge)
for the interactive and unattended forms. `--yes` alone does not authorize it.

## Indexing

### When to use `daecore sync`, `refresh`, and `--cold`

- **`daecore sync`** catches up enabled workspaces and approved agent memory. It
  can find a new source without granting consent to it. `sync --off` turns
  automatic sync off, and `sync --auto` catches up before turning it on. See
  [synchronization](usage.md#synchronization).
- **`daecore refresh`** rebuilds the index when a finding calls for it. It
  selects the workspace your current folder belongs to, and `--all` selects every
  enabled workspace. A model or index-format change that invalidates reusable
  work instead rebuilds the whole installation from scratch, even without
  `--all`, and the command says so.
- **`daecore refresh --all --cold`** discards resumable work and recomputes the
  model outputs. Use it only as a last resort, when a finding or Doctor calls for
  it; otherwise compatible cached work is reused.

If the service cannot import agent memory, `daecore status` and
`daecore sources` show up to five failures and count the rest. The agent's
`health` tool gets the count without the file names. A manual sync reports
its own results. The service clears a file's warning when it sees that file
recover. It retries temporary errors, but if only you can resolve a problem
it waits for a file change or the next daily check.

A rebuild keeps the previous index serving until a verified replacement is
published. If memory cannot hold both, a foreground refresh can stop serving
under maintenance, while an automatic background rebuild is deferred and reports
the action to take. A deferred rebuild leaves the old results available, not
current results proved fresh.

If the index itself is damaged, `daecore refresh` says so and builds a new one
from your files and saved memories. Neither is changed. Searches wait until the
new index is ready. A computer short of memory may refuse this rebuild; close
other programs and run it again.

### Files of a deleted workspace are left over

`daecore doctor` reports this when the search index holds a workspace that
`workspaces.toml` no longer names, usually after someone deleted it there by hand.
Run the `daecore remove` command that Doctor shows. It clears the indexed files and
the workspace's section of `daecore.toml`, and keeps saved memories and the original
files. To keep the workspace instead, put its entries back in both files.

A plain name always means a workspace that is still listed. When a listed and a
deleted workspace share a name, Doctor shows the deleted one as `NAME@SUFFIX`.

### A file is missing or refresh finds no passages

```bash
daecore sources
daecore sources -w WORKSPACE --path docs/example.md
```

Replace the workspace with its displayed name or qualified name. Check whether
the file exists, belongs to a declared or discovered source, passes the ignore
rules, and has a supported format. A source's `files` lines read from
its folder, and a line without a `/` matches at any depth below it. Sources
resolving outside the workspace root are refused. See
[source matching](configuring.md#ignore-policy).

A successful file scan does not prove that its replacement index was published.
Read publication and pending-work notices. Fix an invalid settings file before
requesting document work; ordinary reads can retain the accepted settings while
strict setup and rebuild operations refuse the invalid file.

### PDF, Word, PowerPoint and HTML files are not read

Daecore reads these formats in a sandboxed process of its own, and pauses them
when it cannot confirm that the sandbox holds. `daecore doctor` then reports
that reading them is paused. Passages read earlier stay searchable, and Markdown
and plain-text files are still read.

1. Run `daecore restart`. Daecore checks the sandbox again when it starts.
2. Run `daecore doctor` again. The finding should be gone. The files that waited
   stay queued, and Daecore reads them once the sandbox holds.
3. If the finding stays, report it with the output of `daecore doctor`.

When Daecore runs from a package without its own runtime, the sandbox cannot be
set up, so Doctor reports the pause without a fix.
[Document formats](reference/document-formats.md) lists the reader's limits.

## Search results

### Results look wrong or incomplete

Check the result's notices, the workspace scope and the file's indexing decision
before judging the ranking. `daecore search --inspect REF` reads one exact
result. Compare a named workspace with `--all` only when you mean the broader
document scope: saved memories and connected agent memory are shared either way.

For agents:

- Use `browse` first for exact words, identifiers, dates or a topic's earlier
  versions, and `fetch_stats` for counts.
- An empty `browse` page can still have a cursor: continue before changing the
  query. Otherwise its `next` suggests changes, such as matching any word, fewer
  words or other memory states.
- An unresolved-workspace notice names the workspaces the request can select.
  With no workspace registered, memory alone is normal and needs no such notice.

### A search reports `unconfirmed_no_reranker` or reranks only part of its results

`unconfirmed_no_reranker` means reranking is turned off, not that the reranker is
broken. A reranker failure or a missing relevance calibration returns an
`unconfirmed` selection instead, with its reason. Either way, a valid rerank
order is kept, or results stay in the first-stage (fusion) order, and no
calibration is borrowed from another runtime. Follow the stated retry or action
rather than treating an unconfirmed result as confident.

A search whose reranking cannot finish all 45 candidates within the 30-second
limit reranks only the top 25 and says so (`ranking_partial`), or keeps the
first-stage order when even those do not fit (`rerank_time_limited`, an
`unconfirmed` selection). Neither is a fault: asking again helps only when other
work was slowing the machine, and otherwise the same search ranks the same way.
[Limitations](limitations.md#retrieval-and-models) describe search on the CPU, and
the [evaluation page](evaluation.md) explains what ranking measurements show.

### A question is refused as too long

`query_too_long` means the question exceeds a model's query window. The refusal
gives the measured size and the limit. Shorten it without losing important
names, dates or conditions, or ask independent questions separately. For a
literal text condition, use `where.contains` on `browse` instead of a question.

### An exact-word search misses a memory

Exact-word reads search a word index built from saved memory. If `daecore doctor`
reports that this index lists different memories than the store holds, such a
read can miss a memory. Rebuild it from the stored memories, which changes none
of them:

```bash
daecore memory rebuild-word-index
```

With `--check`, it only compares the index with the stored memories, including
each memory's words, and exits with status 3 when they differ.

## MCP wiring

### Tools do not appear or the connection has the wrong identity

1. Run `daecore setup --check`, then follow
   [your agent's guide](integrations/README.md) to review its paths and refresh
   managed files.
2. Start a new session in the agent app after changing its registration.
3. Ask the agent to call Daecore's `health` tool. Written configuration, a ready
   service and tools the app actually loaded are separate checks.

The service uses pinned HTTPS and authenticated requests. Do not change an HTTPS
address to HTTP or turn off certificate checks to get past a mismatch: stop or
repair an older runtime through its supported commands, and follow the reported
connection action. A successful TCP connection alone does not prove identity.

### The daemon cannot bind its port

Another process may already own the configured port. Check `daecore status`
first. If it identifies your running daemon, use `daecore restart`; do not stop
an unrelated process just because it owns a port. To choose another free port,
edit the installation settings:

```toml
[setup.daemon]
port = 7431
```

Run `daecore setup` to refresh selected host connections, then `daecore restart`
and start new sessions in those hosts. An explicit `serve --port` or
`DAECORE_DAEMON_PORT` overrides the configured port. Keep an override consistent
with the connection you intend to use. See [settings](configuring.md).

### Tool call or CLI search hangs or times out

MCP tools and CLI search share a fixed time limit. CLI startup and connection
get a separate preparation budget, then a fresh allowance for the response. An
agent app can impose its own shorter timeout.

- A search waits when all workers are busy. That wait counts toward the
  search limit. Running out of time returns `deadline_exceeded`.
  The CLI says `Search failed` and exits `1`,
  and JSON output keeps the error envelope.
- After one timeout, the reply suggests one retry. When two searches in a row
  run out of time within 30 minutes, the reply says retrying will not help, and
  `daecore status`, `daecore doctor` and the agent's health tool report it,
  naming the step that used most of the last search's time when Daecore measured
  one. `daecore restart` clears
  work stuck in that step; the next search that answers in time ends the report.
- In `daecore status --json`, `recall_ready` says whether the service is
  ready to accept searches. Check `search_timeouts.repeating` to see whether
  recent searches have repeatedly run out of time.
- A failed tool result has `outcome` `refused` when the request must change, or
  `error` when Daecore failed. Its `error.code`, `message`, `retryable`, `action`
  and `action_by` say whether the agent can retry or you need to act.
- A timed-out worker may still finish: a read has a minute, a write five seconds.
  If it is still running after that, the service exits to contain it, and the
  next call restarts it.

A lost connection can stop the error reply from arriving, so a client timeout
does not prove that the operation stopped or that the service is down.

- **An uncertain memory write:** retry the identical call within an hour, from
  the same agent app, with the same workspace and arguments. A call that already
  committed is replayed with `retry.replayed`, not run again. If its result has
  changed since, the reply shows the current state and says this call wrote
  nothing. Different wording is not the same retry.
- **A code-reference acknowledgment or its withdrawal:** this runs again against
  the current state rather than replaying.
- **Other operations:** read the reported action, and run `daecore status` and
  `daecore doctor` to check the installation yourself.

`DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC` changes how long a timed-out worker may keep
running; see the [environment reference](reference/environment.md).

MCP timeout and connection events are in `mcp_events.jsonl`, and CLI search
events in `daemon_events.jsonl`; a connection-closed record alone does not show a
current failure. Query history has different content and retention rules: read
[query logs](privacy-and-security.md#query-logs) before sharing it.

## Installation maintenance

### Commands refuse because maintenance is active

An offline operation is running or left recovery work. Inspect `daecore status`
for the owner and action. New work is refused while the installation cannot
safely admit it.

> [!WARNING]
> The barrier is not a stale lock. Deleting it, or the journal, to make a command
> run can lose the state recovery needs.

After an uninstall that keeps your memory, Daecore does not start again until
`daecore setup` finishes rebuilding it. `daecore status` then shows
`startup blocked by an uninstall`. `daecore setup --check` says so too, and so
does a setup that stops before it finishes. Run `daecore setup`: the block lifts
once the service, its agent connection and Doctor's checks pass, even if GPU
acceleration did not finish. An update that installs the version while startup is
blocked reports that setup is required and exits with code 4.

Use the same data folder where uninstall kept your memory. If setup cannot
read `orphaned.json`, restore access to the original file before trying again.
If the launcher cannot start Daecore, `daecore status --json` and
`daecore doctor --json` exit with code 1. Read `blocker.action` for the
setup or update command to run.

If setup or uninstall reports that an agent entry changed after review,
check the current settings before approving a new change. An interrupted
uninstall can keep unrelated edits in the same file. It stops if it cannot
verify the entry it would remove. Avoid saving the file while Daecore is
replacing it. A save between the last check and replacement can still be lost.

At an admitted recovery opportunity, Daecore continues or rolls back only when
the operation's journal and validation establish a safe result. Corrupt,
ambiguous, incompatible or consent-requiring state stays blocked for the named
command and compatible runtime. Preserve the reported files. There is no generic
force-clear recovery command.

### Understanding disk use

`daecore status` shows the size of Daecore's files and `daecore status -v` splits
it by category. On a large installation the service resumes the scan in short
background runs. Until the first scan finishes, status shows the bytes found so
far. During later scans it shows the last complete total and its date. The detailed
breakdown shows how much the current scan has measured.
Its details for each retained file separate compatibility, verification,
retention and cleanup blockers. Missing evidence stays unknown.

**What the total counts**

- The per-user folder outside Daecore's folder that holds Daecore's own Python
  (`%LOCALAPPDATA%\Daecore` on Windows). An update that finishes removes older
  Python versions that no runtime, configured agent app or running program still
  uses.
- The package cache in the `runtime` folder, which runtimes are installed from
  and share files with. Routine cleanup removes Daecore's own builds from it and
  clears it once packages no runtime uses pass 2 GiB; the next update then
  downloads its packages again. Where the CPU was faster than the GPU, it keeps
  no GPU software. A `UV_CACHE_DIR` you set is used instead and is never cleaned.
- Runtimes without the package files Daecore never loads, such as the NVIDIA
  libraries for image models. If a model cannot run on your device, setup and
  updates put those files back and check it again, which can download them.
  Routine cleanup removes the cached copies once no runtime uses them.
- A file with several names (hardlinks) once. `daecore status --json` adds the
  allocated disk space, with space shared with names outside the measured
  folders reported separately. Removing one name may free no space, so these
  figures are not cleanup savings.

**When space runs short**

- Model preparation, memory export and import, checkpoint creation and
  relocation can run the same cleanup when a measured shortage blocks them, then
  measure again and refuse if the copy still cannot fit. Recovery copies and
  active readers stay protected, and planning or read-only checks never discard
  recovery material.
- Model preparation reports the file data it removed separately from the volume's
  free space before and after; other writers and hardlinks mean those figures
  need not match.
- A model download needs room for the download and the published files together,
  plus bookkeeping; an unknown size or unreadable free space refuses it. A
  checkpoint needs room for a temporary database copy and its manifest; a
  snapshot already on disk is not counted again.
- These checks cover one stage at a time, not a whole update: resolving and
  compiling packages and building the index can need more, and input capture
  keeps its own storage budget and disk reserve. A later shortage fails that
  stage while its recovery material stays protected, and a passed check does not
  reserve space against other programs.

**Database files and old index files**

- Database files can keep free pages for later writes. `daecore status --json -v`
  lists dated page counts and the main, WAL and SHM sizes of each database;
  reusable pages are not necessarily space that can be freed.
- Shared payload catalogs and the saved-memory database shrink automatically, in
  small maintenance steps that keep some free pages for later writes. Readers,
  writers, an unusually large write log or an oversized payload can defer those
  steps, and the housekeeping logs record why for shared payload catalogs.
- A saved-memory database made by an earlier version cannot shrink this way.
  `daecore update` rewrites it once, after saving its recovery copy, and compares
  every row before it replaces the old file. If the rewrite cannot finish, for
  example because the disk is full or another program has the database open, the
  update keeps the old file and continues. The next update tries again.
- Assurance databases are never rewritten automatically. When their format
  changes, old saved observations are unavailable until the next refresh.
- Routine maintenance keeps retrying obsolete numbered index files, even without
  another rebuild. Active readers, the selected index, its next build and retained
  snapshots stay protected, and one blocked folder does not stop the others being
  reclaimed.
- A failed index file is kept for seven calendar days after a replacement passes
  verification and is confirmed in use; a file's age or a pointer to it cannot
  start that window. The deadline survives restarts, a detected clock jump
  extends it, and while Daecore is stopped it relies on the PC's clock. Cleanup
  keeps a compact record of the failure and retries blocked files. Files with no
  current ownership record need your review, and damaged saved-memory databases
  never expire this way.

## Moving memories and Daecore's folder

[Moving to another device](moving.md) covers the normal steps.

### An export file does not open

| Message | Meaning and fix |
|---|---|
| "that code doesn't open this file" | The words are valid but not this file's code. Check each word against the code you wrote down. |
| "word N isn't in the code list" | Word N is misspelled. |
| "the code has 6 words; N were entered" | A word is missing or extra. |
| "this file was made by a newer Daecore; update this device" | This device is older. Run `daecore update` on it, then import again. |
| "this file was made by an older Daecore" | The exporting device is older. Update it, export again and import the new file. |

Spaces, hyphens or commas can separate the words, and case does not matter.
After three failed attempts, import ends with nothing changed; run it again to
retry. Without the code, the file cannot be opened: export again on the original
device. Import never converts a file, so an old file is refused every time.

### The export code was not shown

If the terminal closes before you see the export code, export again. Daecore
tries to remove the file when it detects that the code could not be shown.
If the file changed or moved, Daecore leaves it alone. Check the path in
the message. A file can also remain if the process or device stops just
after saving it. You cannot recover the code from the file.

### The other device still uses a change you undid

You corrected a memory here, moved it to another device, then undid the
correction here. A later export from that device normally imports, and the
undone version stays out. Import refuses the whole file when memories there
still rely on that version, for example by citing, noting or replacing it.

The message names the memory. On the other device, run `daecore forget` with
that ID, then export again; export asks whether to erase it now. This removes
the undone version there and keeps the rest. Nothing on this device changes
until an import succeeds.

### An import was interrupted

An interrupted import can finish cleaning up even after the device accepts more
memories. The result then describes the original verified import, and later
writes stay in place.

- If the completion record is in use, Daecore waits briefly for cleanup.
  If it stays busy, keep the export and code, then retry the same file
  when cleanup finishes.
- If the completion record is missing or inconsistent, the encrypted job and its
  recovery files are kept for investigation; check `daecore status -v`.
- If the result could not be saved, run `daecore memory import FILE` again with
  the same file and code.
- If an import report is missing or damaged, open the same file with
  `daecore memory import FILE` and enter its code. Daecore restores the report
  from the encrypted result when available. Later edits stay in place.
- An older import may have no protected result. If Daecore confirms that
  the file was already imported, no retry is needed. The original counts
  are unavailable. Keep the file and its code if you need that snapshot.
- If the saved report belongs to a different export, keep both files.
  Check that you selected the intended export. If the conflict persists,
  report the export ID and error without sharing the file or its code.

### The old folder is still being removed after a move

`daecore status` shows the folder Daecore moved from as "being removed" while
something still uses it, and `daecore status -v` adds why removal is waiting.
Removal retries by itself and finishes once nothing uses the folder. Doctor
names programs still set to start Daecore from the old folder. Files there that
were never Daecore's stay in place, and status lists them.

### The service did not start after a move

The move result shows the service "did not start at the new folder". The
storage has already moved; only the start failed. Run `daecore restart`, and
`daecore doctor` if it fails again.

## Restoring from a checkpoint

A checkpoint is what `daecore memory backup` and Daecore's automatic backups
save. Restoring one is recovery, not ordinary syncing.

### Status warns that retained files need attention

`daecore status` warns when retained files need attention, and
`daecore status -v` shows which ones and why. `daecore status --json -v` lists
every retained file with its declared version, what was checked and why cleanup
is blocked. Daecore checks hourly, so a file removed since the last check still
appears until the next one.

- Unknown files stay protected for your review.
- Work that a one-time tool or another Daecore version left behind, which nothing
  in this version resumes or removes, is listed as orphaned work. Review what it
  holds, then remove that folder by hand.
- A supported manifest does not prove a checkpoint can restore today's
  installation. Restore with no argument offers only authenticated checkpoints
  with supported declarations, and its preview still verifies the whole
  checkpoint before you approve.

### Which checkpoints are kept

Automatic backups keep three ordinary copies: the newest, the first one of its
week and an older one.

- The older copy is the first backup of the latest month before that week. With
  regular use it is one to six weeks old. Weeks start on Monday in UTC, and each
  belongs to the month it starts in.
- A backup that starts a new week replaces an older copy only once a newer
  backup exists. Until a home has older backups, recent ones take those places.
- After an update changes the storage format, older-format copies give up the
  week's place and the older place. The newest of them stays for seven days as
  the way back from a faulty conversion. Restoring it needs the earlier Daecore
  version.
- Explicit backups, active recovery and readers, and unresolved files can keep
  more copies, so three is not a limit on disk use.
- An unreadable old backup is kept and shown without blocking a valid new one.
  An unsafe backup folder, missing key storage or an incomplete inventory still
  blocks a new backup.

Recovery health counts only kept, compatible automatic checkpoints whose recorded
verification matches. Checking one checkpoint again counts once, and does not
make its captured data newer. Doctor verifies recovery contents independently,
because metadata alone does not prove recovery. Manual backups stay available by
their paths, but do not count toward this coverage.

### Make and restore a checkpoint

Use `daecore memory backup CHECKPOINT_DIR` to create an authenticated,
installation-bound checkpoint. The receipt identifies its contents. It excludes
derived indexes, models, query telemetry archives, original source files and
host configuration; it is not a portable copy of the whole installation.

To restore, preview a trusted checkpoint belonging to this installation first:

```bash
daecore memory restore CHECKPOINT_DIR --dry-run
daecore memory restore CHECKPOINT_DIR --dry-run --json
```

Preview verifies the checkpoint and destination without replacing saved content
or starting a daemon. Verification uses temporary scratch; read-only database
checks may create empty coordination files. If key, identity, format or erasure
state cannot be verified, follow the refusal rather than editing the checkpoint.

Applying a restore needs your approval and replaces the checkpointed state. It
holds maintenance while it rebuilds and verifies the index, then reopens.

- If the rebuild cannot complete, restore rolls back rather than serve memory
  and an index that do not match.
- If the rollback also fails, its recovery evidence is kept and the error names
  the next action.
- An empty checkpoint restores no saved memory.

Restore can keep replaced damaged databases under
`recovery/damaged-<id>/` in the Daecore home. Those copies remain for inspection or
deletion; a later `forget` does not erase them. Supported restore filters erased
records using retained erasure evidence. If damaged state cannot prove every
prior erasure, read that warning before applying the checkpoint. See
[erasure and retained copies](privacy-and-security.md#erasure-and-retained-copies).

## Sharing a report

For ordinary bugs, use the [issue tracker](https://github.com/tuan-hg/daecore/issues).
Include the command, version, failure and a reviewed excerpt of Doctor's findings.
Remove secrets, private text and identifying paths before sharing. Keep originals
privately when they may be needed for recovery. Use [private security reporting](../SECURITY.md)
for suspected tampering or vulnerabilities; redaction is not publication approval.

## Related pages

- [How search works](architecture/search.md#follow-a-failure-through-the-same-flow):
  how a search reports a failed step instead of hiding it.
- [Storage and recovery](architecture/storage.md#a-restore-begins-with-a-proved-plan):
  how a restore is checked before it replaces anything.
- [Storage and recovery](architecture/storage.md#recovering-after-a-process-dies):
  how an interrupted operation is finished, rolled back or left blocked with a fix.
