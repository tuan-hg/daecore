# Troubleshooting

Start with the reported failure and its next action. Preserve files and logs
before trying a repair. For installation steps, use [quickstart](quickstart.md);
for routine work, use [usage](usage.md).

## First-resort: `daecore doctor`

```bash
daecore status
daecore doctor
daecore doctor -v
```

Status reads a bounded snapshot without starting the daemon or repairing state.
Doctor runs diagnostic checks and reports findings with actions; it does not
repair or rebuild. Some checks can wait for conflicting work. Ctrl-C interrupts
Doctor without cancelling the work it was waiting for. Doctor checks that
Daecore works, not what memory holds: `daecore memory health` lists citations
to recheck.

A failed or incomplete diagnosis exits `1`; attention alone does not make Doctor
fail. An interrupted run exits `130`. Missing keys or unreadable resources can
leave dependent checks unavailable while other checks finish. Temporary GPU
pressure can leave model checks unavailable too; it is not by itself proof that
models need downloading again.

For an agent diagnosing a failed or incomplete call, MCP `health` gives a compact
report of readiness, memory publication backlog and each model's configured
routes, current failure and recovery.
Its outcomes are `healthy`, `degraded` and `unavailable`; a healthy report does
not establish that particular evidence exists. On a readable, compatible index,
`content.corpus_chunks` counts current passages from serving workspaces that
recall can return. Unknown counts are null. With no workspace registered, memory alone is a normal setup: a missing
index is expected there, and the count is 0. Add `include: ["telemetry"]` only
when latency, faults, disk, capacity or index figures help diagnose the problem;
`citations` and `code_references` add the two review queues. Health does not run
models or replace Doctor's integrity checks.

Status counts recorded MCP requests from agent apps and scripts, including
retries, refusals and failures. A batch inspection can therefore add many calls
without a corresponding number of chat messages. Agent apps are listed under
[the names their clients recorded](integrations/README.md#how-agents-are-named).
Failed calls appear as a
historical alert grouped by tool and recorded reason; they do not establish a
current installation fault. Older counters may say `reason not recorded`.

## Install / setup

### `daecore` is not found after installation

Check the application directory reported by your installer and whether it is on
the terminal's PATH. Run `uv tool update-shell` or `pipx ensurepath`, then close
and reopen the terminal. In PowerShell, `Get-Command daecore -All` shows competing
commands. Follow [switching installers](quickstart.md#switching-installers) if
more than one installation remains.

You can diagnose a missing command through the Python interpreter in Daecore's
tool environment. Use the actual environment path reported by uv or pipx,
not an unrelated system Python. For example, in PowerShell, replace the quoted
path before running:

```powershell
& 'PATH/TO/DAECORE-VENV/Scripts/python.exe' -m daecore doctor -v
```

Module invocation selects the same managed runtime as the installed command.
After correcting PATH, reopen your terminal and try `daecore doctor` normally.

### Setup refuses an editable runtime

Host connections must not change whenever a source checkout is edited, so
setup refuses to connect agent apps to Daecore run from one. Run setup through
the installed `daecore` command instead. `daecore setup --check` remains
available from a checkout because it only inspects managed files.

If pip reported "Defaulting to user installation", the package went into a
per-user Python directory that cannot supply the managed runtime setup needs.
Use a persistent uv or pipx installation instead.

### Setup refuses a cloud-synced or network home

Daecore requires local filesystem behavior for its encrypted store and service
state. Setup refuses a network filesystem, cloud-backed reparse point, or a
location it cannot verify. A folder name associated with a sync service is a
separate advisory.

For a new installation, run setup once with `DAECORE_HOME` set to a folder on a
fixed local drive. Setup records that folder as Daecore's location, so the
variable does not need to stay set; clear it afterwards. For an existing
installation, run `daecore relocate PATH` with a local folder. Setting
`DAECORE_HOME` never moves existing files.

Relocation renames the folder when it can, which needs the destination on the
same drive, and otherwise copies it and checks the copy. Daecore stops briefly, records the new
location and starts again there; agent apps reconnect by themselves. Before
copying, relocation checks the space it needs, and a shortfall leaves the
original folder untouched. If the move is interrupted before the new location
is recorded, the original folder stays in use; once it is recorded, the move is
completed rather than undone.

Relocation refuses while `DAECORE_HOME` is set, in the terminal or saved for
your account, because the variable outranks the recorded location; the refusal
says how to clear it. It also refuses when `DAECORE_MODELS_HOME` names a folder
inside Daecore's folder, and when the installed `daecore` command is older than
the runtime: run `daecore update` first.

Agent app files you edited by hand to start Daecore from inside its folder are
not changed. The result lists them so you can point them at the relay script
that `daecore setup` installs. The old folder is removed automatically once
nothing uses it; see
[the old folder is still being removed](#the-old-folder-is-still-being-removed-after-a-move).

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

### An update or model preparation fails

Read the failed step and the saved log path. Update prepares a candidate runtime
before selecting it; a failed preparation is not proof that the candidate became
active. Use `daecore status` and the reported recovery action before retrying.
Package preparation can need downloads and a core build toolchain when no matching
wheel is available. See [core builds](https://github.com/tuan-hg/daecore/blob/main/core/README.md).

Use `daecore update --models` when the reported action calls for repairing the
pinned model assets. Setup's `--accelerator` option selects an execution profile;
it is not a model-name override. If the profile record itself is unreadable or
inconsistent, preserve it and follow Doctor's evidence. Deleting it to force a
new profile can discard the state needed for recovery.

### Update progress and duration

Update reports package building, installation, model work and verification as
separate steps. Each time estimate applies to its current phase.

- **Embedding texts** counts distinct texts that need new vectors. Reused vectors
  are reported separately, so this total can be smaller than the passage count.

A source update can compile the core when its build inputs change. A verified
cached core can handle a README-only change by refreshing wheel metadata. Missing
or incompatible cache evidence requires a build; it does not bypass validation.

### Configuration or a stored format is refused

Fix the file and key named by the command using [settings](configuring.md).
Repository-local settings files are not workspace-intake inputs. Model names,
index locations and other release-owned choices are not configurable through
retired tables. Unknown keys and near-miss refusals have different handling;
read the actual diagnostic instead of assuming an ignored key took effect.

For a stored-format mismatch, keep the data and its compatible runtime. A new
index may need rebuilding, while unsupported memory or recovery state requires
the named recovery path. There is no generic version-number edit, delete-and-retry
procedure or converter that makes every old format readable.

### Purge refuses an unattended request

Purge requires both affirmative approval and the exact destructive token.
Preview first; consult the [purge contract](reference/approvals.md#uninstall-and-purge)
for the interactive and unattended forms. `--yes` alone does not authorize it.

## Refresh / indexing

### When to use `daecore sync`, `refresh`, and `--cold`

Use `daecore sync` for routine catch-up of enabled workspaces and approved agent
memory imports. Discovery can find a new source without granting consent.
`sync --off` disables automatic synchronization; `sync --auto` catches up before
enabling it. See [synchronization](usage.md#synchronization).

Use refresh when a finding calls for an index rebuild. Normally, bare
`daecore refresh` selects the workspace resolved from your current directory;
`--all` selects all enabled workspaces. A model or index-format change that
invalidates reusable state instead selects an installation-wide cold rebuild,
even without `--all`; the command reports that scope change.

Compatible cached work can otherwise be reused. A cold refresh discards unserved
resumable work and recomputes the required model outputs. Explicit cold mode
requires `daecore refresh --all --cold`; use it only as a last resort when a
finding or Doctor calls for it.

A live rebuild keeps the previous index available until a verified replacement
is published. If memory cannot support both, foreground refresh can stop serving
under maintenance. Automatic background rebuilding instead defers that work and
reports the required action. Follow the action; a deferred rebuild leaves old
results available, not current results proved fresh.

### A file is missing or refresh finds no chunks

```bash
daecore sources
daecore sources -w WORKSPACE --path docs/example.md
```

Replace the workspace with its displayed name or qualified name. Check whether
the file exists, belongs to a declared or discovered source, passes ignore and
admission rules, and has a supported format. A source's `files` lines read from
its folder, and a line without a `/` matches at any depth below it. Sources
resolving outside the workspace root are refused. See
[source matching](configuring.md#ignore-policy).

A successful file scan does not prove that its replacement index was published.
Read publication and pending-work notices. Fix an invalid settings file before
requesting document work; ordinary reads can retain the accepted settings while
strict setup and rebuild operations refuse the invalid file.

## Search / retrieval

For unexpected results, inspect the result notices, the workspace scope and the
source decision before judging ranking. Compare a named workspace with `--all`
only when you intend the broader document scope. Saved memories and connected agent memory stay
shared under either choice. Inspect a known reference with
`daecore search --inspect REF` to read that exact evidence.

An agent should use `browse` first for exact words, identifiers, dates or a
topic's retained revisions, and `fetch_stats` for counts. An empty browse page
can still have a cursor; continue before changing the query. Otherwise its
`next` suggests applicable changes, such as any-word matching, fewer words,
or other memory states. An unresolved-workspace notice names
serving workspaces the request can select; with no workspace registered, memory
alone is normal and needs no such notice.

An `unconfirmed_no_reranker` selection means reranking is turned off, not
that the reranker is broken. Reranker failure or missing relevance calibration
can also return a bounded unconfirmed selection. On the CPU profile a search
whose reranking needs longer than the 30-second limit times out. Asking again
helps when other work was slowing the machine; otherwise the same search takes
as long again. [Operating limits](limitations.md) give the measured times. A valid rerank order is retained;
otherwise results stay in fusion order. No calibration is borrowed from another
runtime. Follow the stated retry or operator action rather than treating an
unconfirmed result as verified confidence.
The [evaluation page](evaluation.md) explains what ranking measurements establish.

`query_too_long` means the question exceeds a model's query window. The refusal
says the measured size and limit; shorten it without losing important names,
dates or conditions, or ask independent questions separately. For a literal
text condition, use `where.contains` on browse instead of a semantic question.

Exact-word reads search a word index built from saved memory. If `daecore doctor`
reports that this index lists different memories than the store holds, such a
read can miss a memory. Run `daecore memory rebuild-word-index`: it rebuilds the
index from the stored memories and changes none of them. With `--check` it only
compares the two, including each memory's words, and exits with status 3 when
they differ.

## MCP wiring

### Tools do not appear or the connection has the wrong identity

Run `daecore setup --check`, then follow [your host's guide](integrations/README.md)
to review its paths and refresh managed files. Start a new host session after
changing registration. Written configuration, a ready daemon and tools actually
loaded by the host are separate checks. Confirm the host can call `health`.

The daemon uses pinned HTTPS and authenticated requests. Do not change an HTTPS
URL to HTTP or disable certificate verification to bypass a mismatch. Stop or
repair an older runtime through its supported commands and follow the reported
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

MCP tools and CLI search share a fixed execution deadline. CLI startup and
attachment have a separate preparation budget, followed by a fresh response
allowance. A daemon retrieval timeout returns retryable `deadline_exceeded`;
a full worker pool returns `operation_refused`. Human CLI output says
`Search failed`; JSON output keeps the error envelope, and the command exits `1`.
An agent host can impose its own shorter timeout. Failed Daecore tool results use
`outcome: "refused"` for a request that must change or `"error"` for a Daecore
failure. Read `error.code`, `message`, `retryable`, `action` and `action_by` to tell
whether the agent can retry or the operator must act.

A timed-out worker may finish later: a read has a minute to do so and a write five
seconds. If it is still running after that, the daemon exits to contain it, and
the next call restarts it. A lost connection or immediate
exit can prevent the error reply from arriving. A client response timeout does
not prove that the operation stopped or that the daemon is unavailable.
For an uncertain MCP memory write, retry the identical call within its one-hour
replay window, with the same host runtime, workspace and arguments. A committed
earlier call is replayed with `retry.replayed`, not executed again. If its result
has since changed, the reply reports the current state and says this call wrote
nothing. A new call with different wording is not an equivalent retry. Read
the reported action for other operations; use `status` and Doctor when an
operator check is needed. See [environment diagnostics](reference/environment.md)
for the grace control.

MCP timeout and connection events are in `mcp_events.jsonl`; CLI retrieval runtime
events are in `daemon_events.jsonl`. A connection-closed record alone does not
establish a current failure. Query history has different content and retention
rules: read [logs and privacy](privacy-and-security.md#query-logs) before sharing it.

## Installation maintenance

### Commands refuse because maintenance is active

An offline operation is running or left recovery work. Inspect `daecore status`
for the owner and action. New work is refused while the installation cannot
safely admit it; the barrier is not a stale lock to delete just to make a command
run.

At an admitted recovery opportunity, Daecore continues or rolls back only when
the operation's journal and validation establish a safe result. Corrupt,
ambiguous, incompatible or consent-requiring state stays blocked for the named
command and compatible runtime. Preserve the reported files. There is no generic
force-clear recovery command.

### Understanding disk use

`daecore status` shows the size of Daecore's files and `daecore status -v` splits
it by category. The total includes the per-user folder outside the home that holds
Daecore's own Python (`%LOCALAPPDATA%\Daecore` on Windows). An update that finishes
removes older Python versions that no runtime, configured host or running program
still uses. Runtimes are installed from a package cache in the `runtime` folder,
which shares its files with them. Routine cleanup removes Daecore's own builds
from that cache, and clears it once packages no runtime uses pass 2 GB; the next
update then downloads its packages again. A `UV_CACHE_DIR` you set is used
instead and is never cleaned.
Hardlinks are multiple names for the same file; the total counts
that file once. `daecore status --json` adds the allocated disk space, with
allocation shared with names outside the measured folders reported separately.
Removing one name may free no space, so these measurements are not cleanup savings.

The daemon refreshes these bounded observations in the background. Status reads
the saved result, shows when it was measured, and discloses stale or incomplete
coverage. Artifact details distinguish compatibility, verification,
retention and cleanup blockers. Missing evidence remains unknown.

Model preparation, memory export and import, checkpoint creation and relocation can run the
same eligible cleanup pass when a measured space shortage blocks them. They
remeasure afterward and refuse if the required copy still cannot fit. Planning
and read-only verification do not discard existing recovery material; an operation's recovery copies
and active readers remain protected under pressure. Model preparation reports
file data removed separately from volume free space before and after cleanup.
Concurrent writers and hardlinks mean those figures need not match.

Model download admission includes the download and published files coexisting,
plus bookkeeping space. Unknown sizes or unavailable free space refuse the
download. Checkpoint admission includes transient database copying and manifest
space; a source snapshot already on disk is not counted again as new demand.
These are per-stage checks, not a complete prediction of an entire update:
dependency resolution, compilation and subsequent index construction can need
more space. Input capture retains its bounded storage budget and ongoing disk
reserve. A later shortage fails that stage while its recovery material remains
protected; a successful preflight does not reserve space against other programs.

Database files can retain free pages for later writes. `daecore status --json -v`
lists dated page counts and separate main, WAL and SHM sizes for each database;
reusable pages are not necessarily allocated bytes that can be freed.
Only shared payload catalogs and supported admission caches shrink automatically,
in small maintenance steps with reusable headroom. Readers, writers, an unusually
large write log or an oversized payload can defer those steps; housekeeping logs
record the reason. Saved-memory and assurance databases are not automatically
rewritten, and old saved observations become unavailable until the next refresh
when their format changes.

Obsolete numbered index files are retried by routine maintenance, even without
another rebuild. Active readers, the selected generation, its next build
candidate and retained snapshot roots remain protected. A blocked payload root
does not prevent independent roots from being reclaimed.

Failed index files have a separate diagnostic window: seven calendar days after
a replacement passes current index verification and its pointer publication is
confirmed. A filename's age or the presence of a pointer cannot start that
window. Restarts retain the deadline; a detected clock anomaly extends it.
Forward clock changes while Daecore is stopped rely on the PC's calendar clock.
Cleanup preserves compact failure evidence and retries blocked files. Existing
files without current ownership evidence require local review. This rule never
expires damaged saved-memory databases.

If the terminal closes before you see the export code, export again. Daecore
removes the file when it detects that the code could not be shown. If the process
or device stops immediately after the file is named, the file may remain and
its code cannot be recovered. If Daecore reports a cleanup failure, check the
path in the message.

An interrupted import can finish cleaning up after the device accepts more
memories. The result describes the original verified publication. Later writes
stay in place. A missing or inconsistent completion record keeps the encrypted
job and its recovery files available for investigation. Check `daecore status -v`.
If the result could not be saved, retry `daecore memory import FILE` with the
same file and code.

## Moving memories and Daecore's folder

[Moving to another device](moving.md) covers the normal steps.

### An export file does not open

"That code doesn't open this file" means the words are valid but not this
file's code. Check each word against the code you wrote down; spaces, hyphens
or commas can separate them, and case does not matter. "Word N isn't in the
code list" points to a misspelled word, and "the code has 6 words" to a missing
or extra one. After three failed attempts import ends with nothing changed; run
it again to retry. Without the code, the file cannot be opened: export again on
the original device.

"This file was made by a newer Daecore; update this device" means the importing
device is older. Run `daecore update` on it, then import again. "This file was
made by an older Daecore" means the exporting device is older. Update it to the
importing device's version, export again and import the new file: import never
converts a file, so the old file is refused again.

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

`daecore status` warns when retained files need attention. Run
`daecore status -v` to see which ones and why. Both say when the list was
checked: Daecore checks hourly, so a file removed since then still appears
until the next check. `daecore status --json -v` lists every retained file with its declared version,
what was checked and why cleanup is blocked. A supported
manifest is not proof that a checkpoint can restore today's installation. Unknown
artifacts remain protected for review. Work that a one-time tool or another Daecore
version left behind, which nothing in this version resumes or removes, is listed as
orphaned work: review what it holds, then remove that folder by hand. Restore with
no argument offers only authenticated checkpoints with supported declarations;
the restore preview still verifies the complete checkpoint before approval.

Automatic history selects two recent checkpoints, one weekly anchor and one
monthly anchor: at most four ordinary selected copies. Anchors use the earliest
durable capture this version can restore in the latest capture's UTC week and
month; a new period rotates them only once it has a new backup. A copy can serve
more than one role, and an anchor can be younger than seven or thirty days.
After an update changes the storage format, older-format copies stop serving as
anchors. They stay while they are among the two most recent, and the newest of
them stays for seven days as the way back from a faulty conversion; restoring it
needs the earlier Daecore version. Explicit backups, active recovery
and reader pins, and unresolved artifacts can retain additional physical copies;
four is not a peak disk-space limit. An unreadable historical artifact is
preserved and disclosed without preventing a valid new backup. An unsafe backup
directory, missing key custody or incomplete census still prevents creation.

Routine recovery health counts only retained compatible managed checkpoints with matching
recorded verification. Repeated checks of one checkpoint count once, and checking
an old backup again does not make its captured data newer. Doctor independently
verifies recovery contents; metadata observations alone do not establish recovery.
Manual backups remain available by their explicit paths and do not count toward
this automatic managed-history coverage.

Use `daecore memory backup CHECKPOINT_DIR` to create an authenticated,
installation-bound checkpoint. The receipt identifies its contents. It excludes
derived indexes, models, query telemetry archives, original source files and
host configuration; it is not a portable copy of the whole installation.

Restore is a recovery operation, not ordinary synchronization. Preview a trusted
checkpoint belonging to this installation:

```bash
daecore memory restore CHECKPOINT_DIR --dry-run
daecore memory restore CHECKPOINT_DIR --dry-run --json
```

Preview verifies the checkpoint and destination without replacing saved content
or starting a daemon. Verification uses temporary scratch; read-only database
checks may create empty coordination files. If key, identity, format or erasure
state cannot be verified, follow the refusal rather than editing the checkpoint.

Applying restore requires approval and replaces the checkpointed state. It holds
maintenance while rebuilding and verifying the derived index before reopening.
If the rebuild cannot complete, restore rolls back instead of serving mismatched
memory and index state. If rollback also fails, its recovery evidence is retained
and the error names the next action. An empty checkpoint restores no saved memory.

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
