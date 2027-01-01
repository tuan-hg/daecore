# Troubleshooting

This guide finds a problem by its symptom and gives the fix. Start with the line
the failing command printed, or with [Doctor](#start-here-daecore-doctor).

> [!IMPORTANT]
> Keep Daecore's files and logs as they are before you try a repair. Recovery
> often needs them.

**Installation and setup**

- [`daecore` is not found after installing](#daecore-is-not-found-after-installation)
- [Setup refuses a source checkout or a per-user install](#setup-refuses-an-editable-runtime)
- [Setup refuses a cloud-synced or network folder](#setup-refuses-a-cloud-synced-or-network-home)
- [Setup waits for memory, or stops at the model check](#setup-waits-for-memory-at-the-model-check)
- [Setup keeps the CPU although there is a GPU](#setup-keeps-the-cpu-on-a-device-with-a-gpu)
- [Doctor reports access by another Windows account](#doctor-reports-access-by-another-account)

**Updates and settings**

- [An update or a model download fails](#an-update-or-model-preparation-fails)
- [An update stops because it cannot read a workspace](#an-update-stops-because-it-cannot-read-a-workspace)
- [An update takes a long time](#an-update-takes-a-long-time)
- [A setting or a stored format is refused](#a-setting-or-a-stored-format-is-refused)

**Indexing**

- [Which command to run: `sync`, `refresh` or `--cold`](#when-to-use-daecore-sync-refresh-and---cold)
- [A file is missing from search](#a-file-is-missing-from-search)
- [PDF, Word, PowerPoint and HTML files are not read](#pdf-word-powerpoint-and-html-files-are-not-read)
- [Files of a deleted workspace are left over](#files-of-a-deleted-workspace-are-left-over)

**Search**

- [Results look wrong or incomplete](#results-look-wrong-or-incomplete)
- [Results are unconfirmed or only partly reranked](#results-are-unconfirmed-or-only-partly-reranked)
- [A question is refused as too long](#a-question-is-refused-as-too-long)
- [An exact-word search misses a memory](#an-exact-word-search-misses-a-memory)

**Agent connection**

- [Daecore's tools do not appear in your agent](#tools-do-not-appear-or-the-connection-has-the-wrong-identity)
- [The service cannot bind its port](#the-service-cannot-bind-its-port)
- [A tool call or a search hangs or times out](#tool-call-or-cli-search-hangs-or-times-out)
- [Status shows agent tool errors](#status-shows-agent-tool-errors)
- [A program of your own cannot connect](programs.md#when-a-connection-fails)

**Maintenance and disk**

- [Commands refuse because maintenance is active](#commands-refuse-because-maintenance-is-active)
- [Daecore uses more disk space than expected](#daecore-uses-more-disk-space-than-expected)
- [Status warns that retained files need attention](#status-warns-that-retained-files-need-attention)

**Moving and recovery**

- [An export file does not open](#an-export-file-does-not-open)
- [The export code was not shown](#the-export-code-was-not-shown)
- [The other device still uses a change you undid](#the-other-device-still-uses-a-change-you-undid)
- [An import was interrupted](#an-import-was-interrupted)
- [The old folder stays, or the service stopped, after a move](#the-old-folder-stays-or-the-service-stopped-after-a-move)
- [A backup is refused or not offered](#a-backup-is-refused-or-not-offered)

## Start here: `daecore doctor`

When a step fails, Daecore names the next step, usually on a line that starts with
`fix:`. Follow it first. For example:

```text
fix: remove other accounts' write access to that folder, then run the command again
```

When there is no such line, check the installation:

```bash
daecore status
daecore doctor
```

- **`daecore status`** gives a quick overview. If it ends with `▲`, something needs
  attention, and a row says what and how to fix it. For example,
  `runtime ownership unresolved` can mean that the service was killed; run
  `daecore restart`.
- **`daecore doctor`** runs its checks and reports each problem with its fix. It
  repairs nothing itself. `daecore doctor -v` shows every check.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/terminal/doctor-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/terminal/doctor-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/terminal/doctor-dark.svg">
  <img src="../assets/terminal/doctor-light.svg" alt="daecore doctor lists nine areas. Eight pass. Backups &amp; recovery failed because no verified backup exists, and the row beneath it gives the fix." width="640">
</picture>

*Example of a run that found one problem. Times are left out.*

Doctor checks that Daecore works, not what your memory holds. For memories whose
sources need a second look, run `daecore memory health`. If a model check is
unavailable because the GPU is busy, run Doctor again later; that alone is no reason to
download the models again.

**In a script,** Doctor exits with:

| Code | Meaning |
|---|---|
| `0` | The checks finished. A finding that only needs attention also exits `0`. |
| `1` | A check failed, or the diagnosis is incomplete |
| `3` | A file was left out that you can repair, or a file or folder has waited more than 24 hours. `daecore sources` lists them. |
| `130` | You stopped it |

**Ask your agent.** Setup installs the `daecore-management` skill for
[agent apps that load skills](integrations/README.md#setup-skill-and-other-mcp-apps).
Ask in your own words, such as **"Why can't Daecore find docs/previews.md?"** The
agent reads the same reports and repairs something only when you ask for it. It can
also call the [`health` tool](reference/mcp-results.md#fields-by-tool).

## Installation and setup

These problems appear when you install Daecore or run `daecore setup`. You can run
setup again at any time: it keeps the steps that finished.

### `daecore` is not found after installation

1. Run `uv tool update-shell`, or `pipx ensurepath` if you used pipx.
2. Close the terminal and open a new one. In VS Code or another editor, close every
   window of the editor and start it again, because its terminals keep the PATH it
   started with.
3. Run `daecore doctor`.

If another installation answers instead, `Get-Command daecore -All` in PowerShell
shows them all. Then follow [switching installers](install.md#switching-installers).

To run Doctor without the command, use Python from the folder that uv or pipx
reported. In PowerShell, replace the quoted path first:

```powershell
& 'PATH/TO/DAECORE-VENV/Scripts/python.exe' -m daecore doctor -v
```

### Setup refuses an editable runtime

Setup connects your agents only to an installed Daecore, because a source checkout
can change at any moment. Run setup through the installed `daecore` command.
`daecore setup --check` still works from a checkout.

If the message says "Daecore was installed into Python's per-user folder", pip put
it there. Remove that copy, then [install with uv or pipx](install.md#other-ways-to-install):

```bash
pip uninstall daecore daecore-core
```

### Setup refuses a cloud-synced or network home

Daecore's encrypted files need a folder on a local drive. Setup refuses a network
drive, a cloud-synced folder and a location it cannot verify.

- **For a new installation,** run setup once with `DAECORE_HOME` set to a folder on
  a local drive. Setup remembers the folder, so clear the variable afterwards.
- **For an existing installation,** run `daecore relocate PATH`. Setting
  `DAECORE_HOME` never moves files. [Moving Daecore's folder](moving.md#moving-daecores-folder-on-the-same-device)
  explains the move and when it is refused.

Setup recognizes a synced folder by its name, such as OneDrive or Dropbox. If you must
use it, `daecore setup --force-virtualized-fs` accepts the **risk of losing data**.
Doctor keeps showing that choice. The option does not work for a network drive.

### Setup waits for memory at the model check

Setup loads each model once to check it. If other programs hold the memory, the row
shows `waiting for free memory`, or `waiting for free GPU memory`, with the free and
needed amounts, such as `325/432 MiB`.

- **While it waits,** close programs that use a lot of memory, such as browsers or
  virtual machines. Setup continues by itself.
- **If it stopped** with `not enough free memory`, free some memory and run
  `daecore setup` again. Until then, `daecore status` shows
  `needs attention · setup not finished`.
- **If setup says "Free memory is low for the model check",** it only warns you and
  continues.
- **If it says "This device does not have enough memory for Daecore's models",** it has
  downloaded nothing. [What to expect](../README.md#what-to-expect) lists
  the measured amounts.

A first setup in a terminal waits as long as it takes. With `--yes`, without a
terminal, or once the models have passed before, it stops after three minutes for
each model. Setup tests the models again at the end, which needs the same memory; the
row then shows `Waiting to test the models again`.

If the GPU check stops waiting, setup ends **Set up in part** and Daecore runs on
the CPU. Run `daecore setup` again to retry the GPU.

The service waits in the same way when it starts. `daecore status` then shows a
**Warming** row, and the start finishes once memory is free.

### Setup keeps the CPU on a device with a GPU

Setup times Daecore's own models on both and uses the GPU only when it is clearly
faster. `daecore status` shows the result and the reason below **Compute**. An
update repeats the comparison when the GPU, its driver or the runtime changed, which
can download GPU software and take several minutes.

- **The GPU "cannot run Daecore's models" on its driver:** update the GPU driver,
  then run `daecore setup --accelerator auto`.
- **"GPU timing out of date":** the hardware or driver changed since the timing, a
  laptop switched its GPU, or the timing did not finish. Run
  `daecore setup --accelerator auto`. An update keeps the device
  in use while it still passes its checks.
- **To choose yourself,** run `daecore setup --accelerator` with `cuda`, `vulkan`,
  `metal` or `cpu`. Setup keeps your choice and does not time it. Do this too after a
  driver change that Daecore cannot see, such as a new Linux graphics stack.

Status notices a new driver only after `daecore restart`. When the CPU wins, Daecore
deletes the GPU software it downloaded for the comparison.

Changing between the CPU and the GPU can require rebuilding the search index.

### Doctor reports access by another account

Another Windows account can open Daecore's private files. If you don't recognize the
account, limit Daecore's folder, its `relay` folder and `daemon.pid` to your own
account, then run Doctor again.

If you gave it access on purpose, name it in `daecore.toml`, then run
`daecore restart`:

```toml
[posture]
trusted_principals = ['COMPUTER\Reader']
```

Use the account's name or its Windows SID. The account can then also read the
service's process files. The setting does not change existing folder permissions and
has no effect on macOS or Linux. When Daecore manages Codex, the Codex sandbox group,
`CodexSandboxUsers`, needs no entry.

## Updates and settings

An update prepares the new version beside the current one and switches only after it
passes its checks. A failed update normally leaves you on the version you had.

### An update or model preparation fails

1. Run `daecore status`. The row **Last update** shows why the newest update did not
   finish, and its fix.
2. Follow the fix, then run `daecore update` again.
3. If status cannot tell what happened, run `daecore doctor`.

If the fix asks you to repair the models, run:

```bash
daecore update --models
```

An update that was interrupted is undone when the service next starts, or finished
when you run `daecore update` again. If a record of the models or the update cannot
be read, keep it and follow Doctor: deleting it can remove what recovery needs.

### An update stops because it cannot read a workspace

Some updates must read every file again. If the folder of a workspace cannot be read,
the new index would lose it, so the update stops before it changes anything and names
the workspace.

| Situation | What to do |
|---|---|
| The drive is not connected | Connect it |
| The folder moved | `daecore add NEW_PATH` |
| The folder was replaced at the same path, such as by a fresh clone | `daecore add PATH` |
| The workspace is disabled | `daecore enable WORKSPACE` |
| You no longer need the workspace | `daecore remove WORKSPACE`; saved memories and your files stay |
| The workspace is not registered | Run the `daecore remove` command that the update shows |

Then run `daecore update` again.

### An update takes a long time

An update shows its steps, such as `step 4 of 6`, and the time each one took. These
make it longer:

- **It rebuilds the search index.** Each workspace shows its current step and file.
- **It leaves files to automatic sync.** The update ends and says that files are
  queued. Follow them with `daecore status --watch`.
- **It compares the GPU with the CPU,** or downloads packages.
- **It builds the compiled core,** when no ready-made package fits your system.

### A setting or a stored format is refused

Fix the file and the key that the message names, using [Settings](configuring.md). A
`daecore.toml` or `.daecoreignore` inside a project has no effect; only the
installation's own file counts.

If the message is about a stored format, keep the data and the version of Daecore
that can read it, and follow the message.

> [!WARNING]
> Don't delete the data or change a version number to get past the message. You can
> lose what it holds.

## Indexing

These problems are about which files Daecore reads and when. `daecore sources` shows
every workspace with its files that need attention.

### When to use `daecore sync`, `refresh`, and `--cold`

| Command | Use it when |
|---|---|
| `daecore sync` | You want changes found now. It is the normal choice. |
| `daecore refresh` | Doctor or a message asks you to rebuild the index. Add `--all` for every workspace. |
| `daecore refresh --all --cold` | Doctor or a message asks for it. It throws away all reusable work and can take long. |

Search keeps using the previous index until the new one is ready. If memory cannot
hold both, a rebuild that you start can pause search, and one that Daecore starts
waits and says what to do.

If the index is damaged, `daecore refresh` says so and builds a new one from your
files and saved memories, which stay unchanged. Search waits until it is ready. If
this is refused for lack of memory, close other programs and run it again.

**If agent memory does not sync,** `daecore sources` names the files and why. Daecore
retries by itself when the cause can pass; otherwise it waits until the file changes
or for the next daily check.

If the file that records your connections is damaged, no agent memory syncs and agents
cannot browse memories. Run `daecore setup` in a terminal. It shows the folders it finds
and asks which to connect. The memories and notes of each folder you select come back.

### A file is missing from search

Ask Daecore why, with the workspace's name and the file's path:

```bash
daecore sources -w WORKSPACE --path docs/example.md
```

The usual causes are:

- an ignore rule leaves the file out;
- its format needs a [declared source](configuring.md#workspace-sources-and-discovery);
- the workspace turned discovery off, and no declared source covers the file;
- the file lies outside the workspace's folder;
- the file is still waiting for its turn.

If `daecore.toml` has an error, fix it first: Daecore indexes no document changes until
the file is valid.

### PDF, Word, PowerPoint and HTML files are not read

Daecore reads these files in a sandbox, and pauses them when it cannot confirm that
the sandbox holds. Text from earlier reads stays searchable, and Markdown and plain
text are still read.

1. Run `daecore restart`, which sets the sandbox up and checks it again.
2. Run `daecore doctor`. The finding should be gone, and Daecore then reads the files
   that waited.
3. If it stays and says what stopped the setup, do what it says, such as moving a
   folder away. Then start again with step 1.
4. Otherwise, [report it](#sharing-a-report) with Doctor's output.

[Document formats](reference/document-formats.md) lists the limits for each format.

### Files of a deleted workspace are left over

Someone deleted a workspace from `workspaces.toml` by hand, so the index still holds
its files. Run the `daecore remove` command that Doctor shows. Saved memories and the
original files stay. If a listed workspace has the same name, Doctor shows the deleted
one as `NAME@SUFFIX`.

To keep the workspace instead, put its entries back in `workspaces.toml` and
`daecore.toml`.

## Search results

These problems are about what a search returns. A reply says when something is
missing, so read its notices first.

### Results look wrong or incomplete

1. Read the notices in the reply.
2. Check that the search covered the right workspace. `-w NAME` chooses one, and
   `--all` covers every workspace.
3. Check that [the file is indexed](#a-file-is-missing-from-search).
4. Read one result in full with `daecore search --inspect REF`.

For exact words, names or dates, ask your agent to use `browse`, which lists every
match, where a search returns the best ones.

### Results are unconfirmed or only partly reranked

After the first search, a second model puts the best candidates in order. These
notices say that this step was cut short:

| Notice | Meaning |
|---|---|
| `ranking_partial` | Time allowed only the first 25 of 50 candidates to be reranked |
| `rerank_time_limited` | Even those did not fit in the time, so the first order was kept |
| `unconfirmed` | Reranking failed, or its relevance estimates are missing. The reply gives the reason. |
| `unconfirmed_no_reranker` | Reranking is turned off |

The first two are not faults. Search again if other programs were slowing the device;
otherwise expect the same result.
[Limitations](limitations.md#retrieval-and-models) describes search on the CPU.

### A question is refused as too long

`query_too_long` gives the size and the limit. Shorten the question, or ask two
separate ones. To find a literal text, use `browse` with `where.contains`.

### An exact-word search misses a memory

If Doctor reports that the word index differs from the stored memories, rebuild it.
No memory changes:

```bash
daecore memory rebuild-word-index
```

## Agent connection

These problems are between your agent app and Daecore. Three things must work: the
app's settings, the service, and the tools the app loaded.

### Tools do not appear or the connection has the wrong identity

1. Run `daecore setup --check`, and follow what it says.
   [Your agent's guide](integrations/README.md#agent-apps) lists the files.
2. Start a new session in the agent app.
3. Ask the agent to call Daecore's `health` tool.

If the message is about identity or a certificate, follow the action it names. Don't
change the address to HTTP or turn off certificate checks.

### The service cannot bind its port

Another program may use the port.

1. Run `daecore status`. If it shows your running service, run `daecore restart`.
2. Otherwise choose a free port in `daecore.toml`:

   ```toml
   [setup.daemon]
   port = 7431
   ```

3. Run `daecore setup` to give your agents the new port, then `daecore restart`.
4. Start new sessions in your agent apps.

`DAECORE_DAEMON_PORT` overrides this setting, so clear it if you set it before.

### Tool call or CLI search hangs or times out

A search has a fixed time limit. When it runs out, the agent's reply says
`deadline_exceeded` and whether to try again, and the command says `Search failed`.

- **After one timeout,** try once more. Other work may have slowed the device.
- **After two in a row,** run `daecore restart`. Status and Doctor name the step that
  took longest, when Daecore could measure it.

**When a save timed out,** the memory may still have been stored. The same agent
app can repeat the identical call within an hour: Daecore then returns the first result instead of
saving twice. See [recovering a lost response](reference/mcp-results.md#recover-a-lost-response-or-continue-a-read).

In `daecore status --json`, `recall_ready` says whether Daecore accepts searches, and
`search_timeouts.repeating` whether recent ones kept running out of time.

Agent apps can have shorter limits of their own. Connection events are in
`mcp_events.jsonl` and search events in `daemon_events.jsonl`, both in Daecore's
folder.

### Status shows agent tool errors

**Agent tool errors** counts the failed calls of the last 24 hours, by tool.
`daecore status -v` adds the error codes. They are past failures, not a current fault.

## Installation maintenance

These problems appear while Daecore changes its own files, or when such work was
interrupted.

### Commands refuse because maintenance is active

An update, restore, move or uninstall is running, or stopped part way. Run
`daecore status`: it names the operation and what to do.

> [!WARNING]
> Never delete the lock or the journal to make a command run. Recovery needs them,
> and there is no command that forces the block away.

**If status shows `startup blocked by an uninstall`,** you uninstalled Daecore and kept
your memory. Run `daecore setup`. Daecore starts again when setup has finished. An
update does not lift the block; it exits with code `4`. With `--json`, status and Doctor
name the command in `blocker.action`.

**If setup cannot read `orphaned.json`,** give your account access to that file again,
then repeat setup with the same data folder.

**If an agent's settings changed after the review,** look at the file, close programs
that edit it, then run the command again and approve the new review.

### Daecore uses more disk space than expected

`daecore status -v` splits the space by category: runtimes, which are the installed
versions of Daecore with their packages, models, indexes, saved memory and recovery
copies.

Daecore removes what it no longer needs by itself, such as older versions, unused
packages and replaced index files. An index file that failed its checks stays for
seven days after its replacement works.

When a task needs more room than there is, Daecore can clean up, measure again and
refuse the task if the space is still too small. Then free space on the drive, or
[move Daecore's folder](moving.md#moving-daecores-folder-on-the-same-device) to another
local drive, and run the command again.

Don't delete files in Daecore's folder by hand, except the few that
[Files and folders](reference/files.md#what-you-can-delete) names.
[Storage internals](https://github.com/tuan-hg/daecore/blob/main/docs/development/storage-internals.md#what-the-disk-figures-count)
explains what each figure counts.

### Status warns that retained files need attention

Daecore keeps a file when it cannot tell whether something still needs it.
`daecore status -v` names each one and the reason.

- **Unknown files** stay until you decide.
- **Orphaned work** was left by a one-time tool or another version of Daecore. Look at
  what the folder holds, then delete it yourself.

Daecore checks every hour, so a file that you removed can still be listed for a while.

## Moving memories and Daecore's folder

[Moving to another device](moving.md) has the normal steps. These are the messages you
can meet on the way.

### An export file does not open

| Message | What to do |
|---|---|
| "that code doesn't open this file" | Check each word against the code you wrote down. It may belong to another file. |
| "word N isn't in the code list" | Correct the spelling of that word |
| "the code has 6 words; N were entered" | Add the missing word or remove the extra one |
| "this file was made by a newer Daecore; update this device" | Run `daecore update` on this device, then import again |
| "this file was made by an older Daecore" | Update the other device, export again and import the new file |

After three wrong codes, import ends and changes nothing. Run it again to retry.
Without the code nobody can open the file, so export again on the original device.

### The export code was not shown

Export again. The code cannot be recovered from the file. Daecore tries to delete a
file whose code was never shown; if one is left, the message gives its path and you can
delete it.

### The other device still uses a change you undid

You corrected a memory here, moved it to another device, then undid the correction
here. Import refuses a later file from that device if memories there still build on the
undone version.

1. On the other device, run `daecore forget` with the ID that the message names.
2. Export again there. Export asks whether to erase the memory now.
3. Import the new file here. Until then, nothing on this device changes.

### An import was interrupted

Run `daecore memory import FILE` again, with the same file and code. Daecore finishes
the import or shows its saved result, and keeps memories that you saved since.

- **"Already imported", but the report cannot be verified:** the import is done. Only
  its counts are lost.
- **The completion record is busy:** wait a moment, then run the import again.
- **The completion record is missing or damaged:** Daecore keeps the recovery files.
  Run `daecore status -v`.
- **The saved report belongs to a different export:** check that you chose the right
  file. If it persists, [report it](#sharing-a-report) with the export's ID, and never
  share the file or its code.

### The old folder stays, or the service stopped, after a move

- **`daecore status` shows the old folder as "being removed":** something still uses it.
  `daecore status -v` says what. Daecore deletes the folder once nothing does, and
  keeps files there that were never its own.
- **The result says the service "did not start at the new folder":** the move is done.
  Run `daecore restart`, then `daecore doctor` if that fails.

## Restoring a backup

[Backing up and restoring memory](backup.md) has the normal steps. Some messages call a
backup a *checkpoint*.

### A backup is refused or not offered

- **It belongs to a different installation.** Only the installation that made a backup
  can restore it. To bring memories from another device, use [an export](moving.md).
- **It is listed under "Not offered for restore".** The row gives the reason. A backup
  from another Daecore version needs that version, so keep it.
- **It cannot be verified.** Files in it are missing or changed, or its key is not
  available. Leave the folder as it is and choose another backup.
- **The installation changed after you approved.** Something was saved in between. Run
  the restore again and read the new review.
- **The restore stops while it builds the search index.** A workspace's folder or a file
  in it cannot be read. Connect the drive or close the program that holds the file, then
  restore again. Daecore has put back the memory you had.

If putting it back fails too, Daecore keeps what the recovery needs, and the error names
the next step.

## Sharing a report

Use the [issue tracker](https://github.com/tuan-hg/daecore/issues) for bugs. Give the
command, the version, the message and the part of Doctor's output that matters.

Remove secrets, private text and paths that identify you first, and keep the originals.
For tampering or a vulnerability, use [private security reporting](../SECURITY.md)
instead.

## Related pages

- [How search works](architecture/search.md#follow-a-failure-through-the-same-flow):
  how a search reports a failed step instead of hiding it.
- [Storage and recovery](architecture/storage.md#recovering-after-a-process-dies):
  how an interrupted operation is finished, rolled back or left blocked with a fix.
- [Approvals and unattended commands](reference/approvals.md#uninstall-and-purge): why a
  script's purge is refused.
