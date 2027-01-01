# Files and folders

This page names the files Daecore keeps on your device, says what each one holds,
and which ones you may delete.

Most of them are in Daecore's folder, normally `~/.daecore`. Some appear only when
they are needed, so your folder may not have them all.

**On this page:** [What you can delete](#what-you-can-delete) · [Memory and keys](#saved-memory-and-keys) · [Search index](#search-index) · [Settings](#settings-and-choices) · [Programs](#programs-and-models) · [Logs](#logs) · [State](#state-and-work-in-progress) · [Other places](#outside-daecores-folder)

## What you can delete

Daecore removes what it no longer needs by itself. Many of these files depend on
each other, so delete only these by hand:

| What | When |
|---|---|
| Your query history | At any time, [with Daecore disabled](../privacy-and-security.md#query-logs) |
| `recovery/damaged-<id>` | When you no longer need the [damaged memory](../backup.md#what-a-restore-leaves-alone) it keeps |
| Orphaned work that status names | After you [look at what it holds](../troubleshooting.md#status-warns-that-retained-files-need-attention) |

For everything else there is a command:

| To | Use |
|---|---|
| See what takes space | [`daecore status -v`](../troubleshooting.md#daecore-uses-more-disk-space-than-expected) |
| Take a workspace out of the index | `daecore remove WORKSPACE` |
| Erase a memory | [`daecore forget`](../erasure.md) |
| Put the folder on another drive | [`daecore relocate PATH`](../moving.md#moving-daecores-folder-on-the-same-device) |
| Remove Daecore | [`daecore uninstall`](../install.md#uninstalling) |

> [!WARNING]
> Never delete `projects` or `.keystore`. The first is your saved memory. The second
> can hold the only key that opens it.

## Saved memory and keys

These files can't be rebuilt from anything else.

| Name | What it holds | Encrypted |
|---|---|---|
| `projects/default/store.enc` | All saved memory, with the synced copy of agent memory | Yes |
| `meta.enc` | Records that integrity checks and recovery use | Yes |
| `erasure.enc` | Erasures that are waiting, and the record that keeps erased memories from coming back | Yes |
| `.keystore` | Which key store holds the master key, and this installation's identity. With Windows DPAPI, also the key itself | The key is |
| `recovery/checkpoints` | The [backups](../backup.md) that Daecore makes | The memory in them is |

A database can have two companions with the same name and `-wal` or `-shm` at the
end. The newest changes can be in the first of them, so never copy or delete one
of these files alone.

## Search index

Daecore can build the index again from your files and saved memory. Still, don't
delete parts of it: these files refer to each other. To rebuild it, run
`daecore refresh --all`.

| Name | What it holds | Encrypted |
|---|---|---|
| `index.db.gen-*` | The index that searches read, one numbered file for each full build | Yes |
| `index.db.objects-*.enc` | Text and search data that the numbered files share. A folder ending in `.roots` tracks what is in use | Yes |
| `index.db.pointer.json` | Which numbered file is in use | No |
| `index.db.generations-activated.json` | A note that the pointer must exist from now on | No |
| `index.db.diagnostics` | Notes about builds that failed. The failed file has `quarantined` in its name | No |

## Settings and choices

None of these files are encrypted.

| Name | What it holds |
|---|---|
| `daecore.toml` | Your [settings](../configuring.md). The only file here that you edit |
| `daecore.toml.last-valid` | The last settings that Daecore could use |
| `workspaces.toml` | Your workspaces. `daecore add` and `daecore remove` change it |
| `workspaces.toml.last-valid` | The last list of workspaces that Daecore could use. A damaged or deleted `workspaces.toml` is put back from it |
| `workspaces.damaged.toml` | A damaged `workspaces.toml` that Daecore replaced. Daecore never reads it |
| `external_imports.json` | Which agent memory folders you connected or refused |
| `external_imports.damaged.json` | A copy of the file above, kept when setup had to replace a damaged one. Daecore never reads it |
| `native-discovery.json`, `native-folders.json` | Agent memory folders that Daecore found, and connected ones that went missing |
| `setup-targets.json` | Which files in your agent apps setup manages, so that it can clean them up |
| `sync-policy.json` | Whether automatic syncing is on |
| `disabled`, `disabled-workspaces` | Present while Daecore, or a workspace, is disabled |
| `assurance-intent.json` | Which features should be on, for the health checks |
| `execution-profile.json`, `acceleration-check.json` | Whether models run on the GPU or the CPU, and the speed test behind that choice |
| `fs_virtualization_acknowledged.json` | Your approval to keep the folder in a synced place |

## Programs and models

| Name | What it holds |
|---|---|
| `runtime` | The installed version of Daecore with its packages, and a download cache |
| `models` | The search models. `DAECORE_MODELS_HOME` can put them elsewhere |
| `core-wheels` | Compiled parts of Daecore, kept so that an update from source is faster |
| `recovery/updates` | Records of recent updates, and what an unfinished one needs to go back |
| `update-state.json`, `pending-update-state.json` | The installed version and the last check for a new one, and the version being installed |
| `runtime-update.json` | The update in progress |
| `update-errors` | The full output of the last commands that failed during setup or an update |

## Logs

The query log is encrypted. The others are ordinary text, and can hold file paths
and error messages, so [read them before you share them](../privacy-and-security.md#diagnostics-and-sharing-logs).

| Name | What it records |
|---|---|
| `queries.jsonl`, `queries.jsonl.archive` | Searches by your agents. [Kept until you delete them](../privacy-and-security.md#query-logs) |
| `mcp_events.jsonl` | Each tool call and connection, without the query text |
| `daemon_events.jsonl` | What the service and commands did |
| `reindex_events.jsonl` | Index updates |
| `daemon-boot.log` | How the service started |
| `cli-crash.log` | Details of a command that crashed |
| `command-history.jsonl` | Which commands ran and how they ended |
| `profile.log` | How long searches and model loading took |
| `prune_audit.jsonl` | What Daecore cleaned up |
| `tool-usage.sqlite3` | Counts and timings of tool calls, for `daecore status` |

A log with a number at the end, such as `daemon_events.jsonl.1`, is an older part.

## State and work in progress

Daecore manages these files itself. An unfinished task needs its files to continue or
to go back, so leave them alone after a crash too.

| Name | What it is for |
|---|---|
| `daemon.pid`, `daemon.last_seen` | Shows that the service runs, and where |
| `*.lock`, `.mutation-requests`, `native-source-transitions` | Keeps two programs from changing the same thing at once |
| `work` | Temporary files of a task, such as an import |
| `imports` | A report for each import |
| `config-transaction.json`, `workspace-reattach.json` | A workspace change in progress |
| `relay` | Messages between an agent's connection and a starting service |
| `mcp_connections.json` | Open and recent agent connections |
| `watcher-state.json`, `scheduler_state.json` | Why syncing is paused, and when each background task last ran |
| `resource-usage.json`, `drift-state.json`, `document-review-offers.json`, `state` | The last measurements and notices |
| `runtime-config-stamp.json`, `setup-config-stamp.json`, `runtime-verified.json` | Which settings are applied, and when the installation last passed its check |
| `projects/default/.store.stopped.json` | A note that saved memory was checked and closed cleanly, so that the next start is faster |
| `.breach_active` | A mark that an integrity check found damage or a change it can't explain |
| `orphaned.json` | Left by an uninstall beside the memory it keeps |
| `relocation.json` | Shows that a move into this folder was completed |
| `daecore.retired.json` | Marks an old folder that is no longer used, for example after a move |

## Outside Daecore's folder

| What | Windows | macOS | Linux |
|---|---|---|---|
| Where Daecore's folder is (`home.json`), and locks that all Daecore programs share | `%LOCALAPPDATA%\DaecoreControl` | `~/.local/state/daecore-control` | `~/.local/state/daecore-control` |
| The programs that connect your agent apps, and the Python they start | `%LOCALAPPDATA%\Daecore` | `~/Library/Application Support/Daecore` | `~/.local/share/daecore` |
| The [connection file](../programs.md#the-connection-file) for your own programs | `%LOCALAPPDATA%\Daecore\mcp.json` | `~/Library/Application Support/Daecore/mcp.json` | `~/.local/share/daecore/mcp.json` |
| Files being written outside Daecore's folder | `%LOCALAPPDATA%\daecore-atomic` | `~/.local/state/daecore-atomic` | `~/.local/state/daecore-atomic` |

`XDG_STATE_HOME` changes the `~/.local/state` paths, and on Linux `XDG_DATA_HOME`
changes `~/.local/share`.

- **Your agent apps:** setup adds entries to their settings and instruction files.
  [Each app's page](../integrations/README.md#agent-apps) names them.
- **The master key:** except with Windows DPAPI, it is in
  [the system's key store](../privacy-and-security.md#stored-data-and-keys).
- **The `daecore` command:** uv or pipx installed it and keeps it.

## Related pages

- [Storage and recovery](../architecture/storage.md): how these files work together.
- [Privacy and security](../privacy-and-security.md#stored-data-and-keys): what is
  encrypted, and why a copy of the folder is not a backup.
- [Backing up and restoring memory](../backup.md): the backups Daecore makes, and
  your own.
