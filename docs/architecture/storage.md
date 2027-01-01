# Storage and recovery

This page explains where Daecore keeps your data, and what happens to it during a
backup, a restore, a move or a crash.

One rule stands behind all of it: saved memory can't be replaced, and the index can. So
saved memory is kept apart from the index, and a new index is used only after it was
checked. After a restore, Daecore builds the index again, so that a search never reads
memory from one time through an index from another.

For the commands, see [Backing up and restoring memory](../backup.md),
[Moving to another device](../moving.md) and
[Approvals and unattended commands](../reference/approvals.md).

**On this page:** [Data and keys](#which-files-own-the-data) · [Backups](#what-a-backup-includes) · [Restore](#a-restore-begins-with-a-proved-plan) · [Folder location](#where-daecores-folder-is-recorded) · [Moving memories](#moving-memories-between-devices) · [Crash recovery](#recovering-after-a-process-dies)

## Which files own the data

Three things are originals, and the index is built from them:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/stores-dark.svg">
  <img src="../../assets/diagrams/stores-light.svg" alt="The files of your workspaces, the memory files of Claude Code and Codex, and saved memory are the originals, and the index is built from them. The store of saved memory also keeps agent memory, the synced copy of those memory files. A full build writes a new file beside the index in use and checks it. Searches switch to it only after the check, and the index before it is kept for about a day. A build that fails the check is set aside, and the index in use stays. When one of your files changes, the index in use is updated. A backup holds saved memory, agent memory and what opens them, and no index." width="740">
</picture>

- **The files of your workspaces** stay in your folders, and Daecore reads them there.
- **The memory files of Claude Code and Codex** belong to those apps. Daecore keeps agent
  memory, its synced copy, in the same store as saved memory, and the index reads each
  file's text when it adds that file.
- **Saved memory** is in
  [one encrypted store](https://github.com/tuan-hg/daecore/blob/main/src/daecore/memory/canonical/location.py)
  for the whole installation. Each change is on disk before Daecore reports success. The
  store also keeps the names of projects and the links you confirmed, so a memory still
  knows its project when the folder is removed or linked again. A workspace has no memory
  store of its own.

Two more files belong to them:

- **Encrypted metadata** holds records that integrity checks and recovery use.
- **The index** holds passages, the structure of documents and the data that searches
  need, all made from the three originals. Because it can be built again, no backup
  includes it. It can't replace lost memory, because your documents don't hold what
  agents saved.

  A full build writes a new file beside the index in use, and searches switch to it only
  after it was checked. The index before it stays for about a day. A build that fails the
  check is set aside. When one of your files changes, only its passages are replaced.

Settings, the list of workspaces, models and the journals of unfinished work are files of
their own. A recovery names exactly the files it replaces.
[Privacy and security](../privacy-and-security.md#stored-data-and-keys) says which files
are not encrypted, and [Files and folders](../reference/files.md) lists every file by name.

## Keys have one owner

One [part of Daecore](https://github.com/tuan-hg/daecore/blob/main/src/daecore/security/key_material/__init__.py)
handles all keys. It gets the master key from the system's key store, tests it on the
encrypted data, and derives a separate key from it for memory, the index, backups, exports
and query logs. No other part chooses a key store, or makes a new key when a database
doesn't open.

- **A new installation** uses a key store that the system offers, and records which one.
  On Windows that is DPAPI, or else Credential Manager; on macOS the login Keychain; on
  Linux a desktop keyring, such as GNOME Keyring or KWallet. Setup refuses a device with
  none of these, because Daecore never keeps a key in a plain file.
- **Later starts** use only the recorded key store. If it isn't available, Daecore refuses
  to start and never switches to another key silently.
- **Encrypted data that exists** prevents a new key. If Daecore can't tell whether there is
  such data, it refuses too.

## What a backup includes

[`daecore memory backup`](https://github.com/tuan-hg/daecore/blob/main/src/daecore/cli/commands/memory/backup.py)
makes a backup that only this installation can open. It carries an authenticated list of its
files, so that Daecore notices any change to them.

| In the backup | Not in the backup |
|---|---|
| The encrypted memory store, with saved memory and agent memory | The index |
| The encrypted metadata | The models |
| What opens it: the sealed keys and the identity of the installation | The query log |
| The list of its files | Your project's files, and the settings of your agent apps |

Even an empty backup needs the key store, because restoring it replaces saved memory. After
a restore, Daecore builds the index again with the models and enabled workspaces that the
installation has then.

## Making and checking a backup

When an automatic backup is due, Daecore waits for a quiet moment, so that the copy does
not slow a search. While an agent app is connected, that is a minute without a new session
or a finished call. When all have disconnected, it is 10 seconds. After five minutes of
waiting, a shorter pause is enough. A request that is running always goes first. Backups
you make yourself, and those before an update, don't wait.

The [backup engine](https://github.com/tuan-hg/daecore/blob/main/src/daecore/backup/checkpoint/engine.py)
fixes the state of the databases at one moment and copies them into a private folder, so
agents can go on saving meanwhile. Then it reads the whole copy back and checks it, and
only then does the backup get its final name.

The [check](https://github.com/tuan-hg/daecore/blob/main/src/daecore/backup/checkpoint/verify.py)
covers the list, the files and their sizes and fingerprints, the identity of the
installation, and the format and content of the databases. An extra file, a missing one or
a link fails it. If Daecore has no room to run the check, it says so and doesn't call the
backup damaged.

## Publication and retention are separate

A backup needs a folder that doesn't exist yet. Daecore never adds to an existing backup or
writes over one. It records the backup after the folder has its final name, so an
interruption in between can leave a complete folder without that record.

All backups are made the same way. How long they stay depends on
[who made them](https://github.com/tuan-hg/daecore/blob/main/src/daecore/backup/checkpoint/contracts.py).
Daecore never deletes one that you made in a folder of your own. Before it deletes one of
its own, it checks that the backup is genuine, and it reports one it can't read and keeps
it.

Automatic backups, scheduled or made before a change, share three places:
the newest, the first one of the latest week, and the first one of the latest
month before that week.

- Weeks start on Monday in UTC, and each belongs to the month it starts in.
- A backup that starts a new week replaces an older one only once a newer
  backup exists. Until there are older ones, recent ones take those places.
- After an update changes the storage format, older-format backups give up
  the places of the week and the month. The newest of them stays for seven days
  as the way back from a faulty conversion. Restoring it needs the Daecore
  version that made it.
- The backup made before the newest import stays for seven days beside
  these three, so that the import can be undone.
- An old backup that can't be read is kept and shown, and doesn't block a new one. An
  unsafe backup folder, a missing key store or an incomplete list of the backups does.

When Daecore says whether you have a working backup, it counts only its own automatic ones
that this version can restore and that passed their check. Backups you made yourself stay
usable, but don't count. Doctor doesn't rely on the record of a check. It reads the backups
again, because a record doesn't prove that a backup works.

## A restore begins with a proved plan

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/restore-dark.svg">
  <img src="../../assets/diagrams/restore-light.svg" alt="Restoring a backup: a preview checks it without changing anything; after approval, which is rechecked, Daecore stops, its saved memory is replaced, the index is built again and checked, and Daecore reopens with memory and index matching. If any step after approval fails, the restore rolls back." width="914">
</picture>

`daecore memory restore --dry-run` shows what a restore would do. The
[planner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/backup/checkpoint/restore.py)
checks the whole backup and writes down what it would replace, in the state that the
installation has now. It changes nothing and doesn't start the service.

Your approval covers exactly that plan. Before it changes anything, the restore checks the
backup, the installation and the record of your erasures again, and any change makes the
plan invalid. If the present memory is damaged, the plan says so. If the key, the identity
or the record of erasures is missing, the restore can refuse to run.

## Replacement stays closed until verification

A restore stops the service, so nobody can use Daecore until it ends. First it saves what
it needs to go back. Then it puts the memory from the backup in place, checks it, leaves
out what you erased, and builds the index again. Your workspaces and settings stay as they
are.

If a workspace's folder or a model is missing, the index can't be built. The restore then
fails and goes back, because memory and index would not match. A backup can also be empty,
and the plan and the result say so. [Restore a backup](../backup.md#restore-a-backup) has
the commands, step by step.

## Failure returns to the previous state or stays blocked

If a step fails, the restore puts back the memory and the index you had, both together. If
that fails too, Daecore keeps what the recovery needs, stays closed, and the error names
the next step.

- A closed terminal or a file that is in its place doesn't prove that a restore finished.
  Each restore keeps a journal on disk, and the journal decides how it continues.
- Daecore can also fail to start after the new memory is in place and checked. So an error
  doesn't always mean that you still have the previous memory.
- A damaged database that a restore replaces is kept under `recovery/damaged-<id>/`. If it
  can't be kept, the restore goes back. [Erasing a memory](../erasure.md) later doesn't
  change these copies, so delete them yourself when you no longer need them.

## Erasure survives supported recovery

Daecore keeps a record of what you erased. A restore reads it before it brings memories
back, and leaves those out. If that record is missing, or older than the memory says it
must be, the restore refuses. If damaged memory can't show every earlier erasure, the
review says so before you approve. [Erasure and retained copies](../privacy-and-security.md#erasure-and-retained-copies)
says what erasing does not reach.

## Where Daecore's folder is recorded

Every Daecore program finds Daecore's folder in
[the same way](https://github.com/tuan-hg/daecore/blob/main/src/daecore/relay_support/home_location.py).
It uses the first of these that applies:

1. `DAECORE_HOME`, when set (intended for tests, development or a one-off
   `daecore setup` into a chosen folder).
2. `home.json`, in a folder of your user account outside Daecore's folder
   (`%LOCALAPPDATA%\DaecoreControl\control` on Windows).
3. `~/.daecore`.

Programs that are running read this again each time, so they follow a move. Setup records
the folder in `home.json`, so `DAECORE_HOME` doesn't have to stay set, and
`daecore status` warns if the two disagree. If `home.json` is damaged or not to be trusted,
every command refuses. Otherwise Daecore would start with an empty memory in `~/.daecore`.
The message tells you to run `daecore setup` once, with `DAECORE_HOME` set to your folder.

The relay that agent apps start is outside Daecore's folder, so a move changes no settings
of your agent apps. `daecore relocate` renames the folder if it can, and otherwise copies
it and checks the copy. Then it records the new place. An interruption before that keeps
the old folder, and one after it finishes the move. The old folder goes once nothing uses
it, and `daecore status` and Doctor name what still does.

## Moving memories between devices

`daecore memory export [FOLDER]` reads all memories at one moment. After you have seen the
counts and approved, it writes the encrypted file. It stops if you erased something
meanwhile, and it never replaces an existing file. Only at the end does it show the six-word
code.

- **What moves:** each saved memory with its ID, its history and who saved it. The file
  names the project of each memory, but the other device can read only the folders that you
  added there. Agent memory becomes saved memory, and the links to it change with it. It
  keeps its project if all the notes it was made from belong to that project.
- **What stays:** recall returns, agent connections and the record of what you erased. An
  export from before an erasure can still hold the memory. If somebody saves the same words
  again later, that is a new memory.
- **Corrections and undos:** a correction moves with all its memories, and with its undo if
  there is one. If you undid the same correction on both devices, that is no conflict. If
  the two states can't fit together, the import refuses. A memory that an undo removed here
  stays out when the other device still holds it. If memories there rely on it, the import
  refuses the file.

## Recovering after a process dies

An update, a restore or a move writes its progress to disk as it goes. When one is
interrupted, the
[coordinator](https://github.com/tuan-hg/daecore/blob/main/src/daecore/daemon/fence.py)
first checks whether its process still runs. If not, it reads the progress, and the work
continues or goes back. If the progress is unclear or doesn't fit, Daecore stays blocked
and names a step for you. That is why deleting a lock by hand is dangerous: it could open
data that is only half replaced.

Work in progress has
[its own folder](https://github.com/tuan-hg/daecore/blob/main/src/daecore/operation_files/work_area.py),
and Daecore cleans up only there. It doesn't assume that files of a dead process are
useless, because a recovery may still need them. `daecore status -v` names the files that
need your attention, and `daecore status --json -v` lists everything it checked. Such a
report is no permission to delete them;
[Troubleshooting](../troubleshooting.md#status-warns-that-retained-files-need-attention)
says what to do.

On Windows, another program, such as a virus scanner, can block a step while it has a file
open. It always blocks renaming the folder around that file. Daecore then
[tries again](https://github.com/tuan-hg/daecore/blob/main/src/daecore/file_replace.py)
for half a second, or for five seconds where a failure costs more: when it puts a finished
backup, a new index, an update's recovery copy or a copied folder in place, or puts data
back in a restore or an undo. Each try repeats the checks of that step. If the name is
already taken, it reports an error at once.

## Related pages

- [Architecture](README.md): the running parts, and how they work together.
- [Storage internals](https://github.com/tuan-hg/daecore/blob/main/docs/development/storage-internals.md): databases, index
  publication, cleanup and import, for contributors.
- [How memory works](memory.md): saves, corrections, recall returns and review queues.
- [Moving to another device](../moving.md): export, import and a move of Daecore's folder, step by step.
- [Backing up and restoring memory](../backup.md): the commands, step by step.
- [Troubleshooting](../troubleshooting.md#restoring-a-backup): a backup that is refused or not offered.
