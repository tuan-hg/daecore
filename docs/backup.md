# Backing up and restoring memory

This guide covers the copies Daecore keeps of your saved memory, how to make
one yourself, and how to go back to one.

Daecore backs up your memory by itself, with nothing to set up. Those backups
are in Daecore's own folder, so they are lost if its disk is lost. To be safe
from that, also keep [an export](moving.md#keep-an-export-in-case-this-device-is-lost).

**On this page:** [Backup or export](#backup-or-export) · [Automatic backups](#when-daecore-backs-up) · [What a backup holds](#what-a-backup-holds) · [Make a backup](#make-a-backup-yourself) · [Restore](#restore-a-backup)

Some messages and folder names say *checkpoint*. A checkpoint is a backup.

## Backup or export

| | Backup | Export |
|---|---|---|
| **Made by** | Daecore itself, or `daecore memory backup` | `daecore memory export` |
| **Opens on** | The installation that made it | Any device with Daecore, with the file's code |
| **Bringing it back** | Replaces all saved memory | Adds memories to those already there |
| **Use it after** | Damaged memory or a mistaken import | A lost disk or device |

[Moving to another device](moving.md) explains exports step by step.

## When Daecore backs up

- **While its service runs,** at most every six hours, and only when what a
  backup holds has changed. It waits for a quiet moment, so that the copy does
  not slow a search.
- **Before each update and each import,** so that you can go back.

The service runs while an agent app is connected. The backups are in
`recovery/checkpoints` in Daecore's folder, normally `~/.daecore`. Under
**Installation**, `daecore status` shows the time of the newest automatic backup
and of your last manual one.

### Which backups it keeps

Daecore keeps three automatic backups and removes the others:

- the newest;
- the first one of the latest week;
- an older one. With regular use it is one to six weeks old.

Until there are older backups, recent ones take those places. Time alone
removes none. Daecore can keep more than three, for example while an update
still needs one, or for seven days after an update changed the storage format.
While Doctor reports an integrity breach, which means that stored memory may be
damaged, Daecore makes no scheduled backup and removes none.
[Storage and recovery](architecture/storage.md#publication-and-retention-are-separate)
has the exact rule.

> [!IMPORTANT]
> The backup made before an update or an import is one of these three. Six hours
> later, the next automatic backup can already replace it. To be able to undo an
> import after that, [make your own backup](#make-a-backup-yourself) before you
> start it.

## What a backup holds

A backup is encrypted. It holds:

- **All saved memory:** current and retired memories with their history,
  corrections, notes and citations, and the synced copy of agent memory.
- **Daecore's health records,** such as the checks it ran and the backups it
  verified.
- **Files that tie it to this installation.** It opens only under your user
  account on this device.

It leaves out:

- your settings file `daecore.toml`, the list of workspaces, and which agent
  memory is connected;
- your documents and other files;
- the search index, which a restore builds again, and the models;
- the query logs.

> [!NOTE]
> The backup and restore commands say "settings" for the health records. To keep
> a copy of `daecore.toml`, copy that file yourself.

## Make a backup yourself

Make one before a change you may want to undo. Daecore never removes a backup
that you made outside its own folder.

1. Run the command with a folder that does not exist yet. Daecore creates it.

   ```bash
   daecore memory backup D:/daecore-backup-1
   ```

2. Wait for **Backup saved**, with the number of memory records. By then Daecore
   has read the copy back and checked it.

If it says that the destination already exists, choose a new name. A backup is
never written over an existing folder.

Uninstalling Daecore deletes the backups in its own folder and leaves the ones
you made elsewhere.

Any backup can still hold words that you erase later with `daecore forget`. An
automatic one stays until newer ones replace it, which can take weeks. Delete
your own yourself. See
[erasure and retained copies](privacy-and-security.md#erasure-and-retained-copies).

## Restore a backup

Restore when `daecore doctor` tells you to, after the steps its `fix:` line
names, or to undo an import. To undo one wrong correction, ask your agent to
[revert it](architecture/memory.md#undo-a-correction) instead.

> [!WARNING]
> A restore replaces all saved memory. What was saved after the backup is lost,
> so make a backup of the present state first if you may need it.

**Before you start,** connect any drive that holds a folder you added to
Daecore. A restore reads those folders again to build the search index, and
stops if it cannot.

1. Look at a backup without changing anything. Daecore lists the ones it keeps,
   with when and why each was made, and you choose one.

   ```bash
   daecore memory restore --dry-run
   ```

   To undo an import, choose the one marked *before a change* from that time. The
   preview checks the whole backup, shows what it holds and what it would
   replace, and ends with **Preview only**.

2. Restore it. Choose the same backup, read the review and approve. The question
   says "memory and settings", but your `daecore.toml` is not changed.

   ```bash
   daecore memory restore
   ```

3. Wait for **Memory restored**. Daecore stops its service, replaces the memory,
   then builds and checks the search index. This can take as long as the first
   index did, and agents cannot use Daecore until it ends.

For a backup you made yourself, add its folder to both commands, for example
`daecore memory restore D:/daecore-backup-1 --dry-run`.

If a step fails, Daecore puts the memory you had back. If a backup is refused or
not offered, see [troubleshooting](troubleshooting.md#a-backup-is-refused-or-not-offered).

### What a restore leaves alone

- **Erased memory stays erased,** even when the backup still holds it. If the
  present memory is damaged, the review says whether that is certain.
- **Your settings, workspaces and connected agent apps** stay as they are now.
- **Damaged memory** that a restore replaces is kept in
  `recovery/damaged-<id>` in Daecore's folder. Delete it once you no longer need
  it.

## Related pages

- [Moving to another device](moving.md): export files, and what they carry.
- [Erasing memory](erasure.md): what `forget` removes.
- [Restoring from a checkpoint](troubleshooting.md#restoring-from-a-checkpoint):
  problems with a backup or a restore.
- [CLI reference](reference/cli.md#daecore-memory-backup): every option, and use in scripts.
- [Storage and recovery](architecture/storage.md#what-a-checkpoint-includes):
  how a backup is made, checked and restored.
