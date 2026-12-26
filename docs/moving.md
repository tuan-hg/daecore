# Moving to another device

Your saved memories live on one device. To use them on another, export them on this device into one encrypted
file, then add that file on the other device. The same file is also how your memories survive losing this device,
so it is worth keeping a recent one.

To move Daecore's folder to another drive on the same device, see
[moving Daecore's folder](#moving-daecores-folder-on-the-same-device) instead.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/moving-dark.svg">
  <img src="../assets/diagrams/moving-light.svg" alt="On this device, export saves your memories to an encrypted file and shows a six-word code once; keep the two apart. On the other device, import asks for the code, previews the counts, adds the memories after approval, keeping that device&#x27;s copy of any exact match, and offers to link projects to local folders." width="914">
</picture>

## What moves and what stays

| In the export file | Stays on this device |
|---|---|
| Saved memories, current and retired, with their history, corrections, notes and citations | Your project folders and documents; each device indexes its own |
| Agent memory from connected agent apps, which arrives as saved memory | Agent app connections, settings, models and keys |
| The project each memory belongs to, by name and Git remote | Search history, usage and forget requests |

The file captures one point in time. After the move, the two devices are independent: a later change on one does
not reach the other. To bring later memories over, export again.

[Storage and recovery](architecture/storage.md#moving-memories-between-devices) explains how export and import carry
and check each memory. [Recall returns](architecture/memory.md#recall-returns)
explains which counts the destination keeps.

## Before you start

- Set up Daecore on the other device with [the quickstart](quickstart.md). It does not need any projects or memories
  yet, and it can also be a device you already use.
- Update both devices with `daecore update`. Import never converts a file, so a file in a different stored format
  is refused.
- Use an interactive terminal on both devices. Both commands ask questions, also with `--json`.

## Export on this device

1. Run `daecore memory export FOLDER`, naming a folder outside Daecore's own folder, such as a USB drive. Without
   `FOLDER`, the file goes in the current folder.
2. If a forget request is waiting, export asks whether to erase its memories now. Pressing Enter keeps its undo window and
   cancels the export.
3. Check the counts and approve.
4. Daecore writes `daecore-memories-YYYY-MM-DD.daecore` and shows a six-word code once. Write the code down and
   keep it apart from the file.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/terminal/memory-export-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/terminal/memory-export-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/terminal/memory-export-dark.svg">
  <img src="../assets/terminal/memory-export-light.svg" alt="daecore memory export counts 1,248 memories and asks before it saves them. Then it names the encrypted file on drive E and shows a six-word code, which it shows only once." width="640">
</picture>

*Example data. Every export gets a new code.*

Some drives cannot save the file in a way that protects existing files from
being overwritten. If Daecore reports this, export to a local folder first.
Then copy the encrypted file to the drive under an unused name.

> [!IMPORTANT]
> Anyone with both the file and the code can read your memories, so keep them in
> separate places.

Without the code, the file shows only its export
date, in its name. If the code never appeared, nobody can open the file; run the export again.

## Add the memories on the other device

1. Run `daecore memory import FILE`.
2. Enter the code. Spaces, hyphens or commas can separate the words, and case does not matter.
3. Check the preview. It names the device and time of the export and shows how many memories will be added and how
   much space is needed. It also counts the memories that are:
   - **already here:** an exact match keeps this device's copy and its history;
   - **withheld:** this device permanently forgot them, or undid the change that made them, so they stay out;
   - **skipped:** their correction history cannot be separated from memories already here.
4. Approve to add the memories. Daecore makes a backup first, so the import can be undone.
5. Link projects. For each project in the file that matches one here by Git remote, or else by a unique name,
   import asks whether to link them; the default is No. A linked project's memories show under this device's
   project, and their document citations are checked against this device's folder. When several folders here
   share the remote, run `daecore add FOLDER` on the one you mean.
6. Choose whether to delete the export file. The default keeps it.

## After the move

- Connect this device's agent apps with `daecore setup`. To connect its Claude Code or Codex memory, run
  `daecore sources -v`, then `daecore sync connect SOURCE` with the source reference it shows.
- Add your project folders with `daecore add FOLDER`. When a folder matches a project from the file, `add` offers
  the link too.
- Importing the same file again adds no memories and offers any project links you declined.
- To undo a mistaken import, restore the backup it took with `daecore memory restore`. That backup of your
  latest import stays for seven days. Restore replaces saved memory as a whole, so changes made after the import are
  undone too. See [restoring a backup](backup.md#restore-a-backup).

If the code is refused or the file comes from a different Daecore version, see
[troubleshooting](troubleshooting.md#an-export-file-does-not-open).

## Keep an export in case this device is lost

A [backup](backup.md) restores only the installation that made it, so it cannot bring your memories to a new
device. An export file and its code can. Export now and then, and keep the file and the code in separate places.

## Moving Daecore's folder on the same device

`daecore relocate PATH` moves Daecore's folder to another folder on a fixed local drive, for example out of a
cloud-synced folder.

1. Preview the move with `daecore relocate PATH --dry-run`.
2. Run `daecore relocate PATH` and approve it. Daecore stops briefly, moves the folder and starts again there.
   Every program and agent app finds it without a restart.

On the same drive, Daecore renames the folder. Otherwise it copies it, checks the copy and removes the old folder
once nothing uses it.

- If there is too little space, the original folder stays as it was.
- If the move is interrupted before the new location is recorded, the original folder stays in use. After that, the
  move is completed.
- Agent app files that you edited by hand to start Daecore from inside its folder are not changed. The result lists
  them.

The move is refused when:

- `DAECORE_HOME` is set, because it outranks the recorded location. The message says how to clear it.
- `DAECORE_MODELS_HOME` names a folder inside Daecore's folder.
- The `daecore` command is older than the runtime. Run `daecore update` first.

If the old folder stays or the service does not start afterwards, see
[troubleshooting](troubleshooting.md#the-old-folder-stays-or-the-service-stopped-after-a-move).

## Related pages

- [Backing up and restoring memory](backup.md): the copies Daecore keeps on this device.
- [Erasing memory](erasure.md): how erasures travel with an export.
- [Privacy and security](privacy-and-security.md#erasure-and-retained-copies):
  what an export file holds.
- [Troubleshooting](troubleshooting.md#moving-memories-and-daecores-folder):
  problems with an export, an import or a move.
- [Storage and recovery](architecture/storage.md#moving-memories-between-devices):
  what export and import keep, convert and check for each memory.
- [Recall returns](architecture/memory.md#recall-returns): where a newly imported saved memory's counts start.
