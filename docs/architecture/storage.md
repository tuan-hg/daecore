# Storage and recovery

Daecore separates saved state from the structures used to search it. Saved
memory must survive an index rebuild, and an index can be replaced only after
its replacement has been checked. Recovery coordinates both so you never read
restored memory through an unrelated index.

This page follows those boundaries, then traces checkpoints, restore, folder
relocation, device transfer and crash recovery. For commands and approval
prompts, see [backing up and restoring memory](../backup.md) and the
[approval reference](../reference/approvals.md).

**On this page:** [Data and keys](#which-files-own-the-data) · [Checkpoints](#what-a-checkpoint-includes) · [Restore](#a-restore-begins-with-a-proved-plan) · [Folder location](#where-daecores-folder-is-recorded) · [Moving memories](#moving-memories-between-devices) · [Crash recovery](#recovering-after-a-process-dies)

## Which files own the data

Three things are sources of truth, and the index is built from them:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/stores-dark.svg">
  <img src="../../assets/diagrams/stores-light.svg" alt="Your workspace files, agent memory files and saved memory are the sources of truth, and the index is built from them. Saved memory also keeps the synced copy of agent memory, and each commit to it is on disk before the write returns. A full build writes a new index file beside the served one. It is verified, with plaintext rejected, before a pointer is replaced to name it and read back; only then do searches read it. A failed candidate is set aside for diagnosis, a file update changes the served index in one transaction, and the previous index is kept for about a day. A checkpoint holds saved memory, encrypted metadata, key envelopes and the home identity, and no index." width="911">
</picture>

- **Your workspace files** stay in your folders, where Daecore indexes them in
  place.
- **Agent memory files** belong to the agent app that wrote them. Daecore keeps
  a synced copy of their passages in saved memory, and the index reads each
  file's text when it publishes that file.
- **Saved memory** lives in one installation-wide encrypted store owned by the
  [memory location owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/memory/canonical/location.py).
  Each commit is on disk before the write returns. It also keeps project names
  and confirmed links, so a memory keeps its original project identity when its
  folder is removed or linked again. A workspace root records where documents
  come from; it does not select a separate memory database.
- **Encrypted metadata** holds installation records used by integrity and
  recovery checks. Neither saved memory nor metadata is interchangeable with
  the retrieval index: rebuilding search cannot reconstruct lost memory from
  your original documents.
- **The retrieval index** holds passages, document structure, filtering data
  and search representations derived from all three sources. Because it can be
  rebuilt, no checkpoint includes it. A full build writes a new file beside the
  served one and switches to it only after verification.

Settings, workspace registration, model files and operation journals have their
own owners. A recovery operation names the exact files it replaces rather than
treating the home directory as an undifferentiated backup. See
[privacy and security](../privacy-and-security.md#stored-data-and-keys) for
which files remain readable as ordinary files.

## Keys have one owner

The [key-material interface](https://github.com/tuan-hg/daecore/blob/main/src/daecore/security/key_material/__init__.py)
selects a provider, resolves an existing master key, proves it against
encrypted data and derives separate keys for memory, indexes, checkpoints,
transfer staging and query telemetry. Callers ask for the key their purpose
needs; they never choose a provider on their own or mint replacement material
when opening a database fails.

- **New home:** Daecore selects an available supported provider and records the
  choice. Windows tries DPAPI before Credential Manager; macOS uses the login
  Keychain and Linux uses a desktop keyring (such as GNOME Keyring or KWallet).
  A host with none of these is refused, because keys are never stored in plain
  files.
- **Later starts:** Daecore uses only the recorded provider. If that provider
  is unavailable, startup refuses rather than silently switching to another
  key.
- **Guarding existing data:** a caller needs permission to initialize key
  storage before creating a key, and existing encrypted artifacts prevent
  minting over data. An inconclusive check refuses conservatively.

## What a checkpoint includes

`daecore memory backup CHECKPOINT_DIR` creates an authenticated,
installation-bound checkpoint through the
[backup command owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/cli/commands/memory/backup.py).

| Included | Excluded |
|---|---|
| Encrypted saved-memory stores (including synced agent memory) | Derived retrieval indexes |
| Encrypted installation metadata | Model bundles |
| Key envelopes and home identity | Query telemetry archives |
| Authenticated manifest | Original workspace files and host configuration |

Even an empty checkpoint requires initialized key custody, because restoring it
replaces saved state. Rebuilding search after a restore uses this
installation's model assets and enabled workspaces.

## Capturing and checking a checkpoint

When an automatic backup is due, Daecore looks for a quiet period so the
copy and its checks are less likely to slow a search. It waits for a minute
without a new session or completed call while a client is connected, or
10 seconds if all clients have disconnected. After five minutes of waiting,
the next idle check can start the backup even after a shorter gap.
An active request still takes priority. This delay does not apply to manual
backups or checkpoints taken before an update.

The [checkpoint engine](https://github.com/tuan-hg/daecore/blob/main/src/daecore/backup/checkpoint/engine.py)
pins participating database snapshots under coordinated access and copies them
into private working storage so ordinary writers can continue. It checks key
envelopes and identity bytes against the inventory, then verifies the completed
copy before publishing the directory.

The [verifier](https://github.com/tuan-hg/daecore/blob/main/src/daecore/backup/checkpoint/verify.py)
checks manifest authentication, declared file set, sizes, digests, installation
identity, database formats and contents. Extra or missing files and symbolic
links fail verification; an unavailable scratch area is reported as a
verification failure rather than proof of corruption.

## Publication and retention are separate

Checkpoint creation requires an unoccupied destination and rechecks it before
renaming the verified directory into place, never merging into or overwriting
an existing checkpoint. The engine records creation and verification afterward;
an interruption between rename and record can leave a directory without a
completed receipt.

Explicit, scheduled and pre-change checkpoints use the same engine with
different rules under the
[checkpoint retention policy](https://github.com/tuan-hg/daecore/blob/main/src/daecore/backup/checkpoint/contracts.py).
Managed cleanup authenticates candidates, runs with bounded effort, defers when
busy and reports unreadable evidence instead of deleting it. Managed retention
does not delete checkpoints you wrote to separate destinations.

Automatic checkpoints, scheduled or taken before a change, share three places:
the newest, the first one of the latest week, and the first one of the latest
month before that week.

- Weeks start on Monday in UTC, and each belongs to the month it starts in.
- A checkpoint that starts a new week replaces an older one only once a newer
  checkpoint exists. Until there are older ones, recent ones take those places.
- After an update changes the storage format, older-format checkpoints give up
  the places of the week and the month. The newest of them stays for seven days
  as the way back from a faulty conversion. Restoring it needs the Daecore
  version that made it.
- The checkpoint taken before the newest import stays for seven days beside
  these three, so that the import can be undone.
- An unreadable old checkpoint is kept and shown without blocking a valid new
  one. An unsafe backup folder, missing key storage or an incomplete inventory
  still blocks a new one.

Recovery health counts only kept, compatible automatic checkpoints whose
recorded verification matches. Doctor verifies recovery contents independently,
because metadata alone does not prove recovery. Manual checkpoints stay
available by their paths, but do not count toward this coverage.

## A restore begins with a proved plan

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diagrams/restore-dark.svg">
  <img src="../../assets/diagrams/restore-light.svg" alt="Restoring a checkpoint: a preview verifies it without changing anything; after approval, which is rechecked, the saved state is replaced under maintenance, the index is rebuilt and verified, and Daecore reopens with memory and index matching. If any step after approval fails, the restore rolls back." width="914">
</picture>

Preview a trusted checkpoint first with
`daecore memory restore CHECKPOINT_DIR --dry-run`. The
[restore planner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/backup/checkpoint/restore.py)
verifies the checkpoint and binds the proposed replacement to the destination's
current state without replacing saved content or starting a daemon (though
verification uses scratch storage and database coordination files).

Approval applies to that exact resolved plan. Before changing anything,
restore rechecks the checkpoint digest, live installation and erasure evidence;
any change invalidates the plan. Damaged database contents are disclosed as the
reason for replacement, whereas missing key custody, identity or required
erasure evidence can block the restore from running.

## Replacement stays closed until verification

Applying the approved plan enters offline maintenance and saves rollback
material first. Restore prepares the incoming files separately, records the
cutover, installs the checkpointed state, verifies it, applies retained erasure
evidence and rebuilds the retrieval index without changing workspace
configuration.

If sources, models or registered workspaces are unavailable for the required
rebuild, restore fails as incomplete rather than reopening with a mismatched
index. An empty checkpoint can legitimately restore no saved memory, which the
plan and receipt state explicitly. See [restoring a backup](../backup.md#restore-a-backup)
for the step-by-step commands.

## Failure returns to the previous state or stays blocked

A failure during replacement, verification or the required index rebuild rolls
back saved state and the index together. If rollback also fails, the recovery
snapshot stays in place, the maintenance barrier stays closed and the error
names the recovery action.

- A disconnected client, killed process or visible file never proves restore
  completed: durable operation evidence decides what the next attempt may do.
- Reopening can fail after verified replacement, so an error does not always
  mean the previous data is still installed.
- Replaced damaged databases can be preserved under `recovery/damaged-<id>/`.
  Failure to preserve them triggers rollback rather than silent loss. These
  copies remain for inspection or manual deletion; a later
  [forget operation](../erasure.md) does not erase them, checkpoint directories
  or retained query logs.

## Erasure survives supported recovery

Restore consults the live erasure record before republishing saved memories and
refuses missing or rolled-back evidence when a store's recorded floor requires
it. If damaged state cannot disclose every earlier erasure, approval discloses
that limit. See
[retained-copy boundaries](../privacy-and-security.md#erasure-and-retained-copies)
for the difference between enforcing known erasures and physical sanitization.

## Where Daecore's folder is recorded

Every Daecore process, including the helper that the relay runs, resolves
Daecore's folder through one
[location owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/relay_support/home_location.py),
in order:

1. `DAECORE_HOME`, when set (intended for tests, development or a one-off
   `daecore setup` into a chosen folder).
2. `home.json` in a per-user control directory outside every Daecore folder
   (`%LOCALAPPDATA%\DaecoreControl\control` on Windows).
3. `~/.daecore`.

Each lookup reads the record again, so running processes follow a move. Setup
records the chosen folder in `home.json`, so `DAECORE_HOME` need not stay set,
and `daecore status` warns if the variable disagrees with the record. A corrupt
or untrusted `home.json` refuses every command rather than falling back to
`~/.daecore` and creating a second empty installation; the refusal directs you
to run `daecore setup` once with `DAECORE_HOME` pointing at your folder.

Because agent apps start the relay from beside Daecore's private Python outside
Daecore's folder, moving the folder changes no host configuration.
`daecore relocate` renames when possible and otherwise copies and verifies,
then records the new location as its commit point: an interruption before that
record keeps the old folder, and one afterward finishes the move. The old
folder is removed once nothing uses it, while `daecore status` and Doctor
report anything still pointing at it.

## Moving memories between devices

`daecore memory export [FOLDER]` reads the store in one transaction and stages
the selected records, events and corrections under the exporting device's key.
After you review exact counts and approve, the writer encrypts the file in the
destination folder, checks for erasures made meanwhile and publishes
without overwriting an existing file before displaying the six-word code.

- **What transfers:** saved memories keep their identities, history, repeat
  saves and adoption authorship. The encrypted manifest describes each named
  project's ID and label, while document access stays scoped to the receiving
  device's registered folders. Agent memory converts to saved memory with its
  references converted, keeping a project when every contributing note belonged
  to that project.
- **What stays local:** recall returns, agent connections and each device's
  forget ledger stay local. An export made before a forget can still contain
  the forgotten memory, and an intentional later save of the same words starts
  a new incarnation.
- **Corrections and undos:** corrections carry their participants, effects and
  any recorded undo. Independent matching undos on both devices agree even when
  audit details differ; an incompatible restored state refuses publication.
  A memory that an undo removed here stays out when the other device still
  holds it, unless memories there rely on it, which refuses the file.

## Recovering after a process dies

The [maintenance coordinator](https://github.com/tuan-hg/daecore/blob/main/src/daecore/daemon/fence.py)
separates operation identity and progress from whether a process still holds a
lock. Automatic recovery checks for a live owner and validates durable
evidence, then lets the owning operation continue or roll back (including
automatically carrying on if the service exits cleanly mid-pause). Ambiguous,
incompatible or invalid evidence leaves the installation blocked with an action
rather than letting generic lock deletion reopen partially replaced data.

Temporary operation files live in
[leased work areas](https://github.com/tuan-hg/daecore/blob/main/src/daecore/operation_files/work_area.py).
The owning operation decides when a dependency ends, and bounded restartable
cleanup runs only inside that area without assuming a dead process's recovery
evidence expired. `daecore status -v` names retained files needing attention,
and `daecore status --json -v` lists what was checked; treat those reports as
diagnostic guidance, not permission to delete files manually.

On Windows another program, such as a virus scanner, can block a step on a file
it has open, and always blocks renaming the folder around that file. Daecore
then [tries again](https://github.com/tuan-hg/daecore/blob/main/src/daecore/file_replace.py)
for half a second. It tries for five seconds where a failure costs more: putting
a finished backup, a new index, an update's recovery copy or a copied home in
place, and putting stored data back in a restore or an undo. Each try repeats
the step's own checks, and a name that is already taken is an error at once.

## Related pages

- [Architecture overview](README.md): the running processes and shared owners.
- [Storage internals](https://github.com/tuan-hg/daecore/blob/main/docs/development/storage-internals.md): databases, index
  publication, cleanup and import, for contributors.
- [How memory works](memory.md): saves, corrections, recall returns and review queues.
- [Moving to another device](../moving.md): step-by-step export, import and relocation.
- [Backing up and restoring memory](../backup.md): the commands, step by step.
- [Troubleshooting](../troubleshooting.md#restoring-from-a-checkpoint): a refused backup and maintenance recovery commands.
