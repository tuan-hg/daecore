# Storage and recovery

Daecore separates saved state from the structures used to search it. Saved
memory must survive an index rebuild, and an index can be replaced only after
its replacement has been checked. Recovery coordinates both so you never read
restored memory through an unrelated index.

This page follows those boundaries, then traces checkpoints, restore, folder
relocation, device transfer and crash recovery. For commands and approval
prompts, see [backing up and restoring memory](../backup.md) and the
[approval reference](../reference/approvals.md).

**On this page:** [Data and keys](#which-files-own-the-data) · [Index selection](#selecting-the-searchable-index) · [Runtime and models](#runtime-and-update-recovery-artifacts) · [Checkpoints](#what-a-checkpoint-includes) · [Restore](#a-restore-begins-with-a-proved-plan) · [Folder location](#where-daecores-folder-is-recorded) · [Moving memories](#moving-memories-between-devices) · [Crash recovery](#recovering-after-a-process-dies)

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

## Opening an encrypted database

The [database boundary](https://github.com/tuan-hg/daecore/blob/main/src/daecore/storage/database/encrypted.py)
uses SQLCipher, sets the key before touching encrypted pages and verifies it
with an actual page read. A connection object alone does not prove a key works:
missing storage support, a wrong key or unreadable pages fail visibly, with no
plaintext fallback.

- **Active writers** check filesystem conditions and validate the existing
  saved-memory format before changing journal settings.
- **Recovery reads** use a separate mode that never creates a missing database.
- **Frozen snapshot readers** refuse a nonempty write-ahead log rather than
  ignoring uncommitted changes.
- **Maintenance writers** request a connection deadline, zero lock waiting and
  no automatic checkpoint, while a read-only handle outlives each maintenance
  writer so closing it cannot trigger an unbounded final checkpoint.

Read deadlines bound database waits and query work, not every filesystem or
key-provider call, so slow diagnostics can reflect contention rather than
corruption.

## Reusable database space

Shared payload catalogs and the saved-memory database shrink automatically,
using incremental vacuum:

- Each of them retains 16–64 MiB of reusable pages for ordinary churn, dropping
  to 1 MiB when volume free space falls below 512 MiB.
- Vacuum runs in bounded steps (at most 256 pages per statement, 4,096 pages
  per quantum). Catalog deletion bounds payload bytes per transaction and yields
  the writer slot after one batch per catalog.
- Each root keeps a small progress file for reference and withdrawal queues so
  deferred entries resume on the five-minute maintenance pass, including after
  restarts. The progress file disappears when its root retires.
- Cleanup waits for active readers, writers and recovery ownership. An observed
  write-log backlog above 64 MiB is deferred to the normal writer; a
  cancellation guard interrupts native checkpoint work at its deadline and
  joins before the connection is reused or closed.
- Because an interrupted checkpoint keeps no progress, page reclamation stops
  halfway through the budget to leave time for the closing checkpoint. A single
  deletable payload above 32 MiB stays retained with a reason; shared bodies do
  not block reference release.

The saved-memory database returns its free pages after each hourly check of code
references.

Assurance and erasure databases keep their free pages for reuse and are never
rewritten automatically. Background observations record page
counts, vacuum mode and main/WAL/SHM sizes in the resource cache that
`daecore status` reads without opening checkpoints or running compaction.

## Durability and concurrent readers

Both saved memory and the retrieval index use write-ahead logging, so related
row changes commit together while concurrent readers keep a consistent view.
Saved-memory writers request full database synchronization; the rebuildable
index uses the lighter normal setting. This distinction is deliberate and still
depends on the filesystem and storage device honoring sync requests.

Copying a live database's main file alone can miss recent commits sitting in
its write-ahead log. The
[encrypted snapshot primitive](https://github.com/tuan-hg/daecore/blob/main/src/daecore/storage/encrypted_snapshot.py)
pins a read transaction, copies through the database backup API and checks both
file integrity and logical contents before publication. Encrypted bytes can
differ between copies, so equivalence is proved on contents and integrity.

## Selecting the searchable index

A logical index path resolves through a small pointer to the file currently
served. Full builds write another file while the served one stays usable;
per-file updates modify the selected index transactionally. The
[pointer owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/storage/index/pointer.py)
and [publication owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/storage/index/generations/publication.py)
keep file selection separate from building contents.

Before pointer-based operation is first activated, an absent pointer can fall
back to the logical base file. Activation records that this fallback is no
longer allowed. Afterward, a missing, malformed, unsupported or dangling
pointer refuses serving instead of silently opening an older file. A pointer
that cannot be read proves nothing about the index, so no index file is removed.
On Windows another program can have it open, and Daecore first tries again for
half a second.

## The index publication boundary

Publication verifies the candidate, rejects plaintext, writes the activation
record, durably replaces the pointer and reads it back.

- **An unfinished index is never served:** a new file never takes the name that
  the pointer gives, even when the file under that name was lost.
- **Pointer replacement is the cutover:** an error afterward does not prove the
  old pointer stayed installed. Cleanup preserves the candidate until a later
  verified publication supersedes it, and a failed readback is reported even if
  the write reached disk.
- **Quarantining rejected candidates:** failed candidates move as owned
  diagnostic file families with progress recorded beforehand, without opening
  the failed database (even a read-only open can touch journal files).
  Interrupted moves resume by physical file identity.
- **Diagnostic expiry:** only a later verified index and payload check followed
  by pointer readback starts the seven-calendar-day expiry clock on a failed
  family. Sidecars are removed before the database; compact failure records
  survive, clock anomalies extend the deadline, and unproved or filename-only
  artifacts stay protected.
- **Operational retention:** the previous index stays while a process still
  reads it, and for a day after the new one takes over. The next daily cleanup
  then removes it, and files still held open wait for a later pass. Nothing
  switches back to it: an update restores from its own copy, and recovery
  finishes the new index. Never edit the pointer by hand.

## Shared payloads and cleanup

Index metadata can reference encrypted text and immutable payloads in a
[shared catalog](https://github.com/tuan-hg/daecore/blob/main/src/daecore/storage/index/shared_objects.py).
The catalog commits payload bytes and their protective references before any
index may publish a reference to them, so failed index work may leave extra
retained objects but never a published dangling reference.

Live readers hold leases on the roots they use. Collection requires retiring
those roots and proving references are no longer needed; age alone is never
enough. Cleanup runs in bounded batches and defers remaining work rather than
blocking publication. See [recovery boundaries](../limitations.md#recovery-and-transfer).

## Runtime and update recovery artifacts

An update can restore its predecessor while service is still paused. Once
verification reopens service, recovery preserves later accepted writes and
cannot replay an older snapshot over them.

- **Interrupted updates:** an update that stops before changing anything is
  closed as undone. If an update stops after its rollback copy, the next
  service start restores the previous version so agent apps do not time out
  waiting, while `daecore update` run by hand finishes the interrupted update
  instead. Until a later update succeeds, `daecore status` reports the newest
  failure and its fix under **Last update**.
- **Pre-update copies and receipts:** verified forward completion and verified
  restoration both release their large pre-update copies. Cleanup retries
  blocked removals independently and keeps the five newest terminal receipts;
  unknown files stay with their owner.
- **Enrolled runtime retirement:** new managed environments enroll in a
  process-use protocol bound to a private control area outside the home. A
  startup hook holds the environment until exit and passes protection to child
  processes; moving the folder keeps the gate while copying creates a separate
  one.
- **Automatic cleanup:** an update tries to retire its predecessor immediately,
  and the five-minute maintenance pass retries while the old daemon exits.
  `daecore status` shows why each old environment is waiting for cleanup. Fallback
  requires a recorded verified activation, never directory timestamps, and
  unenrolled environments stay retained for local review.

## Serving models and optional download copies

Serving bundles own independent files verified against the registered model
manifest. Pool copies are optional repair and preparation input.

- **Redundant pool cleanup:** maintenance may remove a pool copy only after
  verifying complete independent serving files and a declared pinned download
  source. It does not probe the network during cleanup, so later repair can
  require downloading again.
- **Leases:** preparation holds a shared pool lease before creating its
  destination, and eviction requires exclusive access. Interrupted preparation
  keeps its staging until resumed or released. Selected and rollback runtimes
  never lapse; external environments (such as a development checkout) renew
  their lease on model load (at most once a day) and lapse after seven days
  without renewal.
- **Release on retirement:** verified retirement of an enrolled runtime
  releases its model lease immediately rather than waiting for the grace
  period.

Cleanup totals report addressed logical bytes. Because hardlinked files share
disk blocks, unlinking one name may free no space; check the resource inventory
for measured physical footprint.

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

## Adding and verifying saved memories

`daecore memory import FILE` works on a fresh device or one already in use. The
[file reader](https://github.com/tuan-hg/daecore/blob/main/src/daecore/transfer/import_flow.py)
authenticates the final chunk, validates counts and references and stages
members in `work/import-<export_id>/payload/state.enc`. The approval screen
lists the exporting device, export time, memories to add, required and free
space, exact matches already present, memories skipped because their correction
history cannot be separated, memories withheld because this device erased or undid
them and links left out. Exact matches keep their local state and history with one
arrival audit per export file, repeating the same import adds no duplicate
entry, and an interrupted attempt can restart from the original file.

The [publication owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/transfer/publish.py)
rechecks approved decisions, project matches and competing folders under the
offline maintenance fence, showing a new preview if anything changed.

- Before changing the store, Daecore pins a recovery checkpoint, commits
  descriptors, accepted links and memories, and updates search for arriving
  memories and affected citations (or builds a memory-only index on a fresh
  device). A later import of the same file can confirm outstanding links and
  queue their citation updates without republishing memories.
- A fresh process verifies published identities and search state. Before
  sealing, rollback restores the store from the checkpoint and uses a journal
  to undo affected index changes. Publication preserves the device's forget
  ledger.
- With enabled workspaces, restore rebuilds from the same source snapshot used
  for dependency checks, and import can check a recorded correction undo
  against workspace sources while leaving indexed documents in place. Without
  an enabled workspace, restore rebuilds saved memory only when the index is
  absent or memory-only, refusing when it cannot rule out indexed documents.
- After maintenance reopens, import writes a content-free result at
  `imports/<export_id>.json` and releases staging and rollback files. Historical
  proof lets cleanup finish even after later writes; an unresolved rollback or
  missing proof keeps dependencies for recovery.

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
- [How memory works](memory.md): saves, corrections, recall returns and review queues.
- [Moving to another device](../moving.md): step-by-step export, import and relocation.
- [Backing up and restoring memory](../backup.md): the commands, step by step.
- [Troubleshooting](../troubleshooting.md#restoring-from-a-checkpoint): a refused backup and maintenance recovery commands.
