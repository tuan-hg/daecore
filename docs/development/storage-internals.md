# Storage internals

This page describes how Daecore opens its databases, switches between search
indexes, cleans up and imports memories, for people who change that code.
[Storage and recovery](../architecture/storage.md) covers what a user relies on.

**On this page:** [Database](#opening-an-encrypted-database) · [Free space](#reusable-database-space) · [Disk figures](#what-the-disk-figures-count) · [Durability](#durability-and-concurrent-readers) · [Index selection](#selecting-the-searchable-index) · [Index publication](#the-index-publication-boundary) · [Payloads](#shared-payloads-and-cleanup) · [Runtimes](#runtime-and-update-recovery-artifacts) · [Models](#serving-models-and-optional-download-copies) · [Import](#adding-and-verifying-saved-memories)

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

## What the disk figures count

On a large installation the service measures disk use in short background runs. Until
the first one finishes, `daecore status` shows the bytes found so far; later it shows
the last complete total and its date.

- **Outside Daecore's folder:** the total includes the per-user folder that holds
  Daecore's own Python (`%LOCALAPPDATA%\Daecore` on Windows). A finished update removes
  Python versions that no runtime, configured agent app or running program uses.
- **Package cache:** runtimes are installed from the `runtime` folder's cache and share
  files with it. Routine cleanup removes Daecore's own builds from it and clears it once
  packages no runtime uses pass 2 GiB; the next update then downloads its packages
  again. A `UV_CACHE_DIR` you set is used instead and never cleaned.
- **Left-out package files:** runtimes leave out files Daecore never loads, such as the
  NVIDIA libraries for image models. If a model cannot run on the device, setup and
  updates put them back and check again.
- **Shared files:** a file with several names (hardlinks) counts once.
  `daecore status --json` adds the allocated space and what is shared with names outside
  the measured folders. Removing one name may free nothing, so these figures are not
  cleanup savings.
- **Free database pages:** `daecore status --json -v` lists dated page counts and the
  main, WAL and SHM sizes of each database.

A shortage check covers one stage, not a whole update. A model download needs room for
the download and the published files together, and an unknown size or unreadable free
space refuses it. A backup needs room for a temporary database copy and its manifest.
A passed check reserves nothing against other programs.

A failed index file stays for seven calendar days after a replacement is verified and in
use. The deadline survives restarts, and a detected clock jump extends it. Files with no
ownership record need review, and damaged saved-memory databases never expire this way.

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
blocking publication. Between two batches it leaves time for a waiting save.
See [recovery boundaries](../limitations.md#recovery-and-transfer).

An update's rollback copy is the index file byte for byte. It shares the root
of its original, and nothing that the root protects is released while the copy
exists. A copy that becomes a new index gets a root of its own, so either index
can be removed without the other. If another process keeps the write log in
use, Daecore copies the index page by page instead, which takes longer.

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
