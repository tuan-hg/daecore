# Storage and recovery

Daecore separates saved state from the structures used to search it. Saved
memory must survive an index rebuild. An index can be replaced, but only after
its replacement has been checked. Recovery coordinates both so you do not read
restored memory through an unrelated index. This page follows those boundaries,
then traces a checkpoint restore through verification, replacement and failure.
For commands and approval prompts, use [checkpoint troubleshooting](../troubleshooting.md#restoring-from-a-checkpoint)
and the [approval reference](../reference/approvals.md).

**On this page:** [Data and keys](#which-files-own-the-data) · [Checkpoints](#what-a-checkpoint-includes) · [Restore](#a-restore-begins-with-a-proved-plan) · [Transfer](#transfer-is-a-different-operation)

## Which files own the data

The [memory location owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/memory/canonical/location.py)
places saved memory in one installation-wide encrypted store. A workspace root
records where documents come from; it does not select a separate memory database.
The encrypted metadata store holds installation records used by integrity and
recovery checks. Neither is interchangeable with the retrieval index. Rebuilding
search does not reconstruct lost memory from your original documents.

The retrieval index contains passages, document structure, filtering data and
search representations derived from admitted sources and memory. Settings,
workspace registration, model files and operation journals have their own
owners. A recovery operation names the files it replaces instead of treating
the home directory as an undifferentiated backup. The
[privacy page](../privacy-and-security.md#stored-data-and-keys) explains which
surfaces remain readable as ordinary files.

## Keys have one owner

The [key-material interface](https://github.com/tuan-hg/daecore/blob/main/src/daecore/security/key_material/__init__.py)
owns selecting a provider, resolving an existing master key, proving it against
encrypted data, and deriving keys for separate uses. Memory, indexes,
checkpoints, transfer staging and query telemetry use distinct derivations.
Callers request the key for their purpose; they do not independently choose a
provider or invent replacement material when opening a database fails.

A new home selects an available supported provider and records the choice.
Windows tries its OS-protected storage before the OS keychain; macOS and Linux
use the OS keychain. Later starts use the recorded provider. An unavailable
provider causes a refusal, not a silent switch to another key. A caller needs
permission to initialize key storage before creating a key, and existing
encrypted artifacts prevent minting over data. An inconclusive artifact check
is treated conservatively.

## Opening an encrypted database

The [database boundary](https://github.com/tuan-hg/daecore/blob/main/src/daecore/storage/database/encrypted.py)
uses SQLCipher, sets the key before accessing encrypted pages, and verifies it
with an actual page read. A successful connection object alone is not evidence
that a key works. Missing storage support, a wrong key or unreadable encrypted
pages surface as errors. There is no plaintext serving fallback. Saved-memory
writers validate the existing database format before changing journal settings.

Active access also checks the filesystem conditions required by the store.
Recovery reads have a separate mode that does not create a missing database.
A frozen snapshot reader additionally refuses an outstanding nonempty write-ahead
log rather than ignoring it. Read deadlines bound database waiting and query
work, but do not preempt every filesystem or key-provider call. These distinctions
matter when a diagnostic is slow: contention is not proof of corruption.

Maintenance writers explicitly request a connection deadline, zero lock waiting
and no automatic checkpoint. Ordinary writers keep their normal settings. A
read-only handle outlives each maintenance writer to avoid an implicit final-close
checkpoint escaping its work budget.

## Reusable database space

Shared payload catalogs and the admission decision cache use incremental vacuum
where their existing layout supports it. The same budgeting rule retains 16–64 MiB
of reusable pages for ordinary churn; measured volume free space below 512 MiB
reduces that allowance to 1 MiB. A vacuum statement covers at most 256 pages, and
a quantum covers at most 4,096. Catalog deletion also limits payload bytes per
transaction and returns the writer slot after one payload batch per catalog.
Each root keeps a small progress file for reference and withdrawal queues;
deferred entries cannot permanently hide later work, including after restart.
These positions are inspection hints, and disappear with the retired root.
The existing five-minute maintenance pass resumes unfinished work;
daily and space-pressure cleanup use the same owners.

Cleanup waits for active readers, writers and recovery ownership. Checkpointing
is a write operation: maintenance inspects outstanding work before attempting it,
and defers an observed write-log backlog above 64 MiB to the normal writer. A
short-lived cancellation guard interrupts native checkpoint work at its deadline,
including when another writer grows the log after that observation; the guard
joins before the connection is reused or closed. An interrupted checkpoint keeps
none of its progress, so its deadline is the owner's whole remaining budget, and
page reclamation stops halfway through that budget to leave time for its closing
checkpoint. A single deletable payload
above 32 MiB also remains retained with a reason; shared bodies do not block
reference release. These limits bound automatic work, not operating-system
synchronization latency; they do not promise every
database will shrink while idle. Neither condition grants deletion authority.

Background observations record page size/count, reusable free pages, vacuum mode
and separate main/WAL/SHM file sizes through the existing resource cache. Status
only reads that saved evidence. Internal reusable bytes are not disk
space returned to the volume. Observation opens no immutable checkpoints and
performs no checkpoint, schema conversion or compaction. Saved-memory, assurance
and erasure databases retain their free pages for reuse; automatic upkeep does
not rewrite their populated files. Unsupported layouts remain explicit.

## Durability and concurrent readers

Saved-memory writers request full database synchronization; the rebuildable
index uses the less expensive normal setting. Both use write-ahead logging.
Transactions keep related row changes together, while readers can retain a
consistent earlier view. This is a deliberate durability distinction between
data you cannot recover by re-indexing and data you can derive again. It still
depends on the filesystem and storage device honoring the required operations.

Copying a live database's main file is insufficient because recent commits may
be in its write-ahead log. The [encrypted snapshot primitive](https://github.com/tuan-hg/daecore/blob/main/src/daecore/storage/encrypted_snapshot.py)
pins a read transaction, copies through the database backup API, and checks the
destination's integrity and logical contents before publication. The encrypted
bytes can differ between copies; equality is checked through the database's
contents as well as the integrity of the resulting encrypted file.

## Selecting the searchable index

A logical index path resolves through a small pointer to the file currently
served. Full builds prepare another file while the existing one remains usable.
Per-file updates can modify the selected index transactionally; the selected
file is not universally immutable. The [pointer owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/storage/index/pointer.py)
and [publication owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/storage/index/generations.py)
keep choosing a file separate from building its contents.

Before pointer-based operation has first been activated, an absent pointer can
resolve to the logical base file. Activation records that this fallback is no
longer permitted. Afterward, a missing, malformed or dangling pointer refuses
serving instead of silently opening a stale base file. Unsupported pointer
formats also refuse. This makes an interrupted first publication visible rather
than disguising it as a successful search against older data.

## The index publication boundary

Publication verifies the candidate, rejects plaintext, writes the activation
record, then durably replaces the pointer and reads it back. The replacement
attempt is a consequential boundary: an error afterward does not establish
that the old pointer is still installed. The exception records that the new
file may already be referenced, so cleanup must preserve it. A failed pointer
readback is reported even if the replacement actually reached disk.

Rejected candidates are moved as owned diagnostic file families, with progress
recorded before the move. Quarantine protects registered payload roots without
opening the failed database, because even a read-only database open can change
journal coordination files. Interrupted moves resume by physical file identity;
they never dispose of a newly reused source name as a fallback.

Only current index and payload verification followed by successful pointer
readback records a replacement for diagnostic expiry. Seven calendar days later,
maintenance can remove the failed family under the same reader and ownership
checks used for ordinary generations. Sidecars are removed before the database;
a blocked member leaves the rest retryable. Compact failure records survive.
Detected clock anomalies extend the deadline; calendar time across restarts is
trusted. Status observes this evidence without modifying it or reopening an
index. Missing proof and older filename-only artifacts stay protected.

The previous index is retained for readers and rollback within the supported
publication path. Cleanup keeps the selected file and a bounded retained set;
files still held open can wait for a later cleanup pass. This is operational
retention, not a user backup. You should not choose a numbered index file by
inspection and edit the pointer to it. A verified rebuild or the owning recovery
operation must establish which state is safe to serve.

## Shared payloads and cleanup

Index metadata can refer to encrypted text and other immutable payloads in a
[shared catalog](https://github.com/tuan-hg/daecore/blob/main/src/daecore/storage/index/shared_objects.py).
The catalog commits payload bytes with their protective references before an
index may publish a reference to them. Failed index work can therefore leave
extra retained objects, but must not leave a published reference to an object
that was never durably stored. Live readers hold leases on the roots they use.

Collection depends on retiring those roots and proving that references are no
longer needed. Age alone is insufficient. Catalog operations use bounded
batches, and cleanup can report deferred work rather than blocking successful
publication. Removing old-looking files manually bypasses this relationship
between reader lifetime, descriptor files and retained payloads. The
[limitations page](../limitations.md#recovery-and-transfer) describes the recovery
boundary rather than offering filesystem cleanup shortcuts.

## Runtime and update recovery artifacts

An update can restore its predecessor while service is still paused. Once
verification reopens service, recovery preserves subsequent accepted writes;
cleanup or restart failures cannot replay the earlier snapshot over them.

Verified forward completion and verified restoration both release their large
pre-update copies. Cleanup retries a blocked removal independently of the small
diagnostic receipt, and retains the five newest terminal receipts. Unknown
files in a receipt directory stay with their owner and do not prevent release
of a separately owned, verified recovery copy.

New managed environments enroll in a process-use protocol before their first
installer or application child runs. A startup hook holds the environment
through process exit, and Daecore passes protection across child creation.
Enrollment binds the gate to a durable private control area outside the home;
different launcher environments cannot split that ownership. Startup securely
recreates missing gate storage. Its key combines enrollment with the directory's
observed identity: moving a directory preserves the gate, while copying it
creates an independent gate without changing the sealed payload.
Retirement takes exclusive access through the same mechanism, rechecks runtime
selection and unfinished recovery, and moves only the recorded directory
identity into owned disposal work. An update tries to retire its predecessor
at once, but the old daemon is usually still exiting then. The five-minute
maintenance pass retries, so the old environment goes within minutes of its
last process ending; another update is not required. While a retirement waits,
its work record names what still holds each environment, and status shows it.
If the selection changes before the retry, the next pass plans the retirement
again. Existing environments without that protocol remain retained for local
review rather than being retroactively declared unused.

Structural completeness is separate from fallback eligibility. Ordinary
fallback requires a recorded verified activation; a newer staged or failed
candidate cannot win because of its directory timestamp. Status discloses
retained environments whose process ownership cannot be established.

## Serving models and optional download copies

Serving bundles own independent files whose bytes are verified against the
registered model manifest. Pool copies are optional repair and preparation
input. Maintenance can remove a redundant pool copy after verifying complete,
independent serving bytes and a declared pinned download source. It does not
check that source over the network during cleanup: later repair may require a
download, and an unavailable source makes repair fail visibly.

Preparation holds a shared pool lease before creating its destination; eviction
requires exclusive access. An interrupted preparation keeps its staging and
repair input until it resumes or the existing staging owner releases it.
Unknown ownership, absent repair-source metadata and unverified serving files
retain the affected copies with a reason. Other installations continue to
protect their bundles through their model leases. An environment outside the
managed runtime folder, such as a development checkout, protects its bundles
only while it keeps loading models: each load renews its lease at most once a
day, and a lease without a renewal for the seven-day grace period lapses. The
selected and rollback runtimes never lapse. A lapsed environment that loads
again prepares, and if necessary downloads, its models anew.

Verified retirement of an enrolled runtime releases its exact model lease
without waiting for an absence timer. A failed release keeps the runtime's
disposal job for retry. Unclaimed bundles, abandoned staging and unannounced
external-runtime absence retain their existing grace period.

Cleanup totals describe addressed logical bytes. Unlinking a pool name that
still shares an inode with another file does not free that allocation; use
the resource inventory for measured physical footprint.

## What a checkpoint includes

An explicit `daecore memory backup CHECKPOINT_DIR` creates an authenticated,
installation-bound checkpoint. Its manifest inventories the included encrypted
memory stores, encrypted metadata, key envelopes and home identity. Even an
intentionally empty checkpoint requires initialized key custody: restoring it
is a meaningful replacement of saved state, not a special unauthenticated case.
The [command owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/cli/commands/memory/backup.py)
renders the same typed result as human text or JSON.

Derived indexes, model bundles, query telemetry archives, original source files
and host configuration are excluded. A checkpoint consequently cannot recreate
an arbitrary machine or make its source documents available elsewhere. Index
reconstruction uses the destination installation's registered workspaces and
available model assets. Preserve those external dependencies separately when
planning recovery; a verified memory checkpoint proves only the inventory it
actually contains.

## Capturing and checking a checkpoint

The [checkpoint engine](https://github.com/tuan-hg/daecore/blob/main/src/daecore/backup/checkpoint/engine.py)
pins the participating database snapshots under coordinated access, then copies
them into private working storage. Ordinary database writers can continue after
the required views have been pinned. Key-envelope and identity bytes are checked
against the captured inventory. The completed copy receives its own verification
before its directory becomes a published checkpoint; building the directory is
not itself the success condition.

The [verifier](https://github.com/tuan-hg/daecore/blob/main/src/daecore/backup/checkpoint/verify.py)
checks the manifest's authentication, declared file set, sizes, digests,
installation identity, database formats and contents. Extra or missing files
refuse verification; symbolic links are not accepted as checkpoint members.
Manifest and envelope reads are bounded. An unavailable scratch area is reported
as a verification failure, not evidence that the checkpoint's contents were
successfully inspected or that the checkpoint must be corrupt.

## Publication and retention are separate

Checkpoint creation requires an unoccupied destination and rechecks it before
renaming the verified directory into place. It does not intentionally merge into
or overwrite another checkpoint. The engine then records creation and
verification in its recovery evidence. Interruption between directory publication
and that record can leave a visible artifact without a completed success record.
A folder's presence is therefore weaker evidence than the command's verified
receipt and subsequent integrity checks.

Explicit, scheduled and pre-change checkpoints use the same engine but have
different retention decisions. Managed cleanup authenticates the artifacts it
considers and applies the [checkpoint retention policy](https://github.com/tuan-hg/daecore/blob/main/src/daecore/backup/checkpoint/contracts.py).
Its inventory and cleanup effort are bounded. Busy state can defer cleanup;
unreadable evidence is reported instead of authorizing deletion. A managed
retention limit should not be read as a promise to delete every checkpoint you
created at a separate destination.

## A restore begins with a proved plan

Consider a damaged memory database for an installation whose identity, key and
erasure evidence remain usable. You select a trusted checkpoint and preview it
with `daecore memory restore CHECKPOINT_DIR --dry-run`. The
[restore planner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/backup/checkpoint/restore.py)
verifies the checkpoint and binds the proposed replacement to the destination's
current state. Preview does not replace saved content or start a daemon, though
verification uses scratch storage and database coordination files.

Approval applies to that resolved replacement, not any later bytes found at the
same path. Before changing state, restore rechecks the checkpoint digest, live
installation, and erasure evidence. A changed checkpoint or destination invalidates
the plan. Damage to a database's contents can be disclosed as the reason for
replacement; inability to prove key custody, identity or required erasure evidence
is a different failure and can prevent the operation from proceeding.

## Replacement stays closed until verification

Applying the approved plan enters offline maintenance and saves rollback
material before replacement. Restore prepares the incoming files separately,
records the cutover, installs the checkpointed state, verifies it, and applies
retained erasure evidence. It then rebuilds the required retrieval index without
rewriting workspace configuration. Restored memory must not become available
through an index that still describes the replaced state.

The required rebuild can fail because its sources, models or registered
workspaces are unavailable. Restore treats that as an incomplete operation, not
a successful memory replacement with an optional search repair. When required,
the index must finish publication before reopening. An empty checkpoint can
legitimately restore no saved memory; the plan and receipt make that outcome
explicit. The [recovery guide](../troubleshooting.md#restoring-from-a-checkpoint)
is the place to follow the executable procedure.

## Failure returns to the previous state or stays blocked

A failure during replacement or its guarded verification triggers rollback of
the saved state and index together. If rollback also fails, the recovery
snapshot remains and the error names the required recovery action. The maintenance barrier stays closed
when a safe result cannot be established.

A client disconnect, interrupted
process or visible replacement file is not proof that restore finished; durable
operation evidence determines what the next attempt may do. Reopening can also
fail after the replacement was verified, so an error does not always mean the
previous data is still installed.

When damaged databases were replaced, restore can preserve their exact prior
bytes under `recovery/damaged-<id>/`. Failure to preserve them correctly causes
rollback rather than silent loss. These copies are separate from the temporary
rollback material and remain for inspection or deletion. They may still contain
old content. A later [forget operation](../erasure.md) does not erase these
files, checkpoint directories or retained query logs.

## Erasure survives supported recovery

Restore consults the live erasure record before republishing saved memories and
refuses missing or rolled-back evidence when a store's recorded floor requires
it. If damaged state cannot disclose every earlier erasure, the approval path
reports that limitation. This preserves the distinction between enforcing a
known deletion and claiming every historical copy has vanished. See
[retained-copy boundaries](../privacy-and-security.md#erasure-and-retained-copies)
before treating a backup, recovery copy or software purge as physical-media
sanitization.

## Transfer is a different operation

`daecore memory send` and `daecore memory receive` use an authenticated direct
connection and approval on both ends, with an empty destination required for
publication. The source takes a read-only snapshot into encrypted staging; it
does not delete its memories. Existing owned memories retain their identity and
history. Imported agent memories become ordinary saved memories on the new
installation, with references converted consistently rather than copying the
old machine's source grants and watchers.

The authenticated transfer also carries completed permanent-forget and accidental
undo decisions, including retained older forget markers. The receiving device
must keep those saved instances absent when it later receives an old copy.
This is not continuous synchronization. An intentional later save of identical
wording remains a separate instance. Agreeing cancellations from two devices
retain both audit facts; contradictory restoration instructions refuse instead
of choosing a winner by the devices' clocks.

Repeat-save and adoption events travel as authored history, without transferring
usage or attention credit. Their history can show later intentional work that
must prevent accidental undo. Older undo records are not automatically deleted
on upgrade; cleanup first needs the current dependency checks.

The [transfer receiver](https://github.com/tuan-hg/daecore/blob/main/src/daecore/transfer/receiver.py)
binds the request, certificate and manifest, checks bounded frames and payloads,
and stages received data encrypted. Resource limits and insufficient disk space
can refuse the request. Partial reception does not make records visible. The
source has one hour from the request's creation to connect. A connection that
starts in time runs to the end, and one that drops after the hour starts over
with a new request. After complete reception, publication and recovery have
their own lifetime. This protocol is not a reusable offline export file, a
document transfer or a whole-installation backup.

## Transfer publication has its own commit evidence

The [publication owner](https://github.com/tuan-hg/daecore/blob/main/src/daecore/transfer/publish.py)
rechecks destination emptiness and validates the staged members inside offline
maintenance. It retains rollback material, applies destination erasure rules,
publishes records, rebuilds the index, and asks a fresh process to verify the
expected identities. Only then does it seal the publication receipt. Failure
before accepting new exclusion decisions can roll back; failed rollback leaves
recovery work. Once new forget or cancellation decisions are accepted, recovery
must finish forward and preserve them. It cannot restore an old copy that undoes
the accepted deletion. A failure
reopening maintenance after publication is reported without pretending that no
records were committed.

Restore and transfer check saved dependencies against a captured source snapshot
and publish that same snapshot. A source edit during the operation is picked up
by the next normal refresh; it cannot change the evidence after the safety check.

The encrypted request binds its typed receipt to the exact maintenance operation
and journal. The retired maintenance manifest proves that verification and
reopening completed. Resumed receive commands and background cleanup use that
historical proof; later accepted writes, record holds or index changes do not
invalidate the completed transfer or cause its old contents to be replayed.
Missing or inconsistent completion evidence keeps the staged input protected.

Before releasing the private request key and staging, the transfer owner seals
and reads back the durable typed result, then saves a compact owned job for exact
invitation cleanup. A locked public invitation can therefore be retried after
the large staging input is gone. The existing work collector retries blocked
removal; the receive result includes failures observed when work contexts close.
A proved rollback makes the input available for a new fenced
publication, which rechecks destination emptiness; an empty store by itself is
never permission to replay a recorded publication. Unsupported private request
versions refuse without conversion.

## Recovering after a process dies

The [maintenance coordinator](https://github.com/tuan-hg/daecore/blob/main/src/daecore/daemon/fence.py)
keeps operation identity and progress separate from a process merely holding a
lock. Automatic recovery first checks whether a live owner still exists and
whether the durable evidence is valid. The owning operation supplies the safe
continuation or rollback. Ambiguous, incompatible or invalid evidence leaves the
installation blocked with an action, rather than allowing generic lock deletion
to reopen partially replaced data.

Temporary operation files use [leased work areas](https://github.com/tuan-hg/daecore/blob/main/src/daecore/operation_files/__init__.py).
The operation decides when a retained dependency ends; the collector performs
bounded, restartable removal only within the owned area. It does not infer that
recovery evidence expired because its process disappeared. `daecore status -v`
names retained files that need attention, and `daecore status --json -v` lists
each one with what was checked. These reports guide the next supported action;
they are not permission to remove files named in an error.
