"""Retention, relocation and bounded cleanup of shared retrieval payloads."""
from __future__ import annotations

import re
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe
from daecore.storage.index import pointer
from daecore.storage.index.shared_objects import CollectionDeferred, SharedObjects, catalog_witness

_ROOT_WINDOW = 8


def _collection_deferred(exc: BaseException) -> bool:
    from daecore._exclusive_lock import LockHeldError
    from daecore.storage.database import is_database_interruption

    return isinstance(exc, (TimeoutError, LockHeldError, CollectionDeferred)) or is_database_interruption(exc)


@contextmanager
def protect_index_removal(base: Path, descriptor: Path):
    """Exclude actual descriptor users while its file family is removed.

    Snapshot paths keep their own root references. Removing one registered
    filename never retires those other roots or their shared payloads.
    """
    from contextlib import ExitStack

    from daecore.storage.index.key import key_for_open

    with ExitStack() as held:
        key = None
        for path in pointer.catalog_paths(base):
            if key is None:
                key = key_for_open(logical_base=base, resolved_path=base)
            catalog = held.enter_context(SharedObjects(path, key))
            for identity in catalog.roots_protecting(descriptor):
                held.enter_context(catalog.root(identity, exclusive=True))
        yield


def remove_empty_catalog(path: Path, key: bytes, *, deadline: float | None = None,
                         expected_identity: str | None = None) -> bool:
    """Remove an empty catalog only after every open handle has drained.

    The lifetime control survives until database deletion finishes, including
    after a process dies midway. New catalogs always use a fresh directory.
    """
    from contextlib import closing

    from daecore._exclusive_lock import LockHeldError, acquire_lease
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.index.errors import SchemaMismatchError

    directory = path.with_name(path.name + '.roots')
    control = directory / 'catalog.lock'
    if file_probe.path_is_symlink(directory) or file_probe.path_is_symlink(control):
        raise SchemaMismatchError('Shared retrieval catalog ownership is unsafe.')
    if not file_probe.path_exists(control) and not any(file_probe.path_exists(Path(str(path) + suffix)) for suffix in ('', '-wal', '-shm')):
        # Only an empty directory can survive the final unlink/rmdir boundary.
        # rmdir is atomic and refuses anything another writer has placed here.
        directory.rmdir()
        return True
    try:
        with acquire_lease(control, exclusive=True, create=False) as held:
            if held.read() != catalog_witness(path):
                raise SchemaMismatchError('Shared retrieval catalog ownership differs from its location.')
            if file_probe.path_exists(path):
                with closing(open_encrypted_db(path, key, mode='recovery-ro', deadline=deadline)) as conn:
                    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    if tables:
                        if not {'roots', 'objects', 'root_files'} <= tables:
                            raise SchemaMismatchError('Unrecognized shared catalog cannot be collected.')
                        if expected_identity is not None:
                            found = conn.execute('SELECT identity FROM catalog_identity WHERE id=1').fetchone()
                            if found is None or found[0] != expected_identity:
                                raise SchemaMismatchError('The reserved shared catalog changed identity.')
                        if any(conn.execute(f'SELECT 1 FROM {name} LIMIT 1').fetchone()
                               for name in ('roots', 'objects', 'root_files')):
                            return False
            # A root witness is evidence of interrupted ownership work. Its
            # regular reconciliation must finish before the container goes.
            if any(entry.name != 'catalog.lock' for entry in directory.iterdir()):
                return False
            for suffix in ('-wal', '-shm', ''):
                Path(str(path) + suffix).unlink(missing_ok=True)
        control.unlink()
        directory.rmdir()
        return True
    except LockHeldError:
        return False


@contextmanager
def protect_index_move(source: Path, target: Path):
    """Keep a renamed descriptor's root before the old pathname disappears."""
    from contextlib import ExitStack

    from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable, open_encrypted_db
    from daecore.storage.index.connections import open_db_readonly
    from daecore.storage.index.key import key_for_open

    with ExitStack() as lifetime:
        restore_locator = None
        if file_probe.path_is_file(source):
            key = key_for_open(logical_base=source, resolved_path=source)
            try:
                connection = open_db_readonly(source, encryption_key=key, allow_wal=True, metadata_only=True)
                try:
                    table = connection.execute("SELECT 1 FROM sqlite_master WHERE name='shared_payloads'").fetchone()
                    binding = connection.execute('SELECT catalog,catalog_identity,root FROM shared_payloads WHERE id=1').fetchone() if table else None
                finally:
                    connection.close()
            except (EncryptedDbUnavailable, *DB_ERRORS):
                # A damaged descriptor still needs its roots protected during
                # a move. Registered owners protect the new filename without
                # trusting the damaged header or its payload-binding table.
                for catalog_path in pointer.catalog_paths(source):
                    if not file_probe.path_is_file(catalog_path):
                        continue
                    catalog = lifetime.enter_context(SharedObjects(catalog_path, key))
                    for identity in catalog.roots_protecting(source):
                        root = lifetime.enter_context(catalog.root(identity))
                        root.protect_file(target)
                binding = None
            if binding is not None:
                catalog = lifetime.enter_context(SharedObjects(source.parent / binding[0], key))
                if catalog.identity != binding[1]:
                    from daecore.storage.index.errors import SchemaMismatchError

                    raise SchemaMismatchError('Moved index refers to a different shared retrieval catalog.')
                root = lifetime.enter_context(catalog.root(binding[2]))
                root.protect_file(target)
                from daecore.storage.index.shared_objects import path_locator

                new_locator = path_locator(catalog.path, target.parent)
                if new_locator != binding[0]:
                    # The unserved descriptor is prepared for its final
                    # directory while its root remains leased. No payload is
                    # copied and the old locator is restored if the move fails.
                    connection = open_encrypted_db(source, key, durability='full')
                    try:
                        connection.execute('UPDATE shared_payloads SET catalog=? WHERE id=1', (new_locator,))
                        connection.commit()
                        connection.execute('PRAGMA wal_checkpoint(TRUNCATE)')
                    finally:
                        connection.close()
                    restore_locator = binding[0]
        try:
            yield
        finally:
            if restore_locator is not None and file_probe.path_exists(source):
                connection = open_encrypted_db(source, key, durability='full')
                try:
                    connection.execute('UPDATE shared_payloads SET catalog=? WHERE id=1', (restore_locator,))
                    connection.commit()
                finally:
                    connection.close()


def sweep_retained_root(root, descriptors: list[Path], key: bytes, *, deadline: float | None = None) -> RootCollection:
    """Release one small batch, while readers and writers are excluded.

    Settle the descriptor WAL before clearing catalog work: a power loss must
    not undo metadata after reclamation. Catalog changes precede withdrawal
    acknowledgements, making every interruption safe to retry.
    """
    from contextlib import ExitStack

    from daecore._exclusive_lock import LockHeldError
    from daecore.sqlite_space import settle_wal
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.index.payloads import BATCH_ROWS, unreferenced_payloads

    if not descriptors:
        raise ValueError('retained-root settlement requires a registered descriptor')
    removed = checked = 0
    failed_path = descriptors[0]
    failures, deferrals = [], []

    def record_failure(path, exc):
        (deferrals if _collection_deferred(exc) else failures).append((path, str(exc)))

    def close_descriptor(path, connection):
        try:
            connection.close()
        except Exception as exc:  # noqa: BLE001 - teardown failures join the outcome without replacing committed facts
            record_failure(path, exc)

    try:
        with ExitStack() as lifetime:
            def open_descriptor(path, mode):
                connection = open_encrypted_db(path, key, mode=mode, durability='full', deadline=deadline)
                lifetime.callback(close_descriptor, path, connection)
                return connection

            connections = []
            withdrawn = {}
            after = root.collection_after()
            for path in descriptors:
                failed_path = path
                # A read-only handle outlives the writer, preventing an implicit
                # unbudgeted checkpoint when the maintenance connection closes.
                open_descriptor(path, 'recovery-ro')
                conn = open_descriptor(path, 'active')
                conn.execute('PRAGMA busy_timeout=0')
                if reason := settle_wal(conn, int(conn.execute('PRAGMA page_size').fetchone()[0]), deadline=deadline):
                    raise LockHeldError(f'shared payload cleanup waits for a settled metadata snapshot: {reason}')
                conn.execute('BEGIN')
                binding = conn.execute('SELECT root FROM shared_payloads WHERE id=1').fetchone()
                if binding is None or binding[0] != root.identity:
                    raise SchemaMismatchError('Generation payload ownership changed during cleanup.')
                rows = []
                for relation in ('>', '<='):
                    rows.extend(row[0] for row in conn.execute(
                        f'SELECT reference FROM payload_withdrawals WHERE reference{relation}? ORDER BY reference LIMIT ?',
                        (after.hex(), BATCH_ROWS - len(rows)),
                    ))
                withdrawn[conn] = rows
                connections.append(conn)
            # Withdrawals take priority, but a wholly deferred page cannot
            # permanently hide the independent pending-reference queue.
            keys = sorted({bytes.fromhex(value) for values in withdrawn.values() for value in values},
                          key=lambda key: (key <= after, key))[:BATCH_ROWS]
            deferred = None
            for withdrawals in (True, False):
                if not withdrawals:
                    keys = root.pending()
                if not keys:
                    continue
                unused = set(keys)
                for conn in connections:
                    unused.intersection_update(unreferenced_payloads(conn, keys))
                try:
                    removed, settled = root.settle(keys, retained=set(keys) - unused, withdrawals=withdrawals)
                except CollectionDeferred as exc:
                    deferred = exc
                    continue
                checked = len(settled)  # Catalog progress is committed, whatever teardown does next.
                acknowledged = {key.hex() for key in settled}
                for descriptor, conn in zip(descriptors, connections, strict=True):
                    failed_path = descriptor
                    conn.executemany('DELETE FROM payload_withdrawals WHERE reference=?',
                                     ((value,) for value in withdrawn[conn] if value in acknowledged))
                    conn.commit()
                break
            else:
                if deferred is not None:
                    raise deferred
    except Exception as exc:  # noqa: BLE001 - report the whole opened-resource lifetime with its known progress
        record_failure(failed_path, exc)
    return RootCollection(0, removed, checked, failures=tuple(failures), deferred=tuple(deferrals))


@dataclass(frozen=True)
class RootCollection:
    retired: int
    references_removed: int
    references_checked: int
    roots_removed: int = 0
    failures: tuple[tuple[Path, str], ...] = ()
    deferred: tuple[tuple[Path, str], ...] = ()


def _unpublished(base: Path, descriptor: Path) -> bool:
    """Whether ``descriptor`` is an index numbered above the served one, which belongs to its builder.

    The builder closes a finished index before it verifies and publishes it. A
    cleanup that opens it in between leaves write-log data there, and the
    publication then refuses the index.
    """
    number = descriptor.name.removeprefix(base.name + '.gen-')
    if not number.isdigit() or not file_probe.path_exists(descriptor):
        return False
    try:
        served = pointer.read_pointer(base)
    except pointer.GenerationActivationError:
        return True  # Nothing is served: a recovery build may own any of them.
    return int(number) > (0 if served is None else served.generation)


def _frozen_root(catalog: SharedObjects, protected_files) -> bool:
    """Frozen descriptors hold their entire root; never open/checkpoint them.

    The diagnostic owner has an exact pending-source lookup, independent of
    inventory paging. An unpublished index waits for its builder. Other
    registered snapshots outside the mutable numeric namespace remain
    immutable until their file owner removes them.
    """
    from daecore.storage.index.diagnostics import source_blocker

    match = re.fullmatch(r'(.+)\.objects-[0-9a-f]{32}\.enc', catalog.path.name)
    base = catalog.path.with_name(match[1]) if match else None
    for _locator, descriptor in protected_files:
        mutable = bool(base is not None and descriptor.parent == base.parent
                       and re.fullmatch(re.escape(base.name) + r'(?:\.gen-\d+)?', descriptor.name))
        if mutable and (source_blocker(base, descriptor) or _unpublished(base, descriptor)):
            return True
        if not mutable and any(file_probe.path_exists(Path(str(descriptor) + suffix), follow_symlinks=False)
                               for suffix in ('', '-wal', '-shm')):
            return True
    return False


def collect_roots(catalog: SharedObjects, key: bytes, *, limit: int = _ROOT_WINDOW,
                  deadline: float | None = None) -> RootCollection:
    """Inspect and reclaim one fair page of all root lifecycle states.

    All metadata copies register a root before publication. An exclusive
    root lease proves there is no writer preparing its binding or reader
    still using it. Unreadable descriptors retain their protection and
    report the failure; they are never inferred to be empty.
    """
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.index.errors import SchemaMismatchError

    retired = 0
    removed = checked = roots_removed = 0
    failures = []
    deferred = []

    def collect(identity):
        nonlocal removed, roots_removed
        step = catalog.collect(identity)
        if step is not None:
            removed += step.references_removed
            roots_removed += int(step.root_removed)
            if step.error is not None:
                raise step.error

    for identity in catalog.collection_candidates(limit=limit):
        if deadline is not None and time.monotonic() >= deadline:
            break
        failed_path = catalog.root_path(identity)
        try:
            state = catalog.root_retired(identity)
            if state is None:
                if not catalog.retire_orphan_witness(identity):
                    continue
                retired += 1
                state = True
            if state:
                collect(identity)
                continue
            with catalog.root(identity, exclusive=True) as root:
                protected = root.protected_files()
                if _frozen_root(catalog, protected):
                    continue
                descriptors = []
                for locator, descriptor in protected:
                    failed_path = descriptor
                    try:
                        descriptor.lstat()
                    except FileNotFoundError:
                        binding = None
                    else:
                        if file_probe.path_is_symlink(descriptor):
                            raise SchemaMismatchError('Shared retrieval descriptor is a symbolic link.')
                        connection = open_encrypted_db(descriptor, key, mode='recovery-ro', deadline=deadline)
                        try:
                            table = connection.execute("SELECT 1 FROM sqlite_master WHERE name='shared_payloads'").fetchone()
                            binding = connection.execute('SELECT catalog_identity,root FROM shared_payloads WHERE id=1').fetchone() if table else None
                            if binding is None:
                                tables = {r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                                populated = any(
                                    name in tables and connection.execute(f'SELECT 1 FROM {name} LIMIT 1').fetchone()
                                    for name in ('chunks', 'search_atoms', 'vec_chunks', 'lexical_pages')
                                )
                                if populated:
                                    raise SchemaMismatchError('A populated generation lost its shared binding; its payloads remain protected.')
                            elif tuple(binding) != (catalog.identity, identity):
                                from daecore.storage.index.payloads import IndexPayloads

                                # A damaged binding is not proof that a
                                # different, valid owner replaced this root.
                                with IndexPayloads(connection, descriptor, key, readonly=True, deadline=deadline):
                                    pass
                        finally:
                            connection.close()
                    if binding is None or tuple(binding) != (catalog.identity, identity):
                        root.release_file(locator)
                    else:
                        descriptors.append(descriptor)
                # An unpublished root has no descriptor. The exclusive lease
                # also proves that its creator is no longer preparing one.
                if not root.protected_files():
                    root.retire()
                    retired += 1
                    state = True
                else:
                    swept = sweep_retained_root(root, descriptors, key, deadline=deadline)
                    removed += swept.references_removed
                    checked += swept.references_checked
                    failures.extend(swept.failures)
                    deferred.extend(swept.deferred)
            # A just-retired root can drain after its root lease closes. The
            # same explicit identity keeps retirement and selection separate.
            if state:
                collect(identity)
        except Exception as exc:  # noqa: BLE001 - one root failure must retain its committed facts and not hide other roots
            (deferred if _collection_deferred(exc) else failures).append((failed_path, str(exc)))
    return RootCollection(retired, removed, checked, roots_removed, tuple(failures), tuple(deferred))


def rotation_start(count: int) -> int:
    """The catalog a pass starts with; it advances every five minutes."""
    return int(time.time() // 300) % count


def collect_shared_storage(base: Path, *, seconds: float = 2.0):
    """Use the existing maintenance scheduler; never create another worker.

    Each step examines a few descriptor roots or releases at most 512 object
    references. Interrupted deletion resumes from the catalog's retained state.
    Report observed file-family reduction separately from deleted payload
    lengths. Physical allocation is measured by resource observations.
    """
    from daecore.disk_capacity import logical_file_bytes
    from daecore.operation_files.results import WorkResult
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.storage.database import (
        database_family_paths,
        open_encrypted_db,
    )
    from daecore.storage.index.key import key_for_open

    require_operation_authority(Authority.INDEX_GENERATION, Effect.DESTROY)
    deadline = time.monotonic() + seconds
    catalogs = list(pointer.catalog_paths(base))
    # Every catalog gets an equal share of the remaining time, and the first
    # catalog rotates with each five-minute pass, so a slow catalog cannot
    # starve the catalogs after it.
    if catalogs:
        start = rotation_start(len(catalogs))
        catalogs = catalogs[start:] + catalogs[:start]
    for position, path in enumerate(catalogs):
        now = time.monotonic()
        if now >= deadline:
            yield WorkResult(path, 'deferred', 'shared retrieval cleanup will continue on the next maintenance pass')
            return
        share = now + (deadline - now) / (len(catalogs) - position)
        before = removed = 0
        family = database_family_paths(path)
        try:
            before = logical_file_bytes(family)
            key = key_for_open(logical_base=base, resolved_path=base, deadline=share)
            failures = {}
            deferrals = {}
            if remove_empty_catalog(path, key, deadline=share):
                yield WorkResult(path, 'removed', 'unused shared catalog removed', bytes_removed=before)
                continue
            if file_probe.path_exists(path):
                with (closing(open_encrypted_db(path, key, mode='recovery-ro', deadline=share)),
                      SharedObjects(path, key, deadline=share) as catalog):
                    # Add a batch only after the previous pass's write log is
                    # settled; otherwise the status is 'deferred'. The next pass
                    # settles this pass's leftover work before adding more, so
                    # maintenance never leaves more than one pass of it unsettled.
                    reclamation = catalog.reclaim_space(deadline=share)
                    # A pass releases one payload batch, then returns the
                    # writer slot. Reacquiring it for the entire time budget
                    # can starve foreground writers despite zero busy waiting.
                    for _ in range(_ROOT_WINDOW):
                        if reclamation.status == 'deferred' or time.monotonic() >= share:
                            break
                        reconciled = collect_roots(catalog, key, limit=1, deadline=share)
                        failures.update(reconciled.failures)
                        deferrals.update(reconciled.deferred)
                        removed += reconciled.references_removed
                        progress = (reconciled.retired or reconciled.references_checked
                                    or reconciled.references_removed or reconciled.roots_removed)
                        if progress:
                            break
            else:
                reclamation = None
            removed_catalog = remove_empty_catalog(path, key, deadline=share)
            released = max(0, before - logical_file_bytes(family))
            for failed_path, detail in failures.items():
                yield WorkResult(failed_path, 'failed', f'shared retrieval cleanup retained damaged ownership: {detail}')
            for held_path, detail in deferrals.items():
                yield WorkResult(held_path, 'deferred', f'shared retrieval cleanup deferred: {detail}')
            pending = reclamation is not None and reclamation.status in {'pending', 'deferred'}
            yield WorkResult(path, 'deferred' if pending and not removed_catalog else
                             'changed' if removed or released or removed_catalog else 'retained',
                             'unused shared catalog removed' if removed_catalog else
                             reclamation.reason if pending else
                             'unused payload references removed; remaining ownership is checked on later passes' if removed else
                             'shared retrieval payloads remain protected by retained generations and active readers',
                             bytes_removed=released, entries_removed=removed)
        except Exception as exc:  # noqa: BLE001 - reported for bounded retry
            deferred = time.monotonic() >= share or _collection_deferred(exc)
            try:
                released = max(0, before - logical_file_bytes(family))
            except OSError:
                released = 0
            yield WorkResult(path, 'deferred' if deferred else 'failed', f'shared retrieval cleanup: {exc}',
                             bytes_removed=released, entries_removed=removed)
