"""Retention, relocation and bounded cleanup of shared retrieval payloads."""
from __future__ import annotations

import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe
from daecore.storage.index import pointer
from daecore.storage.index.shared_objects import SharedObjects, catalog_witness


def database_bytes(path: Path) -> int:
    """Observe the whole SQLite file family, including its current write log."""
    total = 0
    for suffix in ('', '-wal', '-shm'):
        try:
            total += Path(str(path) + suffix).stat().st_size
        except FileNotFoundError:
            continue
    return total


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


def remove_empty_catalog(path: Path, key: bytes) -> bool:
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
                with closing(open_encrypted_db(path, key, mode='recovery-ro')) as conn:
                    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    if tables:
                        if not {'roots', 'objects', 'root_files'} <= tables:
                            raise SchemaMismatchError('Unrecognized shared catalog cannot be collected.')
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


def sweep_retained_root(root, descriptors: list[Path], key: bytes) -> tuple[int, int]:
    """Release one small batch, while readers and writers are excluded.

    Settle the descriptor WAL before clearing catalog work: a power loss must
    not undo metadata after reclamation. Catalog changes precede withdrawal
    acknowledgements, making every interruption safe to retry.
    """
    from contextlib import ExitStack, closing

    from daecore._exclusive_lock import LockHeldError
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.index.payloads import BATCH_ROWS, unreferenced_payloads

    with ExitStack() as lifetime:
        connections = []
        withdrawn = {}
        for path in descriptors:
            conn = lifetime.enter_context(closing(open_encrypted_db(path, key, durability='full')))
            conn.execute('PRAGMA busy_timeout=0')
            checkpoint = conn.execute('PRAGMA wal_checkpoint(FULL)').fetchone()
            if checkpoint[0]:
                raise LockHeldError('shared payload cleanup waits for a settled metadata snapshot')
            conn.execute('BEGIN')
            binding = conn.execute('SELECT root FROM shared_payloads WHERE id=1').fetchone()
            if binding is None or binding[0] != root.identity:
                raise SchemaMismatchError('Generation payload ownership changed during cleanup.')
            rows = [row[0] for row in conn.execute(
                'SELECT reference FROM payload_withdrawals ORDER BY reference LIMIT ?', (BATCH_ROWS,),
            )]
            withdrawn[conn] = rows
            connections.append(conn)
        # Withdrawals take priority over initial-reference verification. A
        # large new index must not delay reclamation of subsequent deletions.
        keys = list(dict.fromkeys(bytes.fromhex(value) for values in withdrawn.values() for value in values))[:BATCH_ROWS]
        if not keys:
            keys = root.pending()
        if not keys:
            return 0, 0
        unused = set(keys)
        for conn in connections:
            unused.intersection_update(unreferenced_payloads(conn, keys))
        removed = root.settle(keys, retained=set(keys) - unused)
        acknowledged = {key.hex() for key in keys}
        for conn, values in withdrawn.items():
            conn.executemany('DELETE FROM payload_withdrawals WHERE reference=?',
                             ((value,) for value in values if value in acknowledged))
            conn.commit()
        return removed, len(keys)


@dataclass(frozen=True)
class RootCollection:
    retired: int
    references_removed: int
    references_checked: int
    roots_removed: int = 0
    failures: tuple[tuple[Path, str], ...] = ()


def _frozen_root(catalog: SharedObjects, protected_files) -> bool:
    """Frozen descriptors hold their entire root; never open/checkpoint them.

    The diagnostic owner has an exact pending-source lookup, independent of
    inventory paging. Other registered snapshots outside the mutable numeric
    namespace remain immutable until their file owner removes them.
    """
    from daecore.storage.index.diagnostics import source_blocker

    match = re.fullmatch(r'(.+)\.objects-[0-9a-f]{32}\.enc', catalog.path.name)
    base = catalog.path.with_name(match[1]) if match else None
    for _locator, descriptor in protected_files:
        mutable = bool(base is not None and descriptor.parent == base.parent
                       and re.fullmatch(re.escape(base.name) + r'(?:\.gen-\d+)?', descriptor.name))
        if mutable and source_blocker(base, descriptor):
            return True
        if not mutable and any(file_probe.path_exists(Path(str(descriptor) + suffix), follow_symlinks=False)
                               for suffix in ('', '-wal', '-shm')):
            return True
    return False


def collect_roots(catalog: SharedObjects, key: bytes, *, limit: int = 8) -> RootCollection:
    """Inspect and reclaim one fair page of all root lifecycle states.

    All metadata copies register a root before publication. An exclusive
    root lease proves there is no writer preparing its binding or reader
    still using it. Unreadable descriptors retain their protection and
    report the failure; they are never inferred to be empty.
    """
    from daecore._exclusive_lock import LockHeldError
    from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable, open_encrypted_db
    from daecore.storage.index.errors import SchemaMismatchError

    retired = 0
    removed = checked = roots_removed = 0
    failures = []
    for identity in catalog.collection_candidates(limit=limit):
        failed_path = catalog.root_path(identity)
        try:
            state = catalog.root_retired(identity)
            if state is None:
                if not catalog.retire_orphan_witness(identity):
                    continue
                retired += 1
                state = True
            if state:
                step = catalog.collect(identity)
                if step is not None:
                    removed += step.references_removed
                    roots_removed += int(step.root_removed)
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
                        connection = open_encrypted_db(descriptor, key, mode='recovery-ro')
                        try:
                            table = connection.execute("SELECT 1 FROM sqlite_master WHERE name='shared_payloads'").fetchone()
                            binding = connection.execute('SELECT catalog_identity,root FROM shared_payloads WHERE id=1').fetchone() if table else None
                            if binding is None:
                                tables = {r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                                populated = any(
                                    name in tables and connection.execute(f'SELECT 1 FROM {name} LIMIT 1').fetchone()
                                    for name in ('chunks', 'chunk_parents', 'search_atoms', 'vec_chunks', 'lexical_pages')
                                )
                                if populated:
                                    raise SchemaMismatchError('A populated generation lost its shared binding; its payloads remain protected.')
                            elif tuple(binding) != (catalog.identity, identity):
                                from daecore.storage.index.payloads import IndexPayloads

                                # A damaged binding is not proof that a
                                # different, valid owner replaced this root.
                                with IndexPayloads(connection, descriptor, key, readonly=True):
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
                else:
                    released, inspected = sweep_retained_root(root, descriptors, key)
                    removed += released
                    checked += inspected
            # A just-retired root can drain after its root lease closes. The
            # same explicit identity keeps retirement and selection separate.
            step = catalog.collect(identity)
            if step is not None:
                removed += step.references_removed
                roots_removed += int(step.root_removed)
        except LockHeldError:
            continue
        except (OSError, SchemaMismatchError, EncryptedDbUnavailable, *DB_ERRORS) as exc:
            failures.append((failed_path, str(exc)))
    return RootCollection(retired, removed, checked, roots_removed, tuple(failures))


def collect_shared_storage(base: Path, *, seconds: float = 2.0):
    """Use the existing maintenance scheduler; never create another worker.

    Each step examines a few descriptor roots or releases at most 512 object
    references. Interrupted deletion resumes from the catalog's retained state.
    Bytes reported here are filesystem bytes actually released, not logical
    payload lengths or an estimate of future vacuum savings.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.storage.index.key import key_for_open
    from daecore.work import WorkResult

    require_operation_authority(Authority.INDEX_GENERATION, Effect.DESTROY)
    deadline = time.monotonic() + seconds
    for path in pointer.catalog_paths(base):
        if time.monotonic() >= deadline:
            yield WorkResult(path, 'deferred', 'shared retrieval cleanup will continue on the next maintenance pass')
            return
        try:
            before = database_bytes(path)
            key = key_for_open(logical_base=base, resolved_path=base)
            removed = 0
            failures = {}
            if remove_empty_catalog(path, key):
                yield WorkResult(path, 'removed', 'unused shared catalog removed', bytes_removed=before)
                continue
            if file_probe.path_exists(path):
                with SharedObjects(path, key) as catalog:
                    while time.monotonic() < deadline:
                        reconciled = collect_roots(catalog, key)
                        failures.update(reconciled.failures)
                        removed += reconciled.references_removed
                        if not (reconciled.retired or reconciled.references_checked
                                or reconciled.references_removed or reconciled.roots_removed):
                            break
                    catalog.reclaim_space()
            removed_catalog = remove_empty_catalog(path, key)
            released = max(0, before - database_bytes(path))
            for failed_path, detail in failures.items():
                yield WorkResult(failed_path, 'failed', f'shared retrieval cleanup retained damaged ownership: {detail}')
            yield WorkResult(path, 'changed' if removed or released or removed_catalog else 'retained',
                             'unused shared catalog removed' if removed_catalog else
                             'shared retrieval payloads remain protected by retained generations and active readers',
                             bytes_removed=released, entries_removed=removed)
        except Exception as exc:  # noqa: BLE001 - reported for bounded retry
            yield WorkResult(path, 'failed', f'shared retrieval cleanup: {exc}')
