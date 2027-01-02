"""Actual generation writes, snapshots and interrupted reclamation."""
from __future__ import annotations

import hashlib
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest

from daecore.storage.index import chunk_projection, connections
from daecore.storage.index import key as index_key
from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.payloads import reference_batches, verify_payloads
from daecore.storage.index.shared_cleanup import (
    RootCollection,
    collect_roots,
    sweep_retained_root,
)
from daecore.storage.index.shared_collection import collect, remove_cursor
from daecore.storage.index.shared_objects import SharedObjects
from tests.storage.test_search_atoms import _put

KEY = b'g' * 32


@pytest.mark.parametrize('residue', [b'', b'SQLite format 3\x00' + bytes(4096)])
def test_rejected_plain_candidate_cannot_block_cold_recovery(tmp_path, monkeypatch, residue):
    from daecore.storage.index.generations.candidates import adopt_or_begin_generation
    from daecore.storage.index.pointer import generation_path

    base = tmp_path / 'index.db'
    candidate = generation_path(base, 1)
    candidate.write_bytes(residue)
    monkeypatch.setattr(index_key, 'resolve_index_key', lambda **kw: KEY)
    moved = adopt_or_begin_generation(base, adopt_probe=lambda _path: False).quarantined
    assert not candidate.exists()
    assert len(moved) == 1
    assert moved[0].read_bytes() == residue


@pytest.fixture
def generation(tmp_path, monkeypatch):
    monkeypatch.setattr(index_key, 'key_for_open', lambda **_: KEY)
    path = tmp_path / 'index.db'
    with closing(connections.open_db(path, encryption_key=KEY)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        _put(conn, 'docs/keep.md', 'retained evidence', vector=(1., 0., 0.))
        _put(conn, 'docs/remove.md', 'withdrawn evidence', vector=(0., 1., 0.))
        conn.commit()
        catalog = conn.payloads.catalog.path
        root = conn.payloads.root.identity
    return path, catalog, root


def _drain(catalog):
    # Advance through live and retired roots, including a cursor wrap. These
    # small fixtures fit well within one real maintenance interval.
    for _ in range(6):
        collect_roots(catalog, KEY)


def _expected(conn):
    return {reference for batch in reference_batches(conn) for reference in batch}


@pytest.mark.parametrize(('damage', 'said'), [
    ('UPDATE chunks SET content_length=content_length+1', 'passage text differs'),
    ('UPDATE vec_codes SET code=zeroblob(length(code))', 'discovery codes differ'),
    ('UPDATE lexical_pages SET length=length+1', 'keyword page length differs'),
])
def test_the_payload_check_refuses_each_kind_of_damage(generation, damage, said):
    path, _, _ = generation
    with closing(connections.open_db(path, encryption_key=KEY)) as conn:
        verify_payloads(conn)
        conn.execute(damage)
        with pytest.raises(SchemaMismatchError, match=said):
            verify_payloads(conn)


def test_a_copy_reads_its_references_in_the_order_the_catalog_keeps_them(generation):
    """Any other order rewrites the same catalog pages again and again, which took most of a copy's time. The order
    must come from an index: a sort would hold every reference of a large index at once."""
    path, _, _ = generation
    with closing(connections.open_db(path, encryption_key=KEY)) as conn:
        for number in range(40):
            _put(conn, f'docs/more-{number}.md', f'evidence {number}', vector=(1., float(number), 0.))
        conn.commit()
        queries = []
        conn.set_trace_callback(queries.append)
        batches = list(reference_batches(conn))
        conn.set_trace_callback(None)
        texts, vectors = batches[:2]
        assert len(texts) == len(vectors) == 42
        assert all(batch == sorted(batch) for batch in batches)
        plans = [row[3] for query in queries if ' ORDER BY ' in query
                 for row in conn.execute('EXPLAIN QUERY PLAN ' + query)]
        assert len(plans) == 6
        assert not [plan for plan in plans if 'TEMP B-TREE' in plan]


def test_byte_bounded_withdrawal_acknowledges_only_the_settled_keys(generation):
    from daecore.storage.database import open_encrypted_db

    path, catalog_path, identity = generation
    with SharedObjects(catalog_path, KEY) as catalog:
        _drain(catalog)
        remove_cursor(catalog, identity)  # Start this exact-order acknowledgement scenario at the first key.
        with catalog.root(identity, exclusive=True) as root:
            references = root.put([bytes([i]) * (1 << 20) for i in range(16)])
        with closing(open_encrypted_db(path, KEY)) as metadata:
            assert metadata.execute('SELECT count(*) FROM payload_withdrawals').fetchone()[0] == 0
            metadata.executemany('INSERT INTO payload_withdrawals VALUES(?)', ((key.hex(),) for key in references))
            metadata.commit()
        with catalog.root(identity, exclusive=True) as root:
            # Collection always runs inside a share of its pass; without one this would time the disk's syncs.
            budget = time.monotonic() + 60
            assert sweep_retained_root(root, [path], KEY, deadline=budget) == RootCollection(0, 8, 8)
            with closing(open_encrypted_db(path, KEY, mode='recovery-ro')) as metadata:
                remaining = {row[0] for row in metadata.execute('SELECT reference FROM payload_withdrawals')}
                assert remaining == {key.hex() for key in sorted(references)[8:]}
            assert sweep_retained_root(root, [path], KEY, deadline=budget) == RootCollection(0, 8, 8)
        with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True)) as metadata:
            assert metadata.execute('SELECT count(*) FROM payload_withdrawals').fetchone()[0] == 0
            verify_payloads(metadata)  # Raises if any surviving payload is missing or corrupt.


def test_rebound_descriptor_validation_keeps_the_collection_deadline(generation, monkeypatch):
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.index.shared_layout import path_locator

    path, old_path, _identity = generation
    new_path = path.with_name(path.name + '.objects-' + 'f' * 32 + '.enc')
    with SharedObjects(old_path, KEY) as old, SharedObjects(new_path, KEY, create=True) as new:
        with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True)) as conn:
            refs = sorted(_expected(conn))
            bodies = conn.payloads.root.read(refs)
        with new.create_root(path) as root:
            replacement = root.identity
            assert root.put(bodies) == refs
        with closing(open_encrypted_db(path, KEY)) as conn:
            conn.execute('UPDATE shared_payloads SET catalog=?,catalog_identity=?,root=? WHERE id=1',
                         (path_locator(new_path, path.parent), new.identity, replacement))
            conn.commit()
        with new.root(replacement, exclusive=True):
            # Exercise the real contended lease while advancing only its wait
            # clock. Slow catalog I/O must not consume the test's whole budget
            # before it reaches the rebound descriptor being checked.
            clock = [0.0]

            def wait(seconds):
                clock[0] += seconds

            with monkeypatch.context() as timing:
                timing.setattr(time, 'monotonic', lambda: clock[0])
                timing.setattr(time, 'sleep', wait)
                result = collect_roots(old, KEY, limit=1, deadline=.1)
            assert .1 <= clock[0] < .5
            assert result.deferred and not result.failures and result.retired == 0
        # A later pass can verify the replacement and retire the old root.
        result = collect_roots(old, KEY, limit=1)
        assert result.retired == 1 and not result.failures
    with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True)) as conn:
        verify_payloads(conn)


@pytest.mark.parametrize('queue', ['retired', 'pending', 'withdrawals', 'both'])
def test_a_full_deferred_prefix_cannot_hide_later_work_after_reopening(generation, monkeypatch, queue):
    from itertools import islice

    from daecore.storage.database import open_encrypted_db
    from daecore.storage.index import shared_collection

    path, catalog_path, identity = generation
    small = max((bytes([i]) for i in range(256)), key=lambda body: hashlib.sha256(body).digest())
    small_key = hashlib.sha256(small).digest()
    count = 1024 if queue == 'both' else 512
    large = sorted(islice((i.to_bytes(2, 'big') for i in range(65536)
                          if hashlib.sha256(i.to_bytes(2, 'big')).digest() < small_key), count),
                   key=lambda body: hashlib.sha256(body).digest())
    with SharedObjects(catalog_path, KEY) as catalog:
        _drain(catalog)
        remove_cursor(catalog, identity)  # Force the first inspection to encounter the whole deferred prefix.
        if queue == 'retired':
            with catalog.create_root() as root:
                identity = root.identity
        with catalog.root(identity, exclusive=True) as root:
            references = [key for start in range(0, count, 512) for key in root.put(large[start:start + 512])]
            references.extend(root.put([small]))
            if queue == 'both':
                root.settle(references[:512], retained=set(references[:512]))
            if queue == 'retired':
                root.retire()
        remove_cursor(catalog, identity)
        withdrawals = references[:512] if queue == 'both' else references
        if queue in {'withdrawals', 'both'}:
            with closing(open_encrypted_db(path, KEY)) as metadata:
                metadata.executemany('INSERT INTO payload_withdrawals VALUES(?)', ((key.hex(),) for key in withdrawals))
                metadata.commit()
        # Scale the body limit only: real storage, the 512-row window and all
        # ownership/SQL behavior remain. A full-size fixture would exceed 16 GiB.
        monkeypatch.setattr(shared_collection, '_MAX_OBJECT_BYTES', 1)
        if queue == 'retired':
            with pytest.raises(shared_collection.CollectionDeferred):
                collect(catalog, identity)
        else:
            with catalog.root(identity, exclusive=True) as root:
                deferred = sweep_retained_root(root, [path], KEY)
                assert deferred.references_removed == 0 and deferred.deferred and not deferred.failures
        assert catalog._conn.execute('SELECT 1 FROM objects WHERE digest=?', (small_key,)).fetchone()
    with SharedObjects(catalog_path, KEY) as catalog:
        if queue == 'retired':
            assert collect(catalog, identity).references_removed == 1
        else:
            with catalog.root(identity, exclusive=True) as root:
                assert sweep_retained_root(root, [path], KEY) == RootCollection(0, 1, 1)
        assert catalog._conn.execute('SELECT 1 FROM objects WHERE digest=?', (small_key,)).fetchone() is None
        assert catalog._conn.execute('SELECT count(*) FROM objects WHERE length(data)=2').fetchone()[0] == count
    with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True)) as metadata:
        if queue in {'withdrawals', 'both'}:
            remaining = {row[0] for row in metadata.execute('SELECT reference FROM payload_withdrawals')}
            assert remaining == {key.hex() for key in withdrawals if key != small_key}
        verify_payloads(metadata)


@pytest.mark.usefixtures('artifact_prune_authority')
def test_maintenance_returns_the_writer_slot_after_one_payload_batch(generation):
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.index.shared_cleanup import collect_shared_storage

    base, path, serving = generation
    with SharedObjects(path, KEY) as catalog, catalog.root(serving):
        with catalog.create_root() as root:
            identity = root.identity
            root.put([bytes([index]) * (1 << 20) for index in range(16)])
        with catalog.root(identity, exclusive=True) as root:
            root.retire()
        results = list(collect_shared_storage(base))
        assert sum(item.entries_removed for item in results) == 8
        assert not any(item.status == 'failed' for item in results)
        with closing(open_encrypted_db(path, KEY, mode='recovery-ro')) as reader:
            reader.execute('BEGIN')
            reader.execute('SELECT count(*) FROM root_objects').fetchone()
            blocked = list(collect_shared_storage(base))
            assert sum(item.entries_removed for item in blocked) == 0
            assert any(item.status == 'deferred' and 'write log' in item.reason for item in blocked)
            reader.rollback()
        results = list(collect_shared_storage(base))
        assert sum(item.entries_removed for item in results) == 8
        assert not any(item.status == 'failed' for item in results)
        assert catalog.root_retired(identity) is None
    with closing(connections.open_db_readonly(base, encryption_key=KEY, allow_wal=True)) as conn:
        verify_payloads(conn)


def _retired_root(catalog):
    """A retired root holding sixteen one-MiB payloads: two collection batches."""
    with catalog.create_root() as root:
        identity = root.identity
        root.put([bytes([index]) * (1 << 20) for index in range(16)])
    with catalog.root(identity, exclusive=True) as root:
        root.retire()
    return identity


@pytest.mark.usefixtures('artifact_prune_authority')
def test_a_pass_collects_after_its_closing_checkpoint_is_cut_short(generation, monkeypatch):
    from daecore import sqlite_space
    from daecore.storage.index.shared_cleanup import collect_shared_storage

    base, path, serving = generation
    with SharedObjects(path, KEY) as catalog, catalog.root(serving):
        _retired_root(catalog)
        reclaim, budgets = sqlite_space.reclaim_pages, []

        def cut_short(connection, *, deadline, **kwargs):
            budgets.append(deadline - time.monotonic())
            result = reclaim(connection, deadline=deadline, **kwargs)
            # The pass reclaimed pages; only their closing checkpoint ran out of time.
            return sqlite_space.PageReclamation('pending', 'database checkpoint budget exhausted',
                                                result.before, result.after)

        monkeypatch.setattr(sqlite_space, 'reclaim_pages', cut_short)
        results = list(collect_shared_storage(base))
    # The checkpoint gets the catalog's share of the pass, not a fixed slice.
    assert budgets and min(budgets) > .5
    assert sum(item.entries_removed for item in results) == 8


@pytest.mark.usefixtures('artifact_prune_authority')
def test_intermittent_serving_reads_do_not_stop_payload_collection(generation):
    import threading

    from daecore.storage.database import open_encrypted_db
    from daecore.storage.index.shared_cleanup import collect_shared_storage

    base, path, serving = generation
    with SharedObjects(path, KEY) as catalog, catalog.root(serving):
        identity = _retired_root(catalog)
        stop = threading.Event()

        def serve():
            # Serving reads are short snapshots with gaps between them.
            with closing(open_encrypted_db(path, KEY, mode='recovery-ro')) as reader:
                while not stop.is_set():
                    reader.execute('BEGIN')
                    reader.execute('SELECT count(*) FROM root_objects').fetchone()
                    reader.rollback()
                    stop.wait(.02)

        reads = threading.Thread(target=serve)
        reads.start()
        try:
            removed = 0
            for _ in range(20):
                results = list(collect_shared_storage(base))
                assert not any(item.status == 'failed' for item in results)
                removed += sum(item.entries_removed for item in results)
                if catalog.root_retired(identity) is None:
                    break
        finally:
            stop.set()
            reads.join()
        assert removed == 16
        assert catalog.root_retired(identity) is None


@pytest.mark.usefixtures('artifact_prune_authority')
def test_blocked_retired_root_does_not_starve_later_payload_cleanup(generation, monkeypatch):
    from daecore.storage.index.shared_cleanup import collect_shared_storage

    path, catalog_path, serving_root = generation
    with SharedObjects(catalog_path, KEY) as catalog:
        _drain(catalog)
        retired = []
        for number in range(2):
            with catalog.create_root() as root:
                root.put([f'abandoned payload {number}'.encode()])
                retired.append(root.identity)
            with catalog.root(root.identity, exclusive=True) as owner:
                owner.retire()
        blocked, eligible = sorted(retired)
        witness = catalog.root_path(blocked)
        unlink = Path.unlink

        def held(candidate, *args, **kwargs):
            if candidate == witness:
                raise PermissionError('a scanner still holds this root witness')
            return unlink(candidate, *args, **kwargs)

        with monkeypatch.context() as failure:
            failure.setattr(Path, 'unlink', held)
            outcomes = []
            for _ in range(3):  # One mutation round per pass; the persisted cursor visits all three roots.
                outcomes.extend(collect_shared_storage(path))
        assert catalog._conn.execute('SELECT 1 FROM roots WHERE id=?', (blocked,)).fetchone()
        assert catalog._conn.execute('SELECT 1 FROM roots WHERE id=?', (eligible,)).fetchone() is None
        assert any(item.status == 'failed' and 'scanner' in item.reason for item in outcomes)
        assert sum(item.entries_removed for item in outcomes) == 2
        for _ in range(3):
            list(collect_shared_storage(path))
        assert catalog._conn.execute('SELECT 1 FROM roots WHERE id=?', (blocked,)).fetchone() is None
        assert catalog._conn.execute('SELECT 1 FROM roots WHERE id=?', (serving_root,)).fetchone()
    with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True)) as current:
        assert current.execute('SELECT count(*) FROM chunks').fetchone()[0] == 2
        verify_payloads(current)


@pytest.mark.usefixtures('generation_publication_authority')
def test_numeric_retirement_preserves_actual_readers_and_snapshot_roots(generation):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.storage.index.generations.publication import commit_generation
    from daecore.storage.index.generations.retention import (
        collect_generation_artifacts,
        prune_generations,
    )
    from daecore.storage.index.pointer import generation_path
    from daecore.storage.index.shared_cleanup import collect_shared_storage

    base, _catalog, _root = generation
    old, previous, current = [generation_path(base, number) for number in (1, 2, 3)]
    for target in (old, previous, current):
        connections.snapshot_index_copy(base, target)
    snapshot = base.parent / 'retained-snapshot.db'
    connections.snapshot_index_copy(old, snapshot)
    commit_generation(base, current, encryption_key=KEY)
    with closing(connections.open_db_readonly(old, encryption_key=KEY, allow_wal=True)) as reader:
        prune_generations(base)
        assert old.exists(), 'native root admission must protect the descriptor itself'
        assert reader.execute('SELECT count(*) FROM chunks').fetchone()[0] == 2
        verify_payloads(reader)
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        results = list(collect_generation_artifacts(base))
        assert not old.exists() and previous.exists() and current.exists()
        assert any(result.path == old and result.status == 'removed' for result in results)
        list(collect_shared_storage(base))
    with closing(connections.open_db_readonly(snapshot, encryption_key=KEY, allow_wal=True)) as retained:
        assert retained.execute('SELECT count(*) FROM chunks').fetchone()[0] == 2
        verify_payloads(retained)


def test_snapshot_payload_membership_uses_the_copied_database_view(generation, monkeypatch):
    from daecore.storage import database

    path, catalog_path, _ = generation
    snapshot = path.with_name('concurrent-copy.db')
    with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True)) as source:
        expected = _expected(source)
    open_database = database.open_encrypted_db
    committed = []

    class ConcurrentCopy:
        def __init__(self, connection):
            self.connection = connection

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def backup(self, destination):
            self.connection.backup(destination)
            with closing(connections.open_db(path, encryption_key=KEY)) as writer:
                writer.execute('DELETE FROM chunks')
                writer.commit()
            committed.append(True)

    def open_with_concurrent_edit(database, key, **kwargs):
        connection = open_database(database, key, **kwargs)
        if database == path and kwargs.get('mode') == 'recovery-ro':
            return ConcurrentCopy(connection)
        return connection

    monkeypatch.setattr(database, 'open_encrypted_db', open_with_concurrent_edit)
    connections.snapshot_index_copy(path, snapshot)
    assert committed == [True]
    with closing(connections.open_db_readonly(snapshot, encryption_key=KEY, allow_wal=True)) as copied:
        assert _expected(copied) == expected
        retained = {row[0] for row in copied.payloads.catalog._conn.execute(
            'SELECT digest FROM root_objects WHERE root=?', (copied.payloads.root.identity,),
        )}
        assert retained == expected
    with SharedObjects(catalog_path, KEY) as catalog:
        _drain(catalog)
    with closing(connections.open_db_readonly(snapshot, encryption_key=KEY, allow_wal=True)) as copied:
        assert copied.execute('SELECT count(*) FROM chunks').fetchone()[0] == 2
        verify_payloads(copied)


def test_withdrawal_releases_only_the_changed_generation(generation, tmp_path):
    path, catalog_path, root = generation
    snapshot = tmp_path / 'rollback.db'
    connections.snapshot_index_copy(path, snapshot)
    withdrawn = hashlib.sha256(b'withdrawn evidence').digest()
    with closing(connections.open_db(path, encryption_key=KEY)) as conn:
        conn.execute("DELETE FROM chunks WHERE source_path='docs/remove.md'")
        conn.commit()
        retained = _expected(conn)
    with SharedObjects(catalog_path, KEY) as catalog:
        _drain(catalog)
        actual = {row[0] for row in catalog._conn.execute('SELECT digest FROM root_objects WHERE root=?', (root,))}
        assert actual == retained
        assert withdrawn not in actual
        assert catalog._conn.execute('SELECT 1 FROM objects WHERE digest=?', (withdrawn,)).fetchone()
    with closing(connections.open_db_readonly(snapshot, encryption_key=KEY, allow_wal=True)) as copied:
        assert copied.payloads.read([withdrawn]) == [b'withdrawn evidence']
        verify_payloads(copied)
    snapshot.unlink()
    with SharedObjects(catalog_path, KEY) as catalog:
        _drain(catalog)
        assert catalog._conn.execute('SELECT 1 FROM objects WHERE digest=?', (withdrawn,)).fetchone() is None
    with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True)) as current:
        verify_payloads(current)


def test_interrupted_staging_and_rolled_back_withdrawal_are_reconciled(generation):
    path, catalog_path, root = generation
    with closing(connections.open_db(path, encryption_key=KEY)) as conn:
        abandoned = conn.payloads.stage(b'flushed without a metadata commit')
        conn.payloads.flush()
        conn.execute('DELETE FROM chunks')
        conn.rollback()
        expected = _expected(conn)
    with SharedObjects(catalog_path, KEY) as catalog:
        _drain(catalog)
        assert catalog._conn.execute('SELECT 1 FROM objects WHERE digest=?', (abandoned,)).fetchone() is None
        assert {row[0] for row in catalog._conn.execute('SELECT digest FROM root_objects WHERE root=?', (root,))} == expected
    with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True)) as conn:
        assert conn.execute('SELECT count(*) FROM chunks').fetchone()[0] == 2
        verify_payloads(conn)


def test_process_death_between_payload_and_metadata_commits_preserves_serving_data(generation):
    path, catalog_path, _ = generation
    script = '''
import os,sys
from daecore.storage.index import connections
conn=connections.open_db(sys.argv[1],encryption_key=b'g'*32)
conn.payloads.stage(b'durable but never published')
conn.payloads.flush()
conn.execute('DELETE FROM chunks')
os._exit(74)
'''
    result = subprocess.run([sys.executable, '-c', script, str(path)], capture_output=True, timeout=20)
    assert result.returncode == 74, result.stderr.decode(errors='replace')
    with SharedObjects(catalog_path, KEY) as catalog:
        _drain(catalog)
        digest = hashlib.sha256(b'durable but never published').digest()
        assert catalog._conn.execute('SELECT 1 FROM objects WHERE digest=?', (digest,)).fetchone() is None
    with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True)) as conn:
        assert conn.execute('SELECT count(*) FROM chunks').fetchone()[0] == 2
        verify_payloads(conn)


def test_active_reader_protects_old_payloads_but_idle_reader_does_not(generation):
    path, catalog_path, _ = generation
    withdrawn = hashlib.sha256(b'withdrawn evidence').digest()
    with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True)) as reader:
        reader.payloads.pause()
        with reader.payloads.lease():
            reader.execute('BEGIN')
            reader.execute('SELECT count(*) FROM chunks').fetchone()
            with closing(connections.open_db(path, encryption_key=KEY)) as writer:
                writer.execute("DELETE FROM chunks WHERE source_path='docs/remove.md'")
                writer.commit()
            with SharedObjects(catalog_path, KEY) as catalog:
                _drain(catalog)
                assert catalog._conn.execute('SELECT 1 FROM objects WHERE digest=?', (withdrawn,)).fetchone()
            assert reader.payloads.read([withdrawn]) == [b'withdrawn evidence']
            reader.rollback()
        with SharedObjects(catalog_path, KEY) as catalog:
            _drain(catalog)
            assert catalog._conn.execute('SELECT 1 FROM objects WHERE digest=?', (withdrawn,)).fetchone() is None
        with reader.payloads.lease():
            assert reader.execute('SELECT count(*) FROM chunks').fetchone()[0] == 1
            verify_payloads(reader)


def test_metadata_reader_defers_collection_without_waiting_for_its_snapshot(generation):
    path, catalog_path, _ = generation
    withdrawn = hashlib.sha256(b'withdrawn evidence').digest()
    with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True, metadata_only=True)) as metadata:
        metadata.execute('BEGIN')
        metadata.execute('SELECT count(*) FROM chunks').fetchone()
        with closing(connections.open_db(path, encryption_key=KEY)) as writer:
            writer.execute("DELETE FROM chunks WHERE source_path='docs/remove.md'")
            writer.commit()
        with SharedObjects(catalog_path, KEY) as catalog:
            started = time.monotonic()
            assert collect_roots(catalog, KEY).references_removed == 0
            assert time.monotonic() - started < 2.0
            assert catalog._conn.execute('SELECT 1 FROM objects WHERE digest=?', (withdrawn,)).fetchone()
            metadata.rollback()
            _drain(catalog)
            assert catalog._conn.execute('SELECT 1 FROM objects WHERE digest=?', (withdrawn,)).fetchone() is None


@pytest.mark.parametrize('failure', ['acknowledgement', 'close'])
def test_reclamation_reports_committed_progress_through_metadata_failure(generation, monkeypatch, failure):
    from daecore.storage import database

    path, catalog_path, identity = generation
    with SharedObjects(catalog_path, KEY) as catalog:
        _drain(catalog)
    with closing(connections.open_db(path, encryption_key=KEY)) as conn:
        conn.execute("DELETE FROM chunks WHERE source_path='docs/remove.md'")
        conn.commit()
    opener = database.open_encrypted_db

    class FailedMetadata:
        def __init__(self, connection):
            self.connection = connection

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def commit(self):
            if failure == 'acknowledgement':
                raise OSError('interrupted after catalog collection')
            return self.connection.commit()

        def close(self):
            self.connection.close()
            if failure == 'close':
                raise OSError('close failed after catalog collection')

    def failing_open(*args, **kwargs):
        connection = opener(*args, **kwargs)
        # Fail the mutation handle's teardown, after settlement. A failure
        # closing the earlier read-only validation would correctly do no work.
        return FailedMetadata(connection) if kwargs.get('mode', 'active') == 'active' else connection

    with SharedObjects(catalog_path, KEY) as catalog:
        before = catalog._conn.execute('SELECT count(*) FROM root_objects WHERE root=?', (identity,)).fetchone()[0]
        with monkeypatch.context() as patch:
            patch.setattr(database, 'open_encrypted_db', failing_open)
            result = collect_roots(catalog, KEY, limit=1)
        after = catalog._conn.execute('SELECT count(*) FROM root_objects WHERE root=?', (identity,)).fetchone()[0]
        assert result.references_removed == before - after > 0
        assert result.failures and 'after catalog' in result.failures[0][1]
        with closing(opener(path, KEY, mode='recovery-ro')) as metadata:
            pending = metadata.execute('SELECT count(*) FROM payload_withdrawals').fetchone()[0]
            assert (pending > 0) is (failure == 'acknowledgement')
        # Retry acknowledges already removed bytes; committed progress is
        # reported once, and the remaining metadata stays a durable retry.
        retry = collect_roots(catalog, KEY, limit=1)
        assert retry.references_removed == 0 and not retry.failures
        _drain(catalog)
    with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True)) as conn:
        assert conn.execute('SELECT count(*) FROM payload_withdrawals').fetchone()[0] == 0
        verify_payloads(conn)


def test_replaced_vectors_release_their_old_payloads(generation):
    from daecore.storage.index import vector_encoding
    from daecore.storage.index.search_atoms import replace_chunk_vector

    path, catalog_path, _ = generation
    with closing(connections.open_db(path, encryption_key=KEY)) as conn:
        previous = {row[0] for row in conn.execute('SELECT embedding_ref FROM vec_chunks')}
        rowids = [rowid for (rowid,) in conn.execute('SELECT rowid FROM chunks ORDER BY rowid')]
        for rowid, vector in zip(rowids, [(0.0, 0.0, 1.0), (0.6, 0.8, 0.0)], strict=True):
            replace_chunk_vector(conn, rowid, vector_encoding.pack_embedding(vector))
        conn.commit()
    with SharedObjects(catalog_path, KEY) as catalog:
        _drain(catalog)
        assert previous.isdisjoint(row[0] for row in catalog._conn.execute('SELECT digest FROM objects'))


def test_publication_refuses_a_passage_bound_to_another_valid_text(generation):
    from daecore.storage.index.errors import SchemaMismatchError

    path, _, _ = generation
    with closing(connections.open_db(path, encryption_key=KEY)) as conn:
        ids = [row[0] for row in conn.execute('SELECT atom_id FROM search_atoms ORDER BY atom_id')]
        conn.execute('UPDATE chunk_search_atoms SET atom_id=? WHERE atom_id=?', (ids[0], ids[1]))
        with pytest.raises(SchemaMismatchError, match='shared search identity'):
            verify_payloads(conn)


def test_empty_catalog_removal_waits_for_idle_handles_and_retries(generation):
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.index.shared_cleanup import remove_empty_catalog

    path, catalog_path, _ = generation
    path.unlink()
    with SharedObjects(catalog_path, KEY) as idle:
        _drain(idle)
        assert not remove_empty_catalog(catalog_path, KEY)
        identity = idle.identity
    different = ('0' if identity[0] != '0' else '1') + identity[1:]
    with pytest.raises(SchemaMismatchError, match='changed identity'):
        remove_empty_catalog(catalog_path, KEY, expected_identity=different)
    assert remove_empty_catalog(catalog_path, KEY, expected_identity=identity)
    assert not catalog_path.exists()
    assert not catalog_path.with_name(catalog_path.name + '.roots').exists()


def test_damaged_descriptor_can_move_without_losing_registered_payloads(generation):
    from daecore.storage.index.shared_generations import protect_index_move

    path, catalog_path, identity = generation
    destination = path.with_name(path.name + '.quarantined')
    path.write_bytes(b'damaged descriptor')
    with protect_index_move(path, destination):
        path.rename(destination)
    with SharedObjects(catalog_path, KEY) as catalog:
        files = {row[0] for row in catalog._conn.execute('SELECT path FROM root_files WHERE root=?', (identity,))}
        assert destination.name in files
        with catalog.root(identity) as reader:
            assert reader.read([hashlib.sha256(b'retained evidence').digest()]) == [b'retained evidence']


def test_relocated_home_preserves_generation_and_rollback_bindings(generation, tmp_path):
    import shutil

    path, catalog_path, _ = generation
    snapshot = path.parent / 'work' / 'rollback.db'
    connections.snapshot_index_copy(path, snapshot)
    moved = tmp_path.with_name(tmp_path.name + '-relocated')
    shutil.move(str(tmp_path), str(moved))
    try:
        for relative in ('index.db', 'work/rollback.db'):
            with closing(connections.open_db_readonly(moved / relative, encryption_key=KEY, allow_wal=True)) as conn:
                verify_payloads(conn)
        with SharedObjects(moved / catalog_path.name, KEY) as catalog:
            _drain(catalog)
            assert catalog._conn.execute('SELECT count(*) FROM roots').fetchone()[0] == 2
    finally:
        # Return ownership to pytest's fixture directory for ordinary cleanup.
        shutil.move(str(moved), str(tmp_path))


def test_sealed_update_snapshot_keeps_its_payloads_after_source_retirement(generation):
    from daecore.storage.index.snapshots import protect_snapshot_move, snapshot_family

    path, catalog_path, _ = generation
    staging = path.parent / 'recovery' / '.preimage-stage'
    final = staging.with_name('preimage')
    items = snapshot_family(path, staging / 'index')
    with protect_snapshot_move(staging, final, items=items):
        staging.rename(final)
    path.unlink()
    with SharedObjects(catalog_path, KEY) as catalog:
        _drain(catalog)
        assert catalog._conn.execute('SELECT count(*) FROM roots').fetchone()[0] == 1
    with closing(connections.open_db_readonly(final / 'index' / path.name, encryption_key=KEY, allow_wal=True)) as conn:
        verify_payloads(conn)


def test_damaged_descriptor_does_not_pin_unrelated_roots(generation):
    path, catalog_path, _ = generation
    obsolete = path.with_name('obsolete.db')
    connections.snapshot_index_copy(path, obsolete)
    obsolete.unlink()
    path.write_bytes(b'damaged descriptor')
    with SharedObjects(catalog_path, KEY) as catalog:
        failures = []
        for _ in range(3):
            failures.extend(collect_roots(catalog, KEY).failures)
        assert failures and all(item[0].resolve() == path for item in failures)
        assert catalog._conn.execute('SELECT count(*) FROM roots').fetchone()[0] == 1
        assert catalog._conn.execute('SELECT count(*) FROM objects').fetchone()[0] > 0


@pytest.mark.parametrize('failure', ['corrupt_first', 'missing_key', 'second_export'])
def test_rollback_preparation_failure_keeps_every_live_generation(generation, monkeypatch, failure):
    from daecore.storage.database import EncryptedDbUnavailable
    from daecore.storage.index import snapshots as index_snapshots

    first, _, _ = generation
    second = first.with_name('second.db')
    connections.snapshot_index_copy(first, second)
    directory = first.parent / 'rollback'
    items = index_snapshots.snapshot_family(first, directory) + index_snapshots.snapshot_family(second, directory)
    before = {path: path.read_bytes() for path in (first, second)}
    if failure == 'corrupt_first':
        (directory / first.name).write_bytes(b'damaged rollback member')
    elif failure == 'missing_key':
        def unavailable(**kw):
            raise index_key.IndexKeyUnavailable('key temporarily unavailable')

        monkeypatch.setattr(index_key, 'key_for_open', unavailable)
    else:
        copy = index_snapshots.snapshot_index_copy

        def fail_second(source, target, *, source_snapshot):
            if source.name == second.name:
                raise OSError('second export failed')
            return copy(source, target, source_snapshot=source_snapshot)

        monkeypatch.setattr(index_snapshots, 'snapshot_index_copy', fail_second)
    expected = {'corrupt_first': EncryptedDbUnavailable, 'missing_key': index_key.IndexKeyUnavailable, 'second_export': OSError}[failure]
    with pytest.raises(expected):
        index_snapshots.restore_families(items, directory)
    assert all(path.read_bytes() == content for path, content in before.items())


@pytest.mark.parametrize('journal_mode', ['delete', 'wal'])
def test_rollback_preserves_snapshot_and_relocates_shared_bindings(generation, journal_mode):
    from daecore.storage.database import open_encrypted_db
    from daecore.storage.index.snapshots import restore_families, snapshot_family

    path, catalog_path, _ = generation
    directory = path.parent / 'deep' / 'recovery' / 'snapshot'
    items = snapshot_family(path, directory)
    # Saved snapshots may use either journal mode. Opening one for export
    # must not rewrite its header and invalidate the recovery evidence.
    with closing(open_encrypted_db(directory / path.name, KEY)) as saved:
        assert saved.execute(f'PRAGMA journal_mode={journal_mode}').fetchone()[0] == journal_mode
    before = {member.name: member.read_bytes() for member in directory.iterdir() if member.is_file()}
    restore_families(items, directory)
    assert {member.name: member.read_bytes() for member in directory.iterdir() if member.is_file()} == before
    with SharedObjects(catalog_path, KEY) as catalog:
        _drain(catalog)
    with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True)) as conn:
        verify_payloads(conn)


def test_missing_catalog_still_allows_rebuild_metadata(generation):
    from daecore.retrieval.build.pipeline import _open_serving_cache

    path, catalog_path, _ = generation
    catalog_path.unlink()
    with closing(_open_serving_cache(path)) as conn:
        assert conn.payloads is None
        assert conn.execute('SELECT count(*) FROM chunks').fetchone()[0] == 2


@pytest.mark.usefixtures('artifact_prune_authority')
@pytest.mark.parametrize('rotation', [0, 1, 2])
def test_a_slow_catalog_cannot_starve_the_catalogs_after_it(tmp_path, monkeypatch, rotation):
    from daecore.storage.index import pointer, shared_cleanup

    catalogs = [tmp_path / f'index.db.objects-{letter * 32}.enc' for letter in 'abc']
    served = []

    def first_spends_its_whole_share(path, _key, *, deadline=None):
        served.append(path)
        if len(served) == 1:
            time.sleep(max(0.0, deadline - time.monotonic()))
        return True

    monkeypatch.setattr(index_key, 'key_for_open', lambda **_: KEY)
    monkeypatch.setattr(pointer, 'catalog_paths', lambda _base: iter(catalogs))
    monkeypatch.setattr(shared_cleanup, 'rotation_start', lambda count: rotation % count)
    monkeypatch.setattr(shared_cleanup, 'remove_empty_catalog', first_spends_its_whole_share)

    outcomes = list(shared_cleanup.collect_shared_storage(tmp_path / 'index.db', seconds=0.3))

    assert served == catalogs[rotation:] + catalogs[:rotation]
    assert [outcome.status for outcome in outcomes] == ['removed'] * 3
