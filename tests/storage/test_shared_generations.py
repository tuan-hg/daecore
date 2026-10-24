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
from daecore.storage.index.payloads import reference_batches, verify_payloads
from daecore.storage.index.shared_generations import collect_roots, sweep_retained_root
from daecore.storage.index.shared_objects import SharedObjects
from tests.storage.test_search_atoms import _put

pytestmark = pytest.mark.ci

KEY = b'g' * 32


@pytest.mark.parametrize('residue', [b'', b'SQLite format 3\x00' + bytes(4096)])
def test_rejected_plain_candidate_cannot_block_cold_recovery(tmp_path, monkeypatch, residue):
    from daecore.storage.index.generations import quarantine_next_generation_candidate
    from daecore.storage.index.pointer import generation_path

    base = tmp_path / 'index.db'
    candidate = generation_path(base, 1)
    candidate.write_bytes(residue)
    monkeypatch.setattr(index_key, 'resolve_index_key', lambda **kw: KEY)
    moved = quarantine_next_generation_candidate(base)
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


@pytest.mark.usefixtures('artifact_prune_authority')
def test_blocked_retired_root_does_not_starve_later_payload_cleanup(generation, monkeypatch):
    from daecore.storage.index.shared_generations import collect_shared_storage

    path, catalog_path, serving_root = generation
    with SharedObjects(catalog_path, KEY) as catalog:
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
            outcomes = list(collect_shared_storage(path))
        assert catalog._conn.execute('SELECT 1 FROM roots WHERE id=?', (blocked,)).fetchone()
        assert catalog._conn.execute('SELECT 1 FROM roots WHERE id=?', (eligible,)).fetchone() is None
        assert any(item.status == 'failed' and 'scanner' in item.reason for item in outcomes)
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
    from daecore.storage.index.generations import (
        collect_generation_artifacts,
        commit_generation,
        prune_generations,
    )
    from daecore.storage.index.pointer import generation_path
    from daecore.storage.index.shared_generations import collect_shared_storage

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


def test_reclamation_retries_after_metadata_acknowledgement_fails(generation, monkeypatch):
    from daecore.storage import database

    path, catalog_path, identity = generation
    with closing(connections.open_db(path, encryption_key=KEY)) as conn:
        conn.execute("DELETE FROM chunks WHERE source_path='docs/remove.md'")
        conn.commit()
    opener = database.open_encrypted_db

    class FailedAcknowledgement:
        def __init__(self, connection):
            self.connection = connection

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def commit(self):
            raise OSError('interrupted after catalog collection')

    with SharedObjects(catalog_path, KEY) as catalog:
        with catalog.root(identity, exclusive=True) as root:
            with monkeypatch.context() as patch:
                patch.setattr(database, 'open_encrypted_db', lambda *a, **kw: FailedAcknowledgement(opener(*a, **kw)))
                with pytest.raises(OSError, match='after catalog'):
                    sweep_retained_root(root, [path], KEY)
            # An acknowledgement failure must not require the removed bytes
            # to exist on retry, or turn the safe interruption into a wedge.
            sweep_retained_root(root, [path], KEY)
        _drain(catalog)
    with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True)) as conn:
        assert conn.execute('SELECT count(*) FROM payload_withdrawals').fetchone()[0] == 0
        verify_payloads(conn)


def test_vector_table_replacement_releases_old_vectors(generation):
    path, catalog_path, _ = generation
    with closing(connections.open_db(path, encryption_key=KEY)) as conn:
        previous = {row[0] for row in conn.execute('SELECT embedding_ref FROM vec_chunks')}
        chunk_projection.recreate_vec_chunks(conn, embed_dim=4)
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
    from daecore.storage.index.shared_generations import remove_empty_catalog

    path, catalog_path, _ = generation
    path.unlink()
    with SharedObjects(catalog_path, KEY) as idle:
        _drain(idle)
        assert not remove_empty_catalog(catalog_path, KEY)
    assert remove_empty_catalog(catalog_path, KEY)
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
    snapshot_family(path, staging / 'index')
    with protect_snapshot_move(staging, final):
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
