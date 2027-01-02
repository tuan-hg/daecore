"""Cross-generation payload ownership, durable reuse and safe retirement."""
from __future__ import annotations

import hashlib
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from daecore._exclusive_lock import LockHeldError, acquire_lease
from daecore.storage.database import DB_DATABASE_ERRORS, open_encrypted_db
from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.shared_cleanup import collect_roots
from daecore.storage.index.shared_collection import collect
from daecore.storage.index.shared_objects import SharedObjects

KEY = bytes(range(32))


@pytest.fixture
def catalog(tmp_path):
    with SharedObjects(tmp_path / 'payloads.enc', KEY, create=True) as value:
        yield value


def _counts(catalog):
    return tuple(catalog._conn.execute(f'SELECT count(*) FROM {name}').fetchone()[0]
                 for name in ('roots', 'root_objects', 'objects'))


def _root(catalog):
    with catalog.create_root() as root:
        return root.identity


def _catalog_statements(monkeypatch):
    from daecore.storage.index import shared_objects

    statements = []
    opener = shared_objects.open_encrypted_db

    def traced(*args, **kwargs):
        conn = opener(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(shared_objects, 'open_encrypted_db', traced)
    return statements


def test_reopening_checks_the_current_catalog_definitions_in_one_read(catalog, monkeypatch):
    statements = _catalog_statements(monkeypatch)
    # Equivalent SQL may have different spelling. A same-named index over other columns is a fault.
    with closing(open_encrypted_db(catalog.path, KEY)) as writer:
        writer.execute('DROP INDEX retired_roots')
        writer.execute('CREATE INDEX retired_roots ON roots ( retired , id )')
        writer.commit()
        with SharedObjects(catalog.path, KEY) as reopened:
            assert reopened.identity == catalog.identity
        definitions = [sql for sql in statements if 'FROM SQLITE_MASTER' in sql.upper()]
        # SQLite lets a trigger and a table share a name. Both definitions count.
        writer.execute('CREATE TRIGGER roots AFTER INSERT ON objects BEGIN SELECT 1; END')
        writer.commit()
        with pytest.raises(SchemaMismatchError, match='catalog layout'):
            SharedObjects(catalog.path, KEY)
        writer.execute('DROP TRIGGER roots')
        writer.execute('DROP INDEX retired_roots')
        writer.execute('CREATE INDEX retired_roots ON roots (id)')
        writer.commit()
        with pytest.raises(SchemaMismatchError, match='catalog layout'):
            SharedObjects(catalog.path, KEY)
    assert len(definitions) == 1, definitions


@pytest.mark.parametrize('undo', [True, False])
def test_publication_settles_only_the_references_it_acquired(catalog, undo):
    operation = 'c' * 32
    with catalog.create_root() as other, catalog.create_root() as target:
        other_text, = other.texts(['already protected elsewhere'])
        kept_text, = target.texts(['already protected here'])
        # The bytes already exist, but allocating an exact-text id is new.
        raw, = other.put([b'previously only bytes'])
        with target.track_acquisitions(operation):
            reused, kept, added, converted = target.texts([
                'already protected elsewhere', 'already protected here', 'new text', 'previously only bytes',
            ])
            assert reused == other_text and kept == kept_text
        unrelated, = target.put([b'later independent acquisition'])
        for _ in range(2):
            catalog.settle_acquisitions(operation, target.identity, undo=undo)
        assert other.read([bytes.fromhex(other_text[1]), raw]) == [b'already protected elsewhere', b'previously only bytes']
        assert target.read([bytes.fromhex(kept[1]), unrelated]) == [b'already protected here', b'later independent acquisition']
        with closing(open_encrypted_db(catalog.path, KEY, mode='recovery-ro')) as db:
            for column, table, value, present in (
                ('digest', 'objects', added[1], not undo),
                ('digest', 'text_atoms', converted[1], not undo),
                ('digest', 'text_atoms', other_text[1], True),
            ):
                row = db.execute(f'SELECT 1 FROM {table} WHERE {column}=?', (bytes.fromhex(value),)).fetchone()
                assert bool(row) == present
            members = {bytes(digest).hex() for digest, in db.execute(
                'SELECT digest FROM root_objects WHERE root=?', (target.identity,))}
            expected = {kept[1], unrelated.hex()}
            assert members == (expected if undo else expected | {added[1], reused[1], converted[1]})
            assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name='publication_acquisitions'").fetchone()


def test_a_failed_acquisition_record_aborts_the_payload_and_membership(catalog):
    operation = 'b' * 32
    with catalog.create_root() as root, root.track_acquisitions(operation):
        with closing(open_encrypted_db(catalog.path, KEY)) as probe:
            probe.execute("CREATE TRIGGER refuse_membership_proof BEFORE INSERT ON publication_acquisitions "
                          "WHEN NEW.kind='membership' BEGIN SELECT RAISE(ABORT,'proof unavailable'); END")
            probe.commit()
            with pytest.raises(DB_DATABASE_ERRORS, match='proof unavailable'):
                root.put([b'committed only together'])
            for table in ('objects', 'root_objects', 'publication_acquisitions'):
                assert not probe.execute(f'SELECT 1 FROM {table}').fetchone()


def test_creation_lease_protects_an_unpublished_descriptor(catalog, tmp_path):
    descriptor = tmp_path / 'not-yet-published.db'
    with catalog.create_root(descriptor) as root:
        references = root.put([b'prepared before metadata'])
        with SharedObjects(catalog.path, KEY) as collector:
            assert collect_roots(collector, KEY).retired == 0
            assert collect(collector, root.identity) is None
        assert root.read(references) == [b'prepared before metadata']
    # The next pass wraps its cursor and inspects the now-idle root.
    result = collect_roots(catalog, KEY)
    assert (result.retired, result.references_removed, result.roots_removed) == (1, 1, 1)
    assert _counts(catalog) == (0, 0, 0)


def test_descriptor_copy_acquires_its_text_and_vector_references_in_one_commit(tmp_path, monkeypatch):
    from daecore.storage.index import chunk_projection, connections, index_copy
    from daecore.storage.index.payloads import verify_payloads
    from tests._helpers.chunks import projected_chunk

    base = tmp_path / 'index.db'
    with closing(connections.open_db(base)) as writer:
        chunk_projection.init_schema(writer, embed_dim=3)
        chunk_projection.insert_chunk(writer, chunk=projected_chunk('Exact payload'),
                                      embedding=[1., 0., 0.], now_epoch=1)
        writer.commit()
    statements = _catalog_statements(monkeypatch)
    copied = index_copy.copy_index(base, base.with_name('copied.db'))
    transactions = []
    inserts = 0
    for sql in statements:
        if sql.startswith('INSERT OR IGNORE INTO root_objects'):
            inserts += 1
        elif sql == 'COMMIT' and inserts:
            transactions.append(inserts)
            inserts = 0
    assert len(transactions) == 1
    with closing(connections.open_db_readonly(copied)) as conn:
        verify_payloads(conn)


def test_references_are_linked_all_together_or_not_at_all(catalog):
    with catalog.create_root() as source, catalog.create_root() as target:
        first, second = source.put([b'first payload', b'second payload'])
        statements = []
        catalog._conn.set_trace_callback(statements.append)
        try:
            target.link([])
            assert not statements
            with pytest.raises(SchemaMismatchError, match='missing'):
                target.link([first, bytes(32)])
            with pytest.raises(SchemaMismatchError, match='missing'):
                target.read([first])
            statements.clear()
            target.link([first, second, first])
            assert statements.count('COMMIT') == 1
            assert target.read([second, first]) == [b'second payload', b'first payload']
        finally:
            catalog._conn.set_trace_callback(None)


def _entries(catalog, root) -> list[tuple]:
    return [tuple(row) for row in catalog._conn.execute(
        'SELECT digest,pending FROM root_objects WHERE root=? ORDER BY digest', (root.identity,))]


@pytest.mark.parametrize('rows', [1, 3, 4096])
def test_a_root_takes_over_every_entry_of_another_as_it_stands(catalog, monkeypatch, rows):
    from daecore.storage.index import shared_root

    monkeypatch.setattr(shared_root, '_SHARE_ROWS', rows)
    with catalog.create_root() as source, catalog.create_root() as other, catalog.create_root() as target:
        references = source.put([b'payload %d' % number for number in range(10)])
        other.put([b'payload %d' % number for number in range(5, 15)])
        target.put([b'payload 3'])
        catalog._conn.execute('UPDATE root_objects SET pending=0 WHERE root=? AND digest>?', (source.identity, sorted(references)[4]))
        catalog._conn.commit()
        target.share_protection(source.identity)
        assert [key for key, _ in _entries(catalog, target)] == sorted(references)
        mine = hashlib.sha256(b'payload 3').digest()
        assert [row for row in _entries(catalog, target) if row[0] != mine] == [row for row in _entries(catalog, source) if row[0] != mine]
        assert len(_entries(catalog, other)) == 10
        assert catalog._conn.execute('PRAGMA foreign_keys').fetchone()[0] == 1


def test_a_long_takeover_frees_the_catalog_between_holds(catalog, monkeypatch):
    """Other catalog writers wait at most 5 s, so a long copy commits in turns and pauses between them."""
    from daecore.storage.index import shared_root

    with catalog.create_root() as source, catalog.create_root() as target:
        source.put([b'payload %d' % number for number in range(5)])
        events = []

        class Clock:
            """Every batch outlasts a hold."""

            @staticmethod
            def monotonic():
                events.append('read')
                return events.count('read') * shared_root._SHARE_HOLD_SECONDS

            @staticmethod
            def sleep(seconds):
                events.append(seconds)
                with closing(open_encrypted_db(catalog.path, KEY)) as writer:
                    writer.execute('PRAGMA busy_timeout=0')
                    writer.execute('BEGIN IMMEDIATE')

        statements = []
        catalog._conn.set_trace_callback(statements.append)
        try:
            with monkeypatch.context() as patched:
                patched.setattr(shared_root, 'time', Clock)
                patched.setattr(shared_root, '_SHARE_ROWS', 2)
                target.share_protection(source.identity)
        finally:
            catalog._conn.set_trace_callback(None)
        assert statements.count('COMMIT') == 3 and events.count(shared_root._SHARE_YIELD_SECONDS) == 2
        assert _entries(catalog, target) == _entries(catalog, source)


def test_a_takeover_reads_only_the_index_that_it_changes(catalog):
    """In an index of a million passages, each other page cost a read from the disk."""
    from daecore.storage.index import shared_root

    for statement, values in ((shared_root._SHARE_EDGE, (b'', 'a' * 32, 5)),
                              (shared_root._SHARE_ENTRIES, ('b' * 32, 'a' * 32, b'', b'x', 'a' * 32))):
        plan = [row[3] for row in catalog._conn.execute('EXPLAIN QUERY PLAN ' + statement, values)]
        assert all('USING COVERING INDEX' in step for step in plan if step.startswith(('SEARCH', 'SCAN'))), plan
        assert not [step for step in plan if 'TEMP B-TREE' in step]
    catalog._conn.rollback()


def test_process_death_during_root_allocation_leaves_collectible_ownership(catalog):
    script = '''
import os, sys
from pathlib import Path
from daecore.storage.index import shared_objects
original = shared_objects.publish_bytes
def die_after_publish(*args, **kwargs):
    original(*args, **kwargs)
    os._exit(73)
shared_objects.publish_bytes = die_after_publish
with shared_objects.SharedObjects(Path(sys.argv[1]), bytes(range(32))) as catalog:
    with catalog.create_root():
        raise AssertionError('process death was not injected')
'''
    result = subprocess.run([sys.executable, '-c', script, str(catalog.path)], capture_output=True, timeout=20)
    assert result.returncode == 73, result.stderr.decode(errors='replace')
    assert len(list(catalog._root_directory.glob('????????????????????????????????.lock'))) == 1
    assert _counts(catalog) == (0, 0, 0)
    collect_roots(catalog, KEY)
    assert [path.name for path in catalog._root_directory.iterdir()] == ['catalog.lock']


def test_busy_unpublished_witness_does_not_pin_the_selection_cursor(catalog):
    from daecore._atomic_file import publish_bytes

    # This is the exact crash state after witness publication and before the
    # catalog row commits. Its native lease represents a still-active creator.
    pending = '0' * 32
    witness = catalog.root_path(pending)
    publish_bytes(witness, catalog._witness(pending))
    ready = _root(catalog)
    with catalog.root(ready, exclusive=True) as root:
        root.put([b'eligible after the busy witness'])
        root.retire()

    with acquire_lease(witness, exclusive=False, create=False):
        assert collect_roots(catalog, KEY, limit=1).roots_removed == 0
        assert witness.exists()
        assert collect_roots(catalog, KEY, limit=1).roots_removed == 1
        assert catalog._conn.execute('SELECT 1 FROM roots WHERE id=?', (ready,)).fetchone() is None

    assert collect_roots(catalog, KEY, limit=1).roots_removed == 1
    assert not witness.exists()
    assert _counts(catalog) == (0, 0, 0)


def test_explicit_repair_restores_bytes_for_all_retained_owners(catalog):
    first, second = _root(catalog), _root(catalog)
    with catalog.root(first) as writer, catalog.root(second) as reader:
        reference = writer.put([b'correct bytes'])[0]
        reader.link([reference])
        trigger = catalog._conn.execute("SELECT sql FROM sqlite_master WHERE name='immutable_objects'").fetchone()[0]
        catalog._conn.execute('DROP TRIGGER immutable_objects')
        catalog._conn.execute('UPDATE objects SET data=? WHERE digest=?', (b'damaged', reference))
        catalog._conn.execute(trigger)
        catalog._conn.commit()
        with pytest.raises(SchemaMismatchError, match='identity'):
            reader.read([reference])
        assert writer.repair(b'correct bytes') == (reference, True)
        assert reader.read([reference]) == [b'correct bytes']
        assert writer.repair(b'correct bytes') == (reference, False)


def test_collection_releases_physical_pages_without_rewriting_live_objects(catalog):
    live_id = _root(catalog)
    with catalog.root(live_id) as live:
        references = live.put([b'live payload'])
    root = _root(catalog)
    with catalog.root(root) as owner:
        owner.put([bytes(range(256)) * 131072])
    catalog._conn.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
    before = catalog.path.stat().st_size
    with catalog.root(root, exclusive=True) as owner:
        owner.retire()
    collect(catalog, root)
    assert catalog._conn.execute('PRAGMA auto_vacuum').fetchone()[0] == 2
    # Each step stops after its own short budget; a loaded machine needs more of them.
    deadline = time.monotonic() + 10
    while (result := catalog.reclaim_space()).status != 'complete' and time.monotonic() < deadline:
        pass
    assert result.status == 'complete'
    assert catalog.path.stat().st_size < before // 2
    with catalog.root(live_id) as live:
        assert live.read(references) == [b'live payload']


def test_retired_root_collection_limits_payload_bytes_and_resumes(catalog):
    root_id = _root(catalog)
    with catalog.root(root_id) as root:
        root.put([bytes([i]) * (1 << 20) for i in range(16)])
    with catalog.root(root_id, exclusive=True) as root:
        root.retire()
    first = collect(catalog, root_id)
    assert first.references_removed == 8 and first.payload_bytes_removed == 8 << 20
    assert not first.root_removed
    second = collect(catalog, root_id)
    assert second.references_removed == 8 and second.root_removed
    assert _counts(catalog) == (0, 0, 0)


def test_oversized_object_defers_without_removing_its_protective_reference(catalog):
    from daecore.storage.index.shared_collection import CollectionDeferred

    root_id = _root(catalog)
    with catalog.root(root_id) as root:
        root.put([b'x' * ((32 << 20) + 1)])
    with catalog.root(root_id, exclusive=True) as root:
        root.retire()
    before = _counts(catalog)
    with pytest.raises(CollectionDeferred, match='bounded automatic collection size'):
        collect(catalog, root_id)
    assert _counts(catalog) == before
    cursor = catalog.root_path(root_id).with_suffix('.cursor')
    assert len(cursor.read_bytes()) == 16
    cursor.write_bytes(b'invalid')
    with pytest.raises(SchemaMismatchError, match='cursor'):
        collect(catalog, root_id)
    assert _counts(catalog) == before
    cursor.unlink()  # Lost progress repeats inspection; it cannot grant deletion.
    with pytest.raises(CollectionDeferred):
        collect(catalog, root_id)
    assert _counts(catalog) == before


@pytest.mark.parametrize('shared', [False, True])
def test_oversized_payload_does_not_block_small_cleanup_or_shared_reference_release(catalog, shared):
    large = b'x' * ((32 << 20) + 1)
    large_key = hashlib.sha256(large).digest()
    small = next(bytes([i]) for i in range(256) if hashlib.sha256(bytes([i])).digest() > large_key)
    retired, live = _root(catalog), _root(catalog)
    with catalog.root(retired) as root:
        refs = root.put([large, small])
    if shared:
        with catalog.root(live) as root:
            root.link(refs[:1])
    with catalog.root(retired, exclusive=True) as root:
        root.retire()
    step = collect(catalog, retired)
    assert step.references_removed == (2 if shared else 1) and step.payload_bytes_removed == 1
    assert step.root_removed is shared
    assert catalog._conn.execute('SELECT 1 FROM objects WHERE digest=?', (refs[1],)).fetchone() is None
    assert catalog._conn.execute('SELECT length(data) FROM objects WHERE digest=?', (refs[0],)).fetchone()[0] == len(large)
    if shared:
        with catalog.root(live) as root:
            assert root.read(refs[:1]) == [large]


def test_exact_payload_reuse_preserves_order_and_distinct_roots(catalog):
    current, candidate = _root(catalog), _root(catalog)
    text, vector, keyword = b'source passage', bytes(range(256)) * 3, b'keyword segment' * 200
    with catalog.root(current) as old, catalog.root(candidate) as new:
        references = old.put([text, vector, keyword, text])
        new.link(references)
        assert new.read([references[1], references[0], references[1]]) == [vector, text, vector]
        assert _counts(catalog) == (2, 6, 3)
    with catalog.root(current, exclusive=True) as old:
        old.retire()
    step = collect(catalog, current)
    assert (step.references_removed, step.payload_bytes_removed, step.root_removed) == (3, 0, True)
    with catalog.root(candidate) as new:
        assert new.read(references) == [text, vector, keyword, text]
    assert _counts(catalog) == (1, 3, 3)


def test_changed_bytes_do_not_overwrite_the_predecessor(catalog):
    first, second = _root(catalog), _root(catalog)
    with catalog.root(first) as old, catalog.root(second) as new:
        before = old.put([b'old vector'])
        after = new.put([b'new vector'])
        assert before != after
        assert old.read(before) == [b'old vector']
        assert new.read(after) == [b'new vector']
        with pytest.raises(SchemaMismatchError, match='missing shared data'):
            new.read(before)


def test_reader_lease_blocks_retirement_across_connections(catalog):
    root = _root(catalog)
    with catalog.root(root) as reader:
        references = reader.put([b'held by an old query'])
        with SharedObjects(catalog.path, KEY) as other:
            with pytest.raises(LockHeldError):
                with other.root(root, exclusive=True):
                    pytest.fail('an active reader was not protected')
            with other.root(root) as second:
                assert second.read(references) == [b'held by an old query']
        assert reader.read(references) == [b'held by an old query']
    with catalog.root(root, exclusive=True) as owner:
        owner.retire()
    with pytest.raises(SchemaMismatchError, match='retired'):
        with catalog.root(root):
            pytest.fail('a retired root admitted another reader')


def test_retirement_and_close_require_actual_lifetime_boundaries(catalog):
    root = _root(catalog)
    with catalog.root(root) as access:
        with pytest.raises(RuntimeError, match='exclusive'):
            access.retire()
        with pytest.raises(RuntimeError, match='leased'):
            catalog.close()
    with pytest.raises(RuntimeError, match='ended'):
        access.put([b'late write'])


def test_missing_link_rolls_back_the_whole_batch(catalog):
    first, second = _root(catalog), _root(catalog)
    with catalog.root(first) as source, catalog.root(second) as target:
        valid = source.put([b'existing'])
        with pytest.raises(SchemaMismatchError, match='missing'):
            target.link([*valid, b'?' * 32])
        assert _counts(catalog) == (2, 1, 1)


def test_collection_is_bounded_and_preserves_live_owners(catalog):
    first, second = _root(catalog), _root(catalog)
    data = [f'payload {n}'.encode() for n in range(7)]
    with catalog.root(first) as original, catalog.root(second) as retained:
        references = original.put(data)
        retained.link(references[::2])
    with catalog.root(first, exclusive=True) as original:
        original.retire()
    steps = [collect(catalog, first, limit=2) for _ in range(4)]
    assert [step.references_removed for step in steps] == [2, 2, 2, 1]
    assert sum(step.payload_bytes_removed for step in steps) == sum(len(payload) for payload in data[1::2])
    assert _counts(catalog) == (1, 4, 4)
    with catalog.root(second) as retained:
        assert retained.read(references[::2]) == data[::2]


def test_bad_batch_is_refused_before_writing(catalog):
    root = _root(catalog)
    with catalog.root(root) as access:
        for values in ([b'valid', 'wrong type'], [b'x'] * 513):
            with pytest.raises((ValueError, TypeError)):
                access.put(values)
        assert _counts(catalog) == (1, 0, 0)


def test_pool_is_encrypted_and_survives_reopen(catalog):
    root = _root(catalog)
    with catalog.root(root) as access:
        references = access.put([b'private passage'])
    with SharedObjects(catalog.path, KEY) as reopened, reopened.root(root) as reader:
        assert reader.read(references) == [b'private passage']
    with sqlite3.connect(catalog.path) as plain:
        with pytest.raises(sqlite3.DatabaseError):
            plain.execute('SELECT * FROM objects').fetchall()


def test_read_and_reuse_refuse_payload_identity_damage(catalog):
    root = _root(catalog)
    with catalog.root(root) as access:
        reference = access.put([b'original'])[0]
        conn = open_encrypted_db(catalog.path, KEY)
        try:
            conn.execute('DROP TRIGGER immutable_objects')
            conn.execute('UPDATE objects SET data=? WHERE digest=?', (b'corrupt', reference))
            conn.commit()
        finally:
            conn.close()
        with pytest.raises(SchemaMismatchError, match='identity'):
            access.read([reference])
        with pytest.raises(SchemaMismatchError, match='identity'):
            access.put([b'original'])


def test_document_payloads_are_private_until_committed_and_scoped_to_their_root(catalog):
    with catalog.create_root() as writer, catalog.create_root() as other:
        old = writer.put([b'existing keyword page'])
        with (SharedObjects(catalog.path, KEY, readonly=True) as reader,
              reader.root(writer.identity) as snapshot, ThreadPoolExecutor(max_workers=1) as worker):
            with writer.document_write() as document:
                writer.texts(['new text'], document=document)
                pages = writer.put([b'new keyword page'], document=document)
                # A native worker reads old and new pages on the writer while the owner waits for it.
                assert worker.submit(writer.read, old + pages).result() == [b'existing keyword page', b'new keyword page']
                assert snapshot.read(old) == [b'existing keyword page']
                with pytest.raises(SchemaMismatchError, match='missing shared data'):
                    snapshot.read(pages)
                with pytest.raises(RuntimeError, match='another or completed document'):
                    other.put([b'wrong root'], document=document)
            assert snapshot.read(pages) == [b'new keyword page']
            with pytest.raises(RuntimeError, match='another or completed document'):
                writer.texts(['another text'], document=document)


def test_concurrent_writers_share_one_exact_payload(catalog):
    roots = [_root(catalog) for _ in range(4)]

    def write(root):
        with SharedObjects(catalog.path, KEY) as other, other.root(root) as access:
            return access.put([b'one shared value'])

    with ThreadPoolExecutor(max_workers=4) as workers:
        result = list(workers.map(write, roots))
    assert result == [[hashlib.sha256(b'one shared value').digest()]] * 4
    assert _counts(catalog) == (4, 4, 1)


def test_missing_root_witness_never_becomes_empty_success(catalog):
    root = _root(catalog)
    catalog.root_path(root).unlink()
    with pytest.raises(SchemaMismatchError, match='ownership is missing'):
        with catalog.root(root):
            pytest.fail('a root without ownership was admitted')


def test_existing_unknown_database_is_not_initialized(tmp_path):
    path = tmp_path / 'unknown.enc'
    conn = open_encrypted_db(path, KEY)
    try:
        conn.execute('CREATE TABLE owned_elsewhere(id INTEGER PRIMARY KEY)')
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(SchemaMismatchError, match='layout'):
        SharedObjects(path, KEY, create=True)
    conn = open_encrypted_db(path, KEY, mode='recovery-ro')
    try:
        assert [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")] == ['owned_elsewhere']
    finally:
        conn.close()


def test_readonly_catalog_cannot_create_or_write(catalog):
    root = _root(catalog)
    with catalog.root(root) as writer:
        references = writer.put([b'committed before reading'])
    with SharedObjects(catalog.path, KEY, readonly=True) as readonly:
        assert readonly._conn.execute('PRAGMA query_only').fetchone()[0] == 1
        with readonly.root(root) as reader:
            assert reader.read(references) == [b'committed before reading']
            with pytest.raises(RuntimeError, match='read-only'):
                reader.put([b'forbidden'])
        with pytest.raises(RuntimeError, match='read-only'):
            with readonly.create_root():
                pass


def test_text_atom_numbers_survive_reordering_across_generations(catalog):
    first, second = _root(catalog), _root(catalog)
    with catalog.root(first) as original, catalog.root(second) as replacement:
        one = original.texts(['alpha', 'beta', 'alpha'])
        two = replacement.texts(['beta', 'new text', 'alpha'])
        assert one[0] == one[2] == two[2]
        assert one[1] == two[0]
        assert two[1][0] > one[1][0]
        assert _counts(catalog) == (2, 5, 3)


def test_text_allocation_cannot_outlive_its_root_lease(catalog):
    identity = _root(catalog)
    with catalog.root(identity) as root:
        root.texts(['held'])
    with pytest.raises(RuntimeError, match='lease has ended'):
        root.texts(['unprotected'])
    assert _counts(catalog) == (1, 1, 1)


@pytest.mark.parametrize('failure', ['unlink', 'lease_close'])
def test_failed_witness_removal_remains_retryable(catalog, monkeypatch, failure):
    from contextlib import contextmanager
    from pathlib import Path

    from daecore.storage.index import shared_collection

    root = _root(catalog)
    with catalog.root(root) as access:
        access.put([b'will be retired'])
    with catalog.root(root, exclusive=True) as access:
        access.retire()
    unlink = Path.unlink

    def held(path, *args, **kwargs):
        if path == catalog.root_path(root):
            raise PermissionError('scanner holds the root witness')
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        if failure == 'unlink':
            patch.setattr(Path, 'unlink', held)
        else:
            acquire = shared_collection.acquire_lease

            @contextmanager
            def failed_close(path, **kwargs):
                with acquire(path, **kwargs) as lease:
                    yield lease
                raise PermissionError('root lease close failed after collection')

            patch.setattr(shared_collection, 'acquire_lease', failed_close)
        step = collect(catalog, root)
        assert isinstance(step.error, PermissionError) and not step.root_removed
        assert step.references_removed == 1 and step.payload_bytes_removed == len(b'will be retired')
    assert _counts(catalog) == (1, 0, 0)
    assert collect(catalog, root).root_removed
    assert _counts(catalog) == (0, 0, 0)
    assert [path.name for path in catalog._root_directory.iterdir()] == ['catalog.lock']


def test_interruption_after_witness_removal_finishes_retirement(catalog):
    root = _root(catalog)
    with catalog.root(root, exclusive=True) as access:
        access.retire()
    catalog.root_path(root).unlink()
    assert collect(catalog, root).root_removed
    assert _counts(catalog) == (0, 0, 0)


@pytest.mark.parametrize('boundary', ['catalog', 'root'])
@pytest.mark.parametrize('expires', [False, True])
def test_shared_read_waits_for_cleanup_under_its_request_deadline(tmp_path, boundary, expires):
    from concurrent.futures import TimeoutError
    from threading import Event

    from daecore.request_deadline import RequestDeadline, RequestDeadlineExceeded, bind_deadline

    path = tmp_path / 'shared.enc'
    with SharedObjects(path, KEY, create=True) as catalog:
        with catalog.create_root() as root:
            root_id = root.identity
            references = root.put([b'kept evidence'])
        witness = catalog.root_path(root_id)
    if boundary == 'catalog':
        witness = witness.parent / 'catalog.lock'
    entered = Event()

    def read():
        with bind_deadline(RequestDeadline(time.perf_counter(), .05 if expires else 10)):
            entered.set()
            with SharedObjects(path, KEY, readonly=True) as reader, reader.root(root_id) as root:
                return root.read(references)

    with ThreadPoolExecutor(1) as workers:
        with acquire_lease(witness, exclusive=True, create=False):
            pending = workers.submit(read)
            assert entered.wait(2)
            if expires:
                with pytest.raises(RequestDeadlineExceeded):
                    pending.result(2)
            else:
                with pytest.raises(TimeoutError):
                    pending.result(5.1)
                assert not pending.done(), 'cleanup waiting was cut short by a fixed timeout'
        if not expires:
            assert pending.result(2) == [b'kept evidence']
    with SharedObjects(path, KEY, readonly=True) as reader, reader.root(root_id) as root:
        assert root.read(references) == [b'kept evidence']


@pytest.mark.parametrize('serving', [False, True])
@pytest.mark.usefixtures('canonical_store_authority', 'isolated_daemon_endpoint')
def test_fenced_projection_uses_one_descriptor_writer_and_no_catalog_housekeeping(tmp_path, monkeypatch, serving):
    from pathlib import Path

    from daecore.retrieval import rebuild
    from daecore.storage import database
    from daecore.storage.index import shared_cleanup
    from daecore.storage.index.pointer import logical_index_base
    from daecore.storage.index.shared_root import Root
    from daecore.transfer import index_additions
    from daecore.transfer.contracts import PUBLICATION_OPERATION_TYPE
    from daecore.workspace.registry import load_registry
    from tests._helpers.operation_authority import offline_store_operation
    from tests.transfer._harness import TransferHomes
    from tests.transfer.test_import_projection import publish_checked

    homes = TransferHomes(tmp_path)
    homes.seed_source(owned=1, imported=False)
    homes.prepare_destination()
    homes.seed_destination_record()
    with homes.receiving() as config, offline_store_operation(PUBLICATION_OPERATION_TYPE):
        if serving:
            rebuild.rebuild_index(config, load_registry(), cold=True, persist_workspace_availability=False)
        base = Path(config.index_path)
    opened = []
    called = []
    project = index_additions.project_additions
    open_db = database.open_encrypted_db

    def observe_open(path, *args, **kwargs):
        if logical_index_base(Path(path)) == base and kwargs.get('mode', 'active') == 'active':
            opened.append(Path(path))
        return open_db(path, *args, **kwargs)

    def observe_method(patch, owner, name):
        method = getattr(owner, name)
        def observe(self, *args, **kwargs):
            called.append(name)
            return method(self, *args, **kwargs)
        patch.setattr(owner, name, observe)

    def project_and_count(*args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(database, 'open_encrypted_db', observe_open)
            for name in ('protect_file', 'settle', 'retire'):
                observe_method(patch, Root, name)
            observe_method(patch, shared_cleanup, 'collection_candidates')
            return project(*args, **kwargs)

    monkeypatch.setattr(index_additions, 'project_additions', project_and_count)
    publish_checked(homes)
    assert called == []
    assert len(opened) == 1, opened
