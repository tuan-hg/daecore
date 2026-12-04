"""Dated count observations and failure recovery through real storage."""
import time
from contextlib import closing, contextmanager
from types import SimpleNamespace

from daecore.status import inventory
from daecore.status.inventory import InventoryReader


def test_offline_count_stops_after_sqlite_interrupts(tmp_path, monkeypatch):
    from daecore.storage.index import chunk_projection, connections, hygiene_review

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    scopes = ['ws-alpha', 'ws-beta', 'ws-gamma']
    attempted = []
    count = hygiene_review.review_counts

    def interrupted(conn, workspace, **kwargs):
        attempted.append(workspace)
        if workspace == 'ws-beta':
            conn.set_progress_handler(lambda: 1, 1)
        return count(conn, workspace, **kwargs)

    monkeypatch.setattr(hygiene_review, 'review_counts', interrupted)
    with closing(connections.open_db(tmp_path / 'index.db')) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        observed = inventory.offline_review_counts(conn, scopes, scopes)
    assert attempted == ['ws-alpha', 'ws-beta']
    assert observed['ws-alpha'] == (0, {}, None)
    assert observed['ws-beta'] == observed['ws-gamma'] == (None, None, 'OperationalError')


def test_inventory_refresh_is_cached_then_recovers_from_a_real_store_failure(tmp_path, monkeypatch, canonical_store_authority):
    from daecore.config import load_config, packaged_authority_template_bytes
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.store import MemoryStore
    from tests._helpers.records import commit_test_records, make_record

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    (home / 'daecore.toml').write_bytes(packaged_authority_template_bytes())
    offset = [0.0]
    # Only the reader's refresh clock moves; storage keeps the real clock for
    # the deadlines it compares.
    monkeypatch.setattr(inventory, 'time', SimpleNamespace(monotonic=lambda: time.monotonic() + offset[0]))
    calls = []
    count = CanonicalDatabase.inventory_counts

    def counted(database, **kwargs):
        calls.append(True)
        return count(database, **kwargs)

    monkeypatch.setattr(CanonicalDatabase, 'inventory_counts', counted)
    with closing(MemoryStore(load_config())) as writer, closing(InventoryReader()) as observer:
        commit_test_records(writer.database, [make_record('first memory')])
        first = observer.sample()
        assert first['memory']['state'] == 'available', first['memory']
        assert first['memory']['data']['usable'] == 1
        commit_test_records(writer.database, [make_record('later memory')])
        for _ in range(10):
            offset[0] += 1
            assert observer.sample() == first
        assert len(calls) == 1
        offset[0] += 21
        refreshed = observer.sample()
        assert refreshed['memory']['data']['usable'] == 2 and len(calls) == 2
        # A damaged consent authority cannot turn real imported eligibility
        # into a made-up zero. Retain the older observation and name its age.
        from daecore.memory.consent import consent_path

        consent_path().write_text('{broken', encoding='utf-8')
        offset[0] += 31
        failed = observer.sample()
        assert failed['memory']['state'] == 'retained'
        assert failed['memory']['data'] == refreshed['memory']['data']
        assert failed['memory']['observed_at'] == refreshed['memory']['observed_at']
        assert failed['corpus']['state'] == 'available'
        consent_path().unlink()
        offset[0] += 31
        assert observer.sample()['memory']['state'] == 'available'
    assert len(calls) == 3


def test_a_count_that_runs_out_of_time_is_marked_for_a_rerun(tmp_path, monkeypatch, canonical_store_authority):
    from daecore.config import load_config, packaged_authority_template_bytes
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.store import MemoryStore
    from tests._helpers.records import commit_test_records, make_record

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    (home / 'daecore.toml').write_bytes(packaged_authority_template_bytes())
    count = CanonicalDatabase.inventory_counts
    # The real deadline, already spent: the snapshot's own time limit stops the count.
    monkeypatch.setattr(CanonicalDatabase, 'inventory_counts',
                        lambda database, **kwargs: count(database, **{**kwargs, 'timeout_seconds': 0}))
    with closing(MemoryStore(load_config())) as writer, closing(InventoryReader()) as observer:
        commit_test_records(writer.database, [make_record('first memory')])
        memory = observer.sample()['memory']
    assert memory['state'] == 'unavailable' and memory['data'] is None
    assert memory['interrupted'] is True, memory['error']


@contextmanager
def _status_store(tmp_path, monkeypatch, memories: int = 1):
    """A store holding some memories, and the status reader that counts them."""
    from daecore.config import load_config, packaged_authority_template_bytes
    from daecore.memory.store import MemoryStore
    from tests._helpers.records import commit_test_records, make_record

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    (home / 'daecore.toml').write_bytes(packaged_authority_template_bytes())
    with closing(MemoryStore(load_config())) as writer, closing(InventoryReader()) as observer:
        commit_test_records(writer.database, [make_record(f'memory {n}') for n in range(memories)])
        yield writer, observer


def test_status_counts_memories_without_proving_every_row(tmp_path, monkeypatch, canonical_store_authority):
    """Proving every row takes seconds on a large store, and Doctor's checks do it."""
    from daecore import sqlite_identity

    proofs = []
    with _status_store(tmp_path, monkeypatch) as (_writer, observer):
        monkeypatch.setattr(sqlite_identity, 'require_database_integrity', proofs.append)
        memory = observer.sample()['memory']
    assert memory['state'] == 'available', memory
    assert memory['data']['usable'] == 1
    assert proofs == []


def test_status_still_refuses_a_store_of_another_schema(tmp_path, monkeypatch, canonical_store_authority):
    with _status_store(tmp_path, monkeypatch) as (writer, observer):
        connection = writer.database._connection()
        connection.execute("UPDATE daecore_meta SET value='999' WHERE key='encrypted_schema_version'")
        connection.commit()
        memory = observer.sample()['memory']
    assert memory['state'] == 'unavailable' and memory['data'] is None
    assert 'store=999' in memory['error'], memory['error']


def test_a_first_count_outlasts_a_watch_refresh(tmp_path, monkeypatch, canonical_store_authority):
    """Each ``status`` run is a new process with only one read, so a count of a large
    store that outlasts a watch's refresh must still finish, or it would fail every run."""
    from daecore.memory.canonical.database import CanonicalDatabase

    snapshot = CanonicalDatabase.metadata_snapshot

    @contextmanager
    def slow_snapshot(database, **options):
        with snapshot(database, **options) as connection:
            time.sleep(2.2)  # Longer than a later read's whole budget, as counting a large store takes.
            yield connection

    # Enough rows that the count runs long enough for SQLite to check the time limit.
    with _status_store(tmp_path, monkeypatch, memories=100) as (_writer, observer):
        monkeypatch.setattr(CanonicalDatabase, 'metadata_snapshot', slow_snapshot)
        memory = observer.sample()['memory']
    assert memory['state'] == 'available', memory
    assert memory['data']['usable'] == 100


def test_corpus_counts_files_per_workspace_and_refuses_damaged_publication(tmp_path, monkeypatch):
    import json
    from dataclasses import replace

    from daecore.status.inventory import read_corpus_inventory
    from daecore.storage.index import chunk_projection, connections
    from daecore.storage.index.pointer import generation_activation_marker, pointer_path
    from daecore.workspace.registry import (
        WorkspaceEntry,
        load_registry,
    )
    from tests._helpers.chunks import projected_chunk
    from tests._helpers.workspace_registry import register_workspace, save_registry

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    base = tmp_path / 'index.db'
    assert read_corpus_inventory()['files'] == 0
    for workspace in ('ws-one', 'ws-two'):
        register_workspace(WorkspaceEntry(workspace, workspace, str(tmp_path / workspace)))
    with closing(connections.open_db(base)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        for number, (workspace, path) in enumerate([
            ('ws-one', 'README.md'), ('ws-one', 'README.md'), ('ws-two', 'README.md'),
        ]):
            chunk_projection.insert_chunk(
                conn, chunk=projected_chunk(f'passage {number}', workspace_id=workspace, source_path=path),
                embedding=[1.0, 0.0, 0.0], now_epoch=1,
            )
        conn.commit()
    result = read_corpus_inventory()
    assert result['chunks'] == 3 and result['files'] == 2
    assert result['workspaces'][0] == {
        'workspace_id': 'ws-one', 'files': 1, 'chunks': 2,
        'state_counts': None,
    }
    with closing(InventoryReader()) as observer:
        first = observer.sample()
        assert first['corpus']['data']['files'] == 2
        # Once generations are activated, an unusable pointer cannot report
        # an empty installation or reuse the still-existing base database.
        generation_activation_marker(base).write_text(json.dumps({'schema': 1}), encoding='utf-8')
        pointer_path(base).write_text('{broken', encoding='utf-8')
        observer._next_refresh = 0
        failed = observer.sample()
        assert failed['corpus']['state'] == 'retained'
        assert failed['corpus']['data'] == first['corpus']['data']
        assert failed['corpus']['observed_at'] == first['corpus']['observed_at']
        # Once visibility changes, the failed refresh can no longer lend its old count.
        registry = load_registry()
        save_registry(replace(registry, workspaces=tuple(
            replace(entry, availability='missing') if entry.workspace_id == 'ws-one' else entry
            for entry in registry.workspaces)))
        hidden = observer.sample()['corpus']
        assert (hidden['state'], hidden['data']) == ('unavailable', None)
        save_registry(registry)
        generation = base.with_name('index.db.gen-0001')
        base.rename(generation)
        pointer_path(base).write_text(json.dumps({
            'schema': 1, 'generation': 1, 'filename': generation.name, 'created_at': 1,
        }), encoding='utf-8')
        observer._next_refresh = 0
        recovered = observer.sample()['corpus']
        assert recovered['state'] == 'available'
        assert recovered['data']['generation'] == 1 and recovered['data']['files'] == 2
