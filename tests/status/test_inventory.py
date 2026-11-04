"""Dated count observations and failure recovery through real storage."""
import time
from contextlib import closing
from types import SimpleNamespace

from daecore.status import inventory
from daecore.status.inventory import InventoryReader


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


def test_a_first_count_outlasts_the_store_proof_that_later_reads_skip(tmp_path, monkeypatch, canonical_store_authority):
    """Each ``status`` run is a new process, so a first read that cannot finish
    proving the store would fail on every run, and a rerun could never help."""
    from daecore.config import load_config, packaged_authority_template_bytes
    from daecore.memory.canonical import store_schema
    from daecore.memory.store import MemoryStore
    from tests._helpers.records import commit_test_records, make_record

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    (home / 'daecore.toml').write_bytes(packaged_authority_template_bytes())
    validate = store_schema.validate_encrypted_schema

    def slow_proof(connection):
        time.sleep(2.2)  # Longer than a later read's whole budget, as a large store takes.
        validate(connection)

    with closing(MemoryStore(load_config())) as writer, closing(InventoryReader()) as observer:
        commit_test_records(writer.database, [make_record('first memory')])
        monkeypatch.setattr(store_schema, 'validate_encrypted_schema', slow_proof)
        memory = observer.sample()['memory']
    assert memory['state'] == 'available', memory
    assert memory['data']['usable'] == 1


def test_corpus_counts_files_per_workspace_and_refuses_damaged_publication(tmp_path, monkeypatch):
    import json

    from daecore.status.inventory import read_corpus_inventory
    from daecore.storage.index import chunk_projection, connections
    from daecore.storage.index.pointer import generation_activation_marker, pointer_path
    from tests._helpers.chunks import projected_chunk

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    base = tmp_path / 'index.db'
    assert read_corpus_inventory()['files'] == 0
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
        generation = base.with_name('index.db.gen-0001')
        base.rename(generation)
        pointer_path(base).write_text(json.dumps({
            'schema': 1, 'generation': 1, 'filename': generation.name, 'created_at': 1,
        }), encoding='utf-8')
        observer._next_refresh = 0
        recovered = observer.sample()['corpus']
        assert recovered['state'] == 'available'
        assert recovered['data']['generation'] == 1 and recovered['data']['files'] == 2
