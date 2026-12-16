"""Read-only database page evidence reaches saved status without granting cleanup."""
import hashlib
import json
import time
from types import SimpleNamespace

import pytest

from daecore import resources
from daecore.artifact_observation import ArtifactObservation, ObservationBudget
from daecore.backup.checkpoint.inventory import observe_managed
from daecore.daemon_process.database_observation import observe_databases
from daecore.daemon_process.resource_observation import collect_artifacts
from daecore.security.key_material import derive_index_key, derive_meta_key, resolve_master
from daecore.storage.index import chunk_projection, connections
from tests._helpers.checkpoints import seed_governed_state
from tests._helpers.sql_faults import exclusive_database

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _empty_observation():
    from daecore.resources.artifacts import build_observation

    return build_observation((), budget=ObservationBudget())


def _files(home):
    return {path: hashlib.sha256(path.read_bytes()).digest() for path in home.rglob('*')
            if path.is_file() and (path.suffix in {'.enc', '.sqlite3'} or path.name.endswith('-wal'))}


def test_background_page_evidence_preserves_files_and_uses_the_existing_census(tmp_path, monkeypatch):
    from daecore.storage import database

    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    master = bytes(resolve_master(home=home).key)
    seed_governed_state(home, master_key=master)
    config = SimpleNamespace(index_path=home / 'index.db')
    from contextlib import closing

    with closing(connections.open_db(config.index_path, encryption_key=derive_index_key(master))) as index:
        chunk_projection.init_schema(index, embed_dim=3)
        index.commit()
        catalog_path = index.payloads.catalog.path
    immutable = home / 'backups' / 'immutable.enc'
    immutable.parent.mkdir()
    immutable.write_bytes(b'immutable fixture is never opened for page collection')
    before = _files(home)
    statements, opened = [], []
    open_database = database.open_encrypted_db

    def observed(path, key, **kwargs):
        assert kwargs['mode'] == 'recovery-ro'
        opened.append(path)
        connection = open_database(path, key, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(database, 'open_encrypted_db', observed)
    metadata = collect_artifacts(config, home, checkpoint_observer=observe_managed).observation
    value = observe_databases(config, home, metadata)
    assert value['state'] == 'available', value['issues']
    assert immutable not in opened and opened
    assert not any('wal_checkpoint' in sql.lower() or sql.lower().startswith(('insert ', 'delete ', 'update ', 'vacuum'))
                   for sql in statements)
    assert all(hashlib.sha256(path.read_bytes()).digest() == digest for path, digest in before.items())
    assert not (home / 'prune_audit.jsonl').exists()
    disk, measured = resources.measure_resources(
        (('Installation', home),), artifacts=tuple(ArtifactObservation.from_dict(row) for row in value['items']))
    value['items'] = [item.as_dict() for item in measured]
    data = {item.path: item.database for item in measured if item.database is not None}
    assert data[str(home / 'meta.enc')].reclamation == 'reuse-only'
    assert data[str(catalog_path)].reclamation == 'incremental'
    assert all(item.usage.page_size == 4096 and item.main.complete for item in data.values())
    assert data[str(catalog_path)].main.logical == catalog_path.stat().st_size
    assert data[str(catalog_path)].main.allocated is not None
    body = resources.encode_resources(disk=disk, hardware=[], artifacts=value)
    (home / resources.FILENAME).write_bytes(body)
    monkeypatch.setattr(database, 'open_encrypted_db', lambda *_args, **_kwargs: pytest.fail('foreground database read'))
    assert resources.read_resources(home)['artifacts']['items'] == value['items']


def test_cold_key_witness_and_page_reads_respect_the_observation_budget(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    master = bytes(resolve_master(home=home).key)
    seed_governed_state(home, master_key=master)
    config = SimpleNamespace(index_path=home / 'index.db')
    with exclusive_database(home / 'meta.enc', derive_meta_key(master)):
        started = time.monotonic()
        value = observe_databases(config, home, _empty_observation(), budget=ObservationBudget(seconds=.5))
        assert time.monotonic() - started < 1
        assert value['state'] == 'partial'
        meta, = value['items']
        assert meta['database']['usage'] is None and 'unavailable' in meta['database']['detail']
    recovered = observe_databases(config, home, _empty_observation())
    assert recovered['state'] == 'available' and recovered['items'][0]['database']['usage'] is not None


def test_a_read_that_runs_out_of_its_own_time_asks_for_the_census_again(tmp_path, monkeypatch):
    """Its limit is shorter than the census's, so the census alone cannot see it expire."""
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    master = bytes(resolve_master(home=home).key)
    seed_governed_state(home, master_key=master)
    config = SimpleNamespace(index_path=home / 'index.db')

    def expired(_connection):
        raise TimeoutError('encrypted database deadline expired')

    late = ObservationBudget(seconds=5)
    with monkeypatch.context() as slow:
        slow.setattr('daecore.daemon_process.database_observation.observe_pages', expired)
        assert observe_databases(config, home, _empty_observation(), budget=late)['state'] == 'partial'
    assert late.read_ran_late is True
    assert late.timed_out is False, 'one slow read must not stop the rest of the census'

    healthy = ObservationBudget(seconds=5)
    assert observe_databases(config, home, _empty_observation(), budget=healthy)['state'] == 'available'
    assert healthy.read_ran_late is False


@pytest.mark.parametrize('damage', ['free_pages', 'mode', 'allocation', 'old_record'])
def test_saved_database_evidence_is_strict_and_never_repaired_on_read(tmp_path, damage):
    from daecore.artifact_observation import ArtifactSize, DatabaseObservation
    from daecore.resources.artifacts import build_observation
    from daecore.sqlite_space import PageUsage

    artifact = ArtifactObservation(
        path=str(tmp_path / 'data.enc'), owner='databases', purpose='test', role='database', identity='test',
        compatibility_reason='page evidence only', retention_reason='saved data', next_action='retain',
        database=DatabaseObservation(PageUsage(4096, 10, 2, 0), 'reuse-only', 'retained',
                                     main=ArtifactSize(logical=40960, unique=40960, allocated=40960, shared=0, complete=True)),
    )
    disk, _ = resources.measure_resources(())
    value = json.loads(resources.encode_resources(disk=disk, hardware=[], artifacts=build_observation((artifact,), budget=ObservationBudget())))
    detail = value['artifacts']['items'][0]['database']
    if damage == 'free_pages':
        detail['usage']['free_pages'] = 11
    elif damage == 'mode':
        detail['reclamation'] = 'incremental'
    elif damage == 'allocation':
        detail['main']['allocated'] = -1
    else:
        value['schema'] = resources.RESOURCE_SCHEMA_VERSION - 1
    path = tmp_path / resources.FILENAME
    body = json.dumps(value).encode()
    path.write_bytes(body)
    assert resources.read_resources(tmp_path)['artifacts']['state'] == 'unavailable'
    assert path.read_bytes() == body


def test_unknown_database_allocation_is_never_recorded_as_zero(tmp_path):
    from daecore.artifact_observation import ArtifactSize, DatabaseObservation
    from daecore.resources.artifacts import build_observation
    from daecore.sqlite_space import PageUsage

    item = ArtifactObservation(
        path=str(tmp_path / 'data.enc'), owner='databases', purpose='page evidence', role='database', identity='test',
        compatibility_reason='not a schema check', retention_reason='saved data', next_action='retain',
        database=DatabaseObservation(PageUsage(4096, 10, 2, 0), 'reuse-only', 'retained',
                                     main=ArtifactSize(logical=40960, unique=40960)),
    )
    # status --json -v carries this record; an unmeasured allocation stays unknown, not zero.
    main = build_observation((item,), budget=ObservationBudget())['items'][0]['database']['main']
    assert main['logical'] == 40960 and main['allocated'] is None


def test_a_memory_store_is_reported_as_the_layout_it_has(tmp_path, monkeypatch):
    """A store an earlier version made names what will let it shrink."""
    from contextlib import closing

    from daecore.security.key_material import derive_project_key
    from daecore.storage.database import open_encrypted_db

    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    master = bytes(resolve_master(home=home).key)
    store = home / 'projects' / 'default' / 'store.enc'
    store.parent.mkdir(parents=True)

    def observed(layout):
        with closing(open_encrypted_db(store, derive_project_key(master, 'default'))) as connection:
            connection.execute(f'PRAGMA auto_vacuum={layout}')
            connection.execute('VACUUM')
        item, = observe_databases(SimpleNamespace(index_path=home / 'index.db'), home, _empty_observation())['items']
        return item['database']['reclamation'], item['database']['detail']

    assert observed('INCREMENTAL')[0] == 'incremental'
    reclamation, detail = observed('NONE')
    assert reclamation == 'reuse-only' and 'the next update rewrites this database once' in detail
