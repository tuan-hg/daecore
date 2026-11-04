"""Native first-page contention belongs to the same budget as later reads."""
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

from daecore.storage.database import DB_OPERATIONAL_ERRORS
from tests._helpers.sql_faults import exclusive_database

KEY = b'd' * 32
# Under SQLite's five-second native wait, so a refusal this soon came from the budget.
BELOW_NATIVE_WAIT = 4.0


@pytest.mark.parametrize('surface', ['canonical', 'erasure'])
def test_authority_open_is_bounded_and_recovers(tmp_path, canonical_store_authority, surface):
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.canonical.erasure_ledger import ErasureAuthority, ErasureAuthorityError
    from daecore.security.key_material import derive_erasure_ledger_key

    if surface == 'canonical':
        with closing(CanonicalDatabase(tmp_path / 'memory', KEY)) as writer:
            assert writer.read_records() == {}
            path = writer.store_path
        key = KEY

        def read(seconds):
            with closing(CanonicalDatabase(path.parent, KEY, mode='recovery-ro')) as reader:
                with reader.metadata_snapshot(timeout_seconds=seconds) as connection:
                    return connection.execute('SELECT COUNT(*) FROM records').fetchone()[0]
        expected_error = DB_OPERATIONAL_ERRORS
    else:
        with ErasureAuthority.open(tmp_path, master_key=KEY, create=True):
            pass
        path, key = tmp_path / 'erasure.enc', derive_erasure_ledger_key(KEY)

        def read(seconds):
            with ErasureAuthority.open(tmp_path, master_key=KEY, read_only=True,
                                      deadline=time.monotonic() + seconds) as authority:
                return authority.generation()
        expected_error = ErasureAuthorityError
    with exclusive_database(path, key):
        started = time.monotonic()
        with pytest.raises(expected_error, match='locked|busy') as refused:
            read(.1)
        assert time.monotonic() - started < BELOW_NATIVE_WAIT
        assert 'corrupt' not in str(refused.value) and 'incorrect' not in str(refused.value)
    # Recovery is a new reader validating the store's schema; a short budget
    # bounds only the refusal above, so a slow host is not mistaken for a fault.
    assert read(5.) == 0


@pytest.mark.parametrize('surface', ['status', 'sources', 'remove'])
def test_index_observers_bound_open_and_recover(tmp_path, monkeypatch, isolated_daemon_endpoint, surface):
    from daecore.paths import home
    from daecore.retrieval.workspace_withdrawal import removal_inventory
    from daecore.status.snapshot import build_status_snapshot
    from daecore.status.sources import build_sources_snapshot
    from daecore.storage.index import chunk_projection, connections, ingestion_reports
    from daecore.workspace.registry import WorkspaceEntry, register_workspace

    index, workspace = home() / 'index.db', 'ws-abcdefgh'
    register_workspace(WorkspaceEntry(workspace_id=workspace, display_name='Fixture', root_path=str(tmp_path / 'workspace')))
    with closing(connections.open_db(index, encryption_key=KEY)) as writer:
        chunk_projection.init_schema(writer, embed_dim=3)
        ingestion_reports.begin_ingestion_report(
            writer, workspace_id=workspace, admission_snapshot_sha256=None, ignore_sha256=None,
            source_manifest_sha256='a' * 64, enumeration_complete=True, enumeration_error=None,
            directories_seen=1, files_seen=0, prototype_fingerprint=None, embedder_fingerprint=None,
        )
        ingestion_reports.finalize_ingestion_report(writer, workspace)
        writer.commit()
        catalog = writer.payloads.catalog.path
    # Supply only this fixture's key; the opener, database, lock and clock are real.
    monkeypatch.setattr('daecore.storage.index.key.key_for_open', lambda **_kwargs: KEY)

    def read():
        if surface == 'status':
            section = build_status_snapshot().inventory['corpus']
            return {'chunks': section['data']['chunks'] if section['data'] else None, 'error': section['error']}
        if surface == 'remove':
            return removal_inventory(SimpleNamespace(index_path=index), workspace).chunk_count
        row = build_sources_snapshot()['sources'][0]
        return {'decisions': row['decisions'], 'decisions_error': row['decisions_error']}

    with exclusive_database(index, KEY):
        started = time.monotonic()
        if surface == 'sources':
            result = read()
            assert result['decisions'] is None
            assert 'locked' in result['decisions_error']
            assert 'corrupt' not in result['decisions_error']
        elif surface == 'status':
            result = read()
            assert result['chunks'] is None and 'locked' in result['error']
            assert 'corrupt' not in result['error']
        else:
            with pytest.raises(DB_OPERATIONAL_ERRORS, match='locked|busy'):
                read()
        assert time.monotonic() - started < BELOW_NATIVE_WAIT
    recovered = read()
    if surface == 'sources':
        assert recovered['decisions'] is not None and recovered['decisions_error'] is None
    elif surface == 'status':
        assert recovered == {'chunks': 0, 'error': None}
    else:
        assert recovered == 0
    # These observers need no payloads. A separately locked payload catalog
    # must neither delay them nor turn known metadata into an unavailable row.
    with exclusive_database(catalog, KEY):
        started = time.monotonic()
        assert read() == recovered
        assert time.monotonic() - started < BELOW_NATIVE_WAIT


def test_sql_deadline_survives_open_and_default_writers_keep_their_policy(tmp_path):
    from daecore.storage.database import EncryptedDbUnavailable, open_encrypted_db

    path = tmp_path / 'data.enc'
    with closing(open_encrypted_db(path, KEY)) as writer:
        writer.execute('CREATE TABLE evidence (id INTEGER)')
    with closing(open_encrypted_db(path, KEY, mode='recovery-ro', deadline=time.monotonic() + .1)) as reader:
        with pytest.raises(DB_OPERATIONAL_ERRORS, match='interrupted'):
            reader.execute('WITH RECURSIVE n(v) AS (SELECT 1 UNION ALL SELECT v+1 FROM n) SELECT SUM(v) FROM n').fetchone()
    with pytest.raises(EncryptedDbUnavailable, match='key|corrupt'):
        open_encrypted_db(path, b'e' * 32, mode='recovery-ro', deadline=time.monotonic() + 1)
    with closing(open_encrypted_db(path, KEY, deadline=time.monotonic() + .1)) as maintenance:
        assert maintenance.execute('PRAGMA busy_timeout').fetchone()[0] == 0
        assert maintenance.execute('PRAGMA wal_autocheckpoint').fetchone()[0] == 0
        with pytest.raises(DB_OPERATIONAL_ERRORS, match='interrupted'):
            maintenance.execute('WITH RECURSIVE n(v) AS (SELECT 1 UNION ALL SELECT v+1 FROM n) SELECT SUM(v) FROM n').fetchone()
    with closing(open_encrypted_db(path, KEY)) as writer:
        assert writer.execute('PRAGMA busy_timeout').fetchone()[0] == 5000
        writer.execute('INSERT INTO evidence VALUES (1)')
        writer.commit()


def test_maintenance_writer_bounds_the_first_locked_page(tmp_path):
    from daecore.storage.database import open_encrypted_db

    path = tmp_path / 'locked.enc'
    with closing(open_encrypted_db(path, KEY)) as writer:
        writer.execute('CREATE TABLE evidence (id INTEGER)')
    with exclusive_database(path, KEY):
        started = time.monotonic()
        with pytest.raises(DB_OPERATIONAL_ERRORS, match='locked|busy'):
            open_encrypted_db(path, KEY, deadline=started + .1)
        assert time.monotonic() - started < BELOW_NATIVE_WAIT
def test_index_key_deadline_does_not_wait_for_another_provider_call(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from daecore.security import key_material
    from daecore.storage.index.key import clear_index_key_cache, resolve_index_key

    entered, release = threading.Event(), threading.Event()

    def provider(**_kwargs):
        entered.set()
        assert release.wait(3)
        return SimpleNamespace(key=bytes(range(32)))

    clear_index_key_cache()
    monkeypatch.setattr(key_material, 'resolve_master', provider)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(resolve_index_key, home_dir=tmp_path, index_path=tmp_path / 'index.db')
        assert entered.wait(3)
        started = time.monotonic()
        try:
            with pytest.raises(TimeoutError, match='another key provider'):
                resolve_index_key(home_dir=tmp_path, index_path=tmp_path / 'index.db', deadline=started + .02)
            # The deadline ended this call while the provider was still running.
            assert not first.done()
        finally:
            release.set()
        assert len(first.result(timeout=3)) == 32
    clear_index_key_cache()
