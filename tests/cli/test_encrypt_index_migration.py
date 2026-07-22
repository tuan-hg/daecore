from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes
from daecore.cli import index_migrate_commands as migrate
from daecore.store.legacy import pending_legacy_entries


def _config(home: Path):
    return SimpleNamespace(
        repo_root=home / 'workspace',
        memory_root=home / 'memory',
        index_path=home / 'index.db',
        security=SimpleNamespace(encrypt_at_rest=True),
    )


@pytest.fixture(autouse=True)
def _isolate_daemon_endpoint(monkeypatch):
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(
        mcp_launcher,
        'daemon_endpoint_alive',
        lambda *_args, **_kwargs: False,
    )


def _install_key(monkeypatch, home: Path, master: bytes = b'm' * 32) -> None:
    from daecore.storage import index_key

    home.mkdir(parents=True, exist_ok=True)
    (home / '.daecore_ecs_enabled').touch()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setattr(
        'daecore.security.sqlcipher_keystore.resolve_key',
        lambda **_kwargs: SimpleNamespace(
            key=master,
            backend=SimpleNamespace(value='test'),
            warning=None,
            legacy_source=False,
        ),
    )
    index_key.clear_index_key_cache()


def test_default_cutover_uses_daemon_global_config(monkeypatch, tmp_path) -> None:
    expected = _config(tmp_path)
    monkeypatch.setattr(migrate, '_load_daemon_config', lambda: expected)
    monkeypatch.setattr(
        migrate,
        '_load_config',
        lambda _args: (_ for _ in ()).throw(AssertionError('cwd config used')),
    )

    assert migrate._migration_config(SimpleNamespace(config=None)) is expected


def test_dry_run_never_mutates(monkeypatch, tmp_path) -> None:
    config = _config(tmp_path)
    inv = migrate.IndexMigrationInventory(
        index_base=config.index_path,
        serving_index=config.index_path,
        serving_exists=False,
        serving_plaintext=False,
        index_bytes=0,
        free_bytes=10_000,
        pending_wal=0,
        deadletters=0,
        legacy_residues=(),
        stamp_ledger=tmp_path / 'stamp_ledger.jsonl',
        stamp_rows=0,
        plaintext_snapshots=(),
        generation_files=(),
        outbox_pending=0,
    )
    monkeypatch.setattr(migrate, '_migration_config', lambda _args: config)
    monkeypatch.setattr(migrate, 'inventory_index_migration', lambda _cfg: inv)
    monkeypatch.setattr(migrate, '_assert_preconditions', lambda *_args: None)
    monkeypatch.setattr(
        migrate,
        '_ingest_legacy_queue',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('mutated')),
    )

    rc = migrate.cmd_encrypt_index(SimpleNamespace(
        config=None,
        no_dry_run=False,
        ingest_deadletter=False,
    ))

    assert rc == exit_codes.OK


def test_apply_runs_complete_cutover_and_emits_flat_verdict(
    monkeypatch, tmp_path, capsys,
) -> None:
    config = _config(tmp_path / 'home')
    inv = migrate.IndexMigrationInventory(
        index_base=config.index_path,
        serving_index=config.index_path,
        serving_exists=False,
        serving_plaintext=False,
        index_bytes=0,
        free_bytes=10_000,
        pending_wal=0,
        deadletters=0,
        legacy_residues=(),
        stamp_ledger=tmp_path / 'stamp_ledger.jsonl',
        stamp_rows=0,
        plaintext_snapshots=(),
        generation_files=(),
        outbox_pending=0,
    )

    class _Backend:
        @staticmethod
        def clear_projection_outbox():
            return 0

    class _Store:
        backend = _Backend()

        @contextmanager
        def _locked(self):
            yield

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(migrate, '_migration_config', lambda _args: config)
    monkeypatch.setattr(migrate, 'inventory_index_migration', lambda _cfg: inv)
    monkeypatch.setattr(migrate, '_assert_preconditions', lambda *_args: None)
    monkeypatch.setattr(migrate, 'MemoryStore', lambda *_args, **_kwargs: _Store())
    monkeypatch.setattr(migrate, '_ingest_legacy_queue', lambda *_args, **_kwargs: (0, 0))
    monkeypatch.setattr(migrate, '_import_stamp_ledger', lambda *_args: 0)
    monkeypatch.setattr(migrate, '_encrypt_plaintext_forget_snapshots', lambda *_args: 0)
    monkeypatch.setattr(migrate, '_remove_plaintext_queue_and_ledger', lambda *_args: 0)
    monkeypatch.setattr(migrate, '_rebuild_encrypted_index', lambda *_args: {'chunk_count': 3})
    monkeypatch.setattr(
        migrate, '_verify_encrypted_index', lambda *_args: (tmp_path / 'gen-1', 0),
    )
    monkeypatch.setattr(migrate, '_purge_plaintext_index_artifacts', lambda *_args: 0)
    monkeypatch.setattr(migrate, '_post_migration_gaps', lambda *_args: [])

    rc = migrate.cmd_encrypt_index(SimpleNamespace(
        config=None,
        no_dry_run=True,
        ingest_deadletter=False,
    ))

    rendered = capsys.readouterr().out
    assert rc == exit_codes.OK
    assert 'daecore store encrypt-index' in rendered
    assert 'whole-at-rest index migration complete' in rendered
    assert 'lifecycle:' not in rendered


def test_encryption_cutover_reports_incomplete_index_publication_as_a_gap(
    monkeypatch, tmp_path,
) -> None:
    config = _config(tmp_path / 'home')
    inv = SimpleNamespace(outbox_pending=0, deadletters=0)

    class _Backend:
        @staticmethod
        def clear_projection_outbox():
            return 0

    class _Store:
        backend = _Backend()
        memory_dir = tmp_path / 'memory'

        @contextmanager
        def _locked(self):
            yield

    store = _Store()
    monkeypatch.setattr(migrate, '_render_inventory', lambda _inv: None)
    monkeypatch.setattr(migrate, 'inventory_index_migration', lambda _cfg: inv)
    monkeypatch.setattr(migrate, '_assert_preconditions', lambda *_args: None)
    monkeypatch.setattr(migrate, 'MemoryStore', lambda *_args, **_kwargs: store)
    monkeypatch.setattr(migrate, '_ingest_legacy_queue', lambda *_a, **_k: (0, 0))
    monkeypatch.setattr(migrate, '_import_stamp_ledger', lambda *_a: 0)
    monkeypatch.setattr(migrate, '_encrypt_plaintext_forget_snapshots', lambda *_a: 0)
    monkeypatch.setattr(migrate, '_remove_plaintext_queue_and_ledger', lambda *_a: 0)
    monkeypatch.setattr(
        migrate,
        '_rebuild_encrypted_index',
        lambda *_a: {
            'chunk_count': 3,
            'publication_incomplete': 'post-flip sources did not settle',
        },
    )
    monkeypatch.setattr(
        migrate, '_verify_encrypted_index', lambda *_a: (tmp_path / 'gen-1', 0),
    )
    monkeypatch.setattr(migrate, '_purge_plaintext_index_artifacts', lambda *_a: 0)
    monkeypatch.setattr(migrate, '_post_migration_gaps', lambda *_a: [])
    monkeypatch.setattr(
        'daecore.storage.index_generations.resolve_index_path',
        lambda _base: tmp_path / 'plaintext-index.db',
    )
    monkeypatch.setattr(
        'daecore.storage.index_key.is_plaintext_sqlite', lambda _path: True,
    )

    _result, gaps = migrate._apply_index_encryption_owned(
        SimpleNamespace(ingest_deadletter=False),
        config,
        SimpleNamespace(
            mark_cutover=lambda: None,
            operation_context=SimpleNamespace(require=lambda *_args: None),
        ),
    )

    assert any('publication' in gap and 'post-flip' in gap for gap in gaps)


def test_preview_does_not_enter_offline_maintenance_when_store_is_relocated(
    monkeypatch, tmp_path,
) -> None:
    system_home = tmp_path / 'system-home'
    store_home = tmp_path / 'relocated-store-home'
    config = _config(store_home)
    inv = migrate.IndexMigrationInventory(
        index_base=config.index_path,
        serving_index=config.index_path,
        serving_exists=False,
        serving_plaintext=False,
        index_bytes=0,
        free_bytes=10_000,
        pending_wal=0,
        deadletters=0,
        legacy_residues=(),
        stamp_ledger=store_home / 'stamp_ledger.jsonl',
        stamp_rows=0,
        plaintext_snapshots=(),
        generation_files=(),
        outbox_pending=0,
    )
    monkeypatch.setenv('DAECORE_HOME', str(system_home))
    monkeypatch.setattr(migrate, '_migration_config', lambda _args: config)
    monkeypatch.setattr(migrate, 'inventory_index_migration', lambda _cfg: inv)
    monkeypatch.setattr(migrate, '_assert_preconditions', lambda *_args: None)

    rc = migrate.cmd_encrypt_index(SimpleNamespace(
        config=None,
        no_dry_run=False,
        ingest_deadletter=False,
    ))

    assert rc == exit_codes.OK
    from daecore.daemon.maintenance.intent import read_maintenance_intent

    assert read_maintenance_intent() is None


@pytest.mark.usefixtures('offline_store_replacement_authority')
def test_real_encrypted_projection_verification(tmp_path, monkeypatch) -> None:
    from daecore import storage
    from daecore.memory.index_projection import project_record
    from daecore.memory.store import MemoryStore
    from daecore.storage import index_generations as generations

    home = tmp_path / 'home'
    _install_key(monkeypatch, home)
    config = _config(home)
    store = MemoryStore(config)
    record = store.remember(
        'verified memory projection',
        types=['mechanism'],
        epistemic_class='agent_authored',
    )

    built = generations.begin_generation(config.index_path)
    conn = storage.open_db(built)
    try:
        storage.init_schema(conn, embed_dim=4)
        project_record(conn, record, [0.0, 0.0, 0.0, 1.0])
        conn.commit()
    finally:
        conn.close()
    generations.commit_generation(config.index_path, built)

    path, count = migrate._verify_encrypted_index(config, store)

    assert path == built
    assert count == 1


def test_cutover_rebuild_passes_an_explicit_index_key(monkeypatch, tmp_path) -> None:
    from daecore.retrieval import indexer

    config = _config(tmp_path)
    registry = SimpleNamespace(workspaces=[SimpleNamespace(workspace_id='w1')])
    key = b'i' * 32
    seen = {}
    monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: registry)
    monkeypatch.setattr('daecore.storage.index_key.resolve_index_key', lambda: key)

    def _build(_config, _registry, **kwargs):
        seen.update(kwargs)
        return {'chunk_count': 0}

    monkeypatch.setattr(indexer, 'build_global_index', _build)

    assert migrate._rebuild_encrypted_index(config, object()) == {'chunk_count': 0}
    assert seen['target_encryption_key'] == key


@pytest.mark.usefixtures('offline_store_replacement_authority')
def test_plaintext_forget_snapshot_is_converted_not_supported_forever(
    tmp_path, monkeypatch,
) -> None:
    from daecore.memory.forget import _load_snapshot
    from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier
    from daecore.memory.store import MemoryStore

    home = tmp_path / 'home'
    _install_key(monkeypatch, home)
    config = _config(home)
    store = MemoryStore(config)
    now = datetime(2026, 7, 15, tzinfo=UTC)
    record = MemoryRecord(
        id='mem_snapshot',
        content='recovery body',
        tier=MemoryTier.LONG,
        state=MemoryState.ACTIVE,
        source='test',
        types=['mechanism'],
        created_at=now,
        updated_at=now,
        last_activated_at=now,
    )
    snapshot = home / 'quarantine' / 'pre-forget-test'
    memory = snapshot / 'memory'
    memory.mkdir(parents=True)
    (memory / 'records.jsonl').write_text(
        json.dumps(record.to_dict()) + '\n', encoding='utf-8',
    )
    (memory / 'events.jsonl').write_text('', encoding='utf-8')
    (memory / 'edges.jsonl').write_text('', encoding='utf-8')
    (snapshot / 'manifest.json').write_text(json.dumps({
        'schema_version': 1,
        'kind': 'daecore_forget_snapshot',
        'forget_id': 'forget-test',
        'created_at': now.isoformat(),
        'expires_at': (now + timedelta(days=7)).isoformat(),
        'record_ids': [record.id],
        'record_count': 1,
        'snapshot_backend': 'jsonl',
        'files': {
            'records': 'memory/records.jsonl',
            'events': 'memory/events.jsonl',
            'edges': 'memory/edges.jsonl',
        },
    }), encoding='utf-8')

    assert migrate._encrypt_plaintext_forget_snapshots(config, store) == 1

    updated = json.loads((snapshot / 'manifest.json').read_text(encoding='utf-8'))
    assert updated['snapshot_backend'] == 'sqlcipher'
    assert updated['files'] == {'store': 'memory/store.enc'}
    assert not list(memory.glob('*.jsonl'))
    assert (memory / 'store.enc').read_bytes()[:16] != b'SQLite format 3\x00'
    _manifest, records, _events, _edges = _load_snapshot(config, snapshot)
    assert [(item.id, item.content) for item in records] == [
        (record.id, record.content),
    ]


@pytest.mark.usefixtures('generation_publication_authority')
def test_plaintext_index_backup_is_removed_after_verified_cutover(
    tmp_path, monkeypatch,
) -> None:
    from daecore import storage
    from daecore.storage import index_generations as generations

    home = tmp_path / 'home'
    _install_key(monkeypatch, home)
    config = _config(home)
    legacy_backup = config.index_path.with_suffix('.db.bak')
    plain = sqlite3.connect(legacy_backup)
    plain.execute('CREATE TABLE chunks(content TEXT)')
    plain.commit()
    plain.close()
    built = generations.begin_generation(config.index_path)
    encrypted = storage.open_db(built)
    encrypted.execute('CREATE TABLE proof(value TEXT)')
    encrypted.commit()
    encrypted.close()
    generations.commit_generation(config.index_path, built)

    migrate._purge_plaintext_index_artifacts(config)

    assert not legacy_backup.exists()


@pytest.mark.usefixtures('generation_publication_authority')
def test_purge_removes_sidecars_before_the_database(tmp_path, monkeypatch) -> None:
    """A crash between the two unlinks must never orphan a plaintext WAL.

    Deleting the database first (the old order) can leave the WAL/SHM
    stranded if the process dies in between; deleting sidecars first means
    a crash leaves, at worst, a plaintext database with no sidecars -- never
    a bare WAL with no parent.
    """
    from daecore import storage
    from daecore.storage import index_generations as generations

    home = tmp_path / 'home'
    _install_key(monkeypatch, home)
    config = _config(home)
    legacy_backup = config.index_path.with_suffix('.db.bak')
    plain = sqlite3.connect(legacy_backup)
    plain.execute('CREATE TABLE chunks(content TEXT)')
    plain.commit()
    plain.close()
    wal = Path(str(legacy_backup) + '-wal')
    shm = Path(str(legacy_backup) + '-shm')
    wal.touch()
    shm.touch()
    built = generations.begin_generation(config.index_path)
    encrypted = storage.open_db(built)
    encrypted.execute('CREATE TABLE proof(value TEXT)')
    encrypted.commit()
    encrypted.close()
    generations.commit_generation(config.index_path, built)

    unlink_order: list[str] = []
    real_unlink = Path.unlink

    def _tracking_unlink(self, *args, **kwargs):
        unlink_order.append(self.name)
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'unlink', _tracking_unlink)

    migrate._purge_plaintext_index_artifacts(config)

    assert not legacy_backup.exists()
    assert not wal.exists()
    assert not shm.exists()
    db_index = unlink_order.index(legacy_backup.name)
    assert unlink_order.index(wal.name) < db_index
    assert unlink_order.index(shm.name) < db_index


@pytest.mark.usefixtures('generation_publication_authority')
def test_purge_deletes_an_orphan_sidecar_whose_database_is_already_gone(
    tmp_path, monkeypatch,
) -> None:
    """The signal a naive probe misses: a database deleted by a prior crash,
    leaving only its plaintext WAL/SHM. `is_plaintext_sqlite` cannot confirm
    a sidecar (no SQLite header), so the sweep must find it independently of
    the database's continued existence, not just re-derive it from a
    surviving plaintext database candidate.

    Two layers reclaim this shape — `prune_generations`' generation-sidecar
    sweep (which the purge invokes first) and the purge's own plaintext
    enumeration — so this pins the end state, not which layer got there;
    the purge's enumeration is pinned mechanism-level in
    tests/storage/test_index_at_rest.py, including the `.bak`/`.rebuild`
    shapes prune never visits.
    """
    from daecore import storage
    from daecore.storage import index_generations as generations

    home = tmp_path / 'home'
    _install_key(monkeypatch, home)
    config = _config(home)
    # gen-0002, not gen-0001: `begin_generation` allocates gen-0001 first (no
    # pointer exists yet) and clears any stale file at that exact generation
    # number, which would otherwise delete this fixture before the purge runs.
    orphan_wal = Path(str(config.index_path) + '.gen-0002-wal')
    orphan_shm = Path(str(config.index_path) + '.gen-0002-shm')
    orphan_wal.touch()
    orphan_shm.touch()
    built = generations.begin_generation(config.index_path)
    encrypted = storage.open_db(built)
    encrypted.execute('CREATE TABLE proof(value TEXT)')
    encrypted.commit()
    encrypted.close()
    generations.commit_generation(config.index_path, built)

    migrate._purge_plaintext_index_artifacts(config)

    assert not orphan_wal.exists()
    assert not orphan_shm.exists()


def test_legacy_wal_reader_skips_only_an_unacknowledged_partial_tail(
    tmp_path,
) -> None:
    wal = tmp_path / 'write_queue.wal.jsonl'
    wal.write_bytes(b'{"id":"mem-ok","content":"kept"}\n{"id":"mem-partial"')

    rows = pending_legacy_entries(tmp_path)

    assert [(path, row['id']) for path, row in rows] == [(wal, 'mem-ok')]


def test_legacy_wal_reader_refuses_a_corrupt_complete_line(tmp_path) -> None:
    wal = tmp_path / 'write_queue.wal.jsonl'
    wal.write_bytes(b'{"id":"mem-ok"}\n{not-json}\n')

    with pytest.raises(ValueError, match=r'write_queue\.wal\.jsonl:2: invalid JSON'):
        pending_legacy_entries(tmp_path)


def test_legacy_wal_ingest_does_not_copy_retired_confidence() -> None:
    captured: dict = {}

    class _Store:
        @staticmethod
        def get(_record_id):
            return None

        @staticmethod
        def remember(content, **kwargs):
            captured['content'] = content
            captured['kwargs'] = kwargs
            return SimpleNamespace(id='mem-legacy')

    result = migrate._remember_legacy_row(_Store(), {
        'id': 'mem-legacy',
        'content': 'Legacy queued memory.',
        'types': ['constraint'],
        'confidence': 0.99,
    })

    assert result == 'mem-legacy'
    assert captured['content'] == 'Legacy queued memory.'
    assert 'confidence' not in captured['kwargs']


def test_legacy_queue_ingest_replays_historical_confidence_with_real_store(
    tmp_path,
) -> None:
    from daecore.memory import MemoryStore
    from daecore.memory.schema import memory_id

    home = tmp_path / 'legacy-home'
    home.mkdir()
    content = 'Legacy queued memory reaches the canonical store.'
    expected = memory_id(content)
    (home / 'write_queue.wal.jsonl').write_text(
        json.dumps({
            'id': expected,
            'content': content,
            'types': ['constraint'],
            'confidence': 0.99,
        }) + '\n',
        encoding='utf-8',
    )
    store = MemoryStore(SimpleNamespace(repo_root=tmp_path / 'workspace'))

    ingested, dead_ingested = migrate._ingest_legacy_queue(
        _config(home), store, ingest_deadletter=False,
    )

    assert (ingested, dead_ingested) == (1, 0)
    stored = store.get(expected)
    assert stored is not None
    assert stored.content == content
    assert 'confidence' not in stored.to_dict()
