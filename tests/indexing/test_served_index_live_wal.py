"""Probes of the served generation must read past a running daemon's WAL.

The served index is live: a daemon holds an uncheckpointed WAL for almost all
of its uptime. `open_db_readonly` refuses a non-empty WAL by default, which is
right for forensic evidence and wrong for every probe that asks what is being
served right now. These pin the probes that decide whether a rebuild may
replace the index, whether the index is stale, and what health reports.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.retrieval import freshness
from daecore.retrieval.build import global_build
from daecore.server import health as server_health
from daecore.storage.index import chunk_projection, connections, metadata, profiles

CHECKPOINTED = 'nonce-in-the-main-file'
LIVE = 'nonce-only-in-the-wal'
LIVE_CONFIG_HASH = 'config-hash-only-in-the-wal'
LIVE_DURATION_MS = '1234.5'


@pytest.fixture
def served_index_with_live_wal(tmp_path, monkeypatch):
    """A populated index whose newest committed rows are still WAL-only.

    Yields the index path with a writer still attached, exactly as a serving
    daemon leaves it: `-wal` non-empty, `-shm` present, every row committed.
    The metadata each probe reads lives only in the WAL, so a probe that reads
    the main file alone gets a stale answer rather than merely refusing.
    """
    from daecore.storage.index import key as index_key
    from tests._helpers.chunks import make_chunk, project_chunks

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    master = SimpleNamespace(
        key=b'r' * 32, provider=SimpleNamespace(value='test'), strong=True,
    )
    monkeypatch.setattr(
        'daecore.security.key_material.resolve_master', lambda **_k: master,
    )
    monkeypatch.setattr(
        'daecore.security.key_material.bootstrap_master', lambda **_k: master,
    )
    index_key.clear_index_key_cache()

    db = tmp_path / 'index.db'
    seed = connections.open_db(str(db))
    try:
        chunk_projection.init_schema(seed, embed_dim=4)
        for i in range(2):
            chunk = make_chunk(
                f'chunk body number {i}',
                source='lessons',
                source_path=f'lessons/{i}.md',
                section_path=f'S{i}',
            )
            project_chunks([chunk], source_name='lessons')
            chunk_projection.insert_chunk(
                seed, chunk=chunk, embedding=[float(i)] * 4, now_epoch=0,
            )
        metadata.set_meta(seed, 'rebuild_nonce', CHECKPOINTED)
        seed.commit()
    finally:
        seed.close()  # folds the WAL back into the main file

    # Now the daemon's half: a commit that stays in the WAL.
    writer = connections.open_db(str(db))
    writer.execute('PRAGMA wal_autocheckpoint=0')
    metadata.set_meta(writer, 'rebuild_nonce', LIVE)
    metadata.set_meta(writer, 'config_hash', LIVE_CONFIG_HASH)
    metadata.set_meta(writer, 'indexed_at', '100.0')
    metadata.set_meta(writer, global_build.LAST_INDEX_DURATION_MS_META, LIVE_DURATION_MS)
    writer.commit()
    wal = db.with_name('index.db-wal')
    assert wal.exists() and wal.stat().st_size > 0, (
        'fixture did not reproduce a live WAL; the probes below would pass '
        'for the wrong reason'
    )
    try:
        yield db
    finally:
        writer.close()


def test_populated_probe_sees_an_index_a_daemon_is_serving(
    served_index_with_live_wal: Path,
):
    """A live WAL must not read as "corrupt or empty".

    This probe arms the empty-rebuild guard and picks the build class. Answering
    False here lets a 0-chunk rebuild replace a populated index and expands
    re-embeds into full rebuilds, for as long as a daemon is up.
    """
    assert global_build.existing_index_is_populated(str(served_index_with_live_wal))


def test_staleness_check_reads_the_config_hash_a_daemon_just_wrote(
    served_index_with_live_wal: Path,
):
    """A live WAL is not a read error, so it must not report "stale".

    The check answers True on any read failure so a corrupt index cannot pass
    as fresh. Refusing the WAL turned that into "stale for as long as a daemon
    runs", which the daemon's own lazy check, CLI refresh, and install all act
    on.
    """
    config = SimpleNamespace(
        index_path=str(served_index_with_live_wal),
        is_global=False,
        index_signature=lambda: LIVE_CONFIG_HASH,
        sources=[],
        repo_root=served_index_with_live_wal.parent,
    )

    assert freshness.index_is_stale(config) is False


def test_startup_reports_outstanding_work_in_serving_workspaces(served_index_with_live_wal):
    from contextlib import closing
    from dataclasses import replace

    from daecore.storage.index import file_ledger
    from daecore.workspace.registry import (
        WorkspaceEntry,
        load_registry,
    )
    from tests._helpers.workspace_registry import register_workspace, save_registry

    config = SimpleNamespace(index_path=served_index_with_live_wal)
    entry = WorkspaceEntry('field', 'Field', str(served_index_with_live_wal.parent))
    register_workspace(entry)
    with closing(connections.open_db(config.index_path)) as conn:
        file_ledger.write_workspace(conn, file_ledger.LedgerWorkspace(
            'field', 'a' * 64, '[]', False, unlisted_folders=file_ledger.ListingHistory(
                {'archive': '2026-11-26T12:00:00Z'}, frozenset({'archive'}), frozenset()).dump()))
        conn.commit()
        assert not freshness.index_is_stale(config)
        file_ledger.write_files(conn, [file_ledger.LedgerFile('field', 'guide.md', 'discovered',
                                                              pending='read', queued_at='2026-11-26T12:00:00Z')])
        conn.commit()
        assert freshness.index_is_stale(config)
        registry = load_registry()
        save_registry(replace(registry, workspaces=(replace(entry, availability='missing'),)))
        assert not freshness.index_is_stale(config)
        assert file_ledger.read_file(conn, 'field', 'guide.md').pending == 'read'


def test_health_reads_the_last_index_duration_from_the_served_generation(
    monkeypatch,
    served_index_with_live_wal: Path,
):
    """The daemon reads its own served index, whose WAL is live by definition.

    A refusal here is folded into `(stable_read=False, None)`, so health would
    report an unstable read on every healthy index.
    """

    from types import SimpleNamespace

    from daecore.server.lifecycle import get_context

    monkeypatch.setattr(
        get_context(), 'config',
        lambda: SimpleNamespace(index_path=served_index_with_live_wal),
    )
    assert server_health.build_health_snapshot()['last_index_duration_ms'] == float(LIVE_DURATION_MS)


def test_quick_check_of_a_served_generation_reads_past_the_live_wal(
    served_index_with_live_wal: Path,
):
    """The forensic default stays for a built candidate no writer holds."""
    from daecore.storage.index.generations import (
        IndexIntegrityError,
        verify_index_file,
    )

    with pytest.raises(IndexIntegrityError, match='uncheckpointed WAL'):
        verify_index_file(served_index_with_live_wal)
    verify_index_file(served_index_with_live_wal, allow_wal=True)


def test_offline_recovery_verifies_the_generation_a_daemon_is_serving(
    served_index_with_live_wal: Path, monkeypatch,
):
    """Recovery after an escalated refresh checks the served generation while
    the daemon may still be up; refusing its WAL failed every such recovery
    as "not verifiable"."""
    from daecore.daemon import refresh_recovery
    from daecore.storage.index import pointer as _pointer

    pointer = SimpleNamespace(generation=7, path=served_index_with_live_wal)
    monkeypatch.setattr(_pointer, 'read_pointer', lambda _base: pointer)
    monkeypatch.setattr(
        _pointer,
        'generation_path',
        lambda _base, _generation: served_index_with_live_wal,
    )
    monkeypatch.setattr(profiles, 'verify_schema', lambda *_args, **_kwargs: None)
    config = SimpleNamespace(
        index_path=str(served_index_with_live_wal), embedder_model='embedder',
    )

    assert refresh_recovery._verified_served_generation(config) == 7
