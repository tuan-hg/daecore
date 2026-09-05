"""``--reembed-only`` compares each workspace against its own indexed rows.

The drift check decides whether a re-vector may reuse the stored text. It
used to diff every workspace's indexed paths against one workspace's file
map, which read the other workspaces' sources as removed on every shared
index and pushed each re-embed into a full refresh.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import storage
from daecore.retrieval import indexer

INDEXED_AT = 100.0
ROWS = {
    'ws-a': ('a/one.md', 'a/two.md'),
    'ws-b': ('b/one.md',),
}


@pytest.fixture
def shared_index(tmp_path, monkeypatch):
    """An index holding corpus rows for two workspaces, plus the root config."""
    from daecore.storage import index_key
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
    conn = storage.open_db(str(db))
    try:
        storage.init_schema(conn, embed_dim=4)
        for workspace_id, paths in ROWS.items():
            for i, source_path in enumerate(paths):
                chunk = make_chunk(
                    f'{workspace_id} body {i}',
                    source='lessons',
                    source_path=source_path,
                    section_path=f'S{i}',
                    workspace_id=workspace_id,
                )
                project_chunks([chunk], source_name='lessons')
                storage.insert_chunk(
                    conn, chunk=chunk, embedding=[float(i)] * 4, now_epoch=0,
                )
        storage.set_meta(conn, 'indexed_at', str(INDEXED_AT))
        conn.commit()
    finally:
        conn.close()
    # The root config walks nothing of its own: every source belongs to a
    # registered workspace, which is exactly the shape of a shared index.
    return SimpleNamespace(
        index_path=str(db),
        embedder_model='embedder',
        workspace_id='ws-root',
        sources=[],
        repo_root=tmp_path,
    )


def _register(monkeypatch, *workspace_ids, files):
    entries = tuple(SimpleNamespace(workspace_id=w) for w in workspace_ids)
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry',
        lambda: SimpleNamespace(enabled_workspaces=lambda: entries),
    )
    monkeypatch.setattr(
        indexer,
        '_resolve_workspace_config',
        lambda entry, **_kw: SimpleNamespace(workspace_id=entry.workspace_id),
    )
    # Only registered workspaces have files; the root config resolves to none,
    # which is what made the old whole-index diff read every row as removed.
    monkeypatch.setattr(
        indexer,
        '_current_source_identities',
        lambda config, **_kw: dict(files.get(config.workspace_id, {})),
    )


def _present(paths, mtime=50.0):
    return {p: (Path(p), mtime) for p in paths}


def test_each_workspace_is_compared_against_its_own_rows(
    shared_index, monkeypatch,
):
    _register(monkeypatch, 'ws-a', 'ws-b', files={
        'ws-a': _present(ROWS['ws-a']),
        'ws-b': _present(ROWS['ws-b']),
    })

    assert indexer._reembed_content_drift(shared_index) is None


def test_a_source_removed_from_one_workspace_is_counted_once(
    shared_index, monkeypatch,
):
    _register(monkeypatch, 'ws-a', 'ws-b', files={
        'ws-a': _present(ROWS['ws-a']),
        'ws-b': {},
    })

    assert indexer._reembed_content_drift(shared_index) == (
        '1 indexed source file(s) no longer exist'
    )


def test_a_source_modified_in_any_workspace_is_drift(
    shared_index, monkeypatch,
):
    _register(monkeypatch, 'ws-a', 'ws-b', files={
        'ws-a': _present(ROWS['ws-a']),
        'ws-b': _present(ROWS['ws-b'], mtime=INDEXED_AT + 1),
    })

    assert indexer._reembed_content_drift(shared_index) == (
        '1 source file(s) changed since the last build'
    )


def test_an_indexed_workspace_that_is_no_longer_enabled_is_drift(
    shared_index, monkeypatch,
):
    """A full build drops a disabled workspace's rows; a re-embed must not keep them."""
    _register(monkeypatch, 'ws-a', files={'ws-a': _present(ROWS['ws-a'])})

    assert indexer._reembed_content_drift(shared_index) == (
        '1 indexed workspace(s) are no longer enabled'
    )


def test_a_workspace_that_fails_to_resolve_is_drift_rather_than_an_error(
    shared_index, monkeypatch,
):
    """The second run happens inside the activation with the daemon stopped;
    an exception there rolls a finished rebuild back."""
    _register(monkeypatch, 'ws-a', 'ws-b', files={
        'ws-a': _present(ROWS['ws-a']),
        'ws-b': _present(ROWS['ws-b']),
    })

    def _resolve(entry, **_kw):
        if entry.workspace_id == 'ws-b':
            raise ValueError('stanza missing')
        return SimpleNamespace(workspace_id=entry.workspace_id)

    monkeypatch.setattr(indexer, '_resolve_workspace_config', _resolve)

    assert indexer._reembed_content_drift(shared_index) == (
        'workspace ws-b could not be resolved (stanza missing)'
    )


def test_indexed_rows_that_belong_to_no_workspace_are_drift(
    shared_index, monkeypatch,
):
    """A full build stamps every corpus row with its workspace, so rows without
    one are legacy content a re-embed would carry forward unchecked."""
    _register(monkeypatch, 'ws-a', 'ws-b', files={
        'ws-a': _present(ROWS['ws-a']),
        'ws-b': _present(ROWS['ws-b']),
    })
    conn = storage.open_db(shared_index.index_path)
    try:
        conn.execute(
            "UPDATE chunks SET workspace_id = NULL WHERE source_path = 'b/one.md'"
        )
        conn.commit()
    finally:
        conn.close()

    assert indexer._reembed_content_drift(shared_index) == (
        '1 indexed source file(s) belong to no workspace'
    )


def test_the_check_reads_the_watermark_a_daemon_has_not_checkpointed(
    shared_index, monkeypatch,
):
    """The first run happens beside a serving daemon, whose newest
    ``indexed_at`` may still be WAL-only. Comparing against the main file's
    stale watermark would read every file the last build indexed as changed."""
    _register(monkeypatch, 'ws-a', 'ws-b', files={
        'ws-a': _present(ROWS['ws-a'], mtime=INDEXED_AT + 50),
        'ws-b': _present(ROWS['ws-b'], mtime=INDEXED_AT + 50),
    })
    writer = storage.open_db(shared_index.index_path)
    try:
        writer.execute('PRAGMA wal_autocheckpoint=0')
        storage.set_meta(writer, 'indexed_at', str(INDEXED_AT + 100))
        writer.commit()
        wal = Path(shared_index.index_path + '-wal')
        assert wal.exists() and wal.stat().st_size > 0

        assert indexer._reembed_content_drift(shared_index) is None
    finally:
        writer.close()
