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

from daecore.retrieval import freshness, workspace_resolution
from daecore.storage.index import chunk_projection, connections, metadata

INDEXED_AT = 100.0
ROWS = {
    'ws-a': ('a/one.md', 'a/two.md'),
    'ws-b': ('b/one.md',),
}


@pytest.fixture
def shared_index(tmp_path, monkeypatch):
    """An index holding corpus rows for two workspaces, plus the root config.

    Every row is stamped at the build time ``INDEXED_AT``, as a full build
    stamps them.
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
    conn = connections.open_db(str(db))
    try:
        chunk_projection.init_schema(conn, embed_dim=4)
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
                chunk_projection.insert_chunk(
                    conn,
                    chunk=chunk,
                    embedding=[float(i)] * 4,
                    now_epoch=int(INDEXED_AT),
                )
        metadata.set_meta(conn, 'indexed_at', str(INDEXED_AT))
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
        workspace_resolution,
        'resolve_workspace_config',
        lambda entry, **_kw: SimpleNamespace(workspace_id=entry.workspace_id),
    )
    # Only registered workspaces have files; the root config resolves to none,
    # which is what made the old whole-index diff read every row as removed.
    monkeypatch.setattr(
        freshness,
        '_current_source_identities',
        lambda config, **_kw: dict(files.get(config.workspace_id, {})),
    )


def _present(paths, mtime=50.0):
    return {p: (Path(p), mtime) for p in paths}


def _write_meta(index_path, key, value):
    conn = connections.open_db(index_path)
    try:
        metadata.set_meta(conn, key, value)
        conn.commit()
    finally:
        conn.close()


def test_each_workspace_is_compared_against_its_own_rows(
    shared_index, monkeypatch,
):
    _register(monkeypatch, 'ws-a', 'ws-b', files={
        'ws-a': _present(ROWS['ws-a']),
        'ws-b': _present(ROWS['ws-b']),
    })

    assert freshness._reembed_content_drift(shared_index) is None


def test_an_index_of_another_schema_is_drift_that_names_its_schema(
    shared_index, monkeypatch,
):
    from daecore.schema_versions import INDEX_SCHEMA_VERSION

    _register(monkeypatch, 'ws-a', 'ws-b', files={
        'ws-a': _present(ROWS['ws-a']),
        'ws-b': _present(ROWS['ws-b']),
    })
    _write_meta(shared_index.index_path, 'schema_version', '25')

    assert freshness._reembed_content_drift(shared_index) == (
        f'the served index uses index schema 25, not {INDEX_SCHEMA_VERSION}'
    )


def test_a_source_removed_from_one_workspace_is_counted_once(
    shared_index, monkeypatch,
):
    _register(monkeypatch, 'ws-a', 'ws-b', files={
        'ws-a': _present(ROWS['ws-a']),
        'ws-b': {},
    })

    assert freshness._reembed_content_drift(shared_index) == (
        '1 indexed source file(s) no longer exist'
    )


def test_a_source_modified_in_any_workspace_is_drift(
    shared_index, monkeypatch,
):
    _register(monkeypatch, 'ws-a', 'ws-b', files={
        'ws-a': _present(ROWS['ws-a']),
        'ws-b': _present(ROWS['ws-b'], mtime=INDEXED_AT + 5),
    })

    assert freshness._reembed_content_drift(shared_index) == (
        '1 source file(s) changed since the last build'
    )


def test_a_file_is_compared_against_its_own_rows_not_the_global_watermark(
    shared_index, monkeypatch,
):
    """A watched-file delta on any other file moves ``indexed_at`` past a
    file edited while the watcher was down; its rows still say when its
    text was last read."""
    _register(monkeypatch, 'ws-a', 'ws-b', files={
        'ws-a': _present(('a/two.md',)) | _present(('a/one.md',), mtime=150.0),
        'ws-b': _present(ROWS['ws-b']),
    })
    _write_meta(shared_index.index_path, 'indexed_at', '200.0')

    assert freshness._reembed_content_drift(shared_index) == (
        '1 source file(s) changed since the last build'
    )


def test_a_file_written_in_the_same_second_as_its_rows_is_not_newer(
    shared_index, monkeypatch,
):
    """Rows carry whole seconds; a live workspace the watcher keeps current
    must not read as drifted on every re-embed."""
    _register(monkeypatch, 'ws-a', 'ws-b', files={
        'ws-a': _present(ROWS['ws-a'], mtime=INDEXED_AT + 0.7),
        'ws-b': _present(ROWS['ws-b'], mtime=INDEXED_AT + 0.9),
    })

    assert freshness._reembed_content_drift(shared_index) is None


def test_an_indexed_workspace_that_is_no_longer_enabled_is_drift(
    shared_index, monkeypatch,
):
    """A full build drops a disabled workspace's rows; a re-embed must not keep them."""
    _register(monkeypatch, 'ws-a', files={'ws-a': _present(ROWS['ws-a'])})

    assert freshness._reembed_content_drift(shared_index) == (
        '1 indexed workspace(s) are no longer enabled'
    )


def test_an_enabled_workspace_with_sources_but_no_rows_is_drift(
    shared_index, monkeypatch,
):
    """A workspace enabled after the last build has files a full build would
    index and a re-embed would silently leave out, however old their mtimes."""
    _register(monkeypatch, 'ws-a', 'ws-b', 'ws-c', files={
        'ws-a': _present(ROWS['ws-a']),
        'ws-b': _present(ROWS['ws-b']),
        'ws-c': _present(('c/one.md',), mtime=10.0),
    })

    assert freshness._reembed_content_drift(shared_index) == (
        'workspace ws-c has no indexed rows'
    )


def test_a_memory_only_index_may_always_re_embed(shared_index, monkeypatch):
    """A memory projection can exist before any corpus workspace is absorbed;
    with no corpus rows there is nothing to compare, and a full-build
    fallback would refuse the empty registry inside the activation."""
    conn = connections.open_db(shared_index.index_path)
    try:
        conn.execute('DELETE FROM chunks')
        conn.commit()
    finally:
        conn.close()
    _register(monkeypatch, files={})

    assert freshness._reembed_content_drift(shared_index) is None

    monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: None)

    assert freshness._reembed_content_drift(shared_index) is None


def test_a_workspace_without_a_build_pinned_source_set_is_drift(
    shared_index, monkeypatch,
):
    """The check resolves from the manifest the last build wrote, never from
    a discovery walk whose no-embed admission over-admits; a missing or
    re-policied manifest means the build's source set is unknown."""
    _register(monkeypatch, 'ws-a', 'ws-b', files={
        'ws-a': _present(ROWS['ws-a']),
        'ws-b': _present(ROWS['ws-b']),
    })
    resolutions = []

    def _resolve(entry, **kwargs):
        resolutions.append(kwargs.get('manifest_only'))
        if entry.workspace_id == 'ws-b':
            return None
        return SimpleNamespace(workspace_id=entry.workspace_id)

    monkeypatch.setattr(workspace_resolution, 'resolve_workspace_config', _resolve)

    assert freshness._reembed_content_drift(shared_index) == (
        'workspace ws-b has no build-pinned source set for its current policy'
    )
    assert resolutions == [True, True]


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

    monkeypatch.setattr(workspace_resolution, 'resolve_workspace_config', _resolve)

    assert freshness._reembed_content_drift(shared_index) == (
        'workspace ws-b could not be resolved (stanza missing)'
    )


def test_the_check_never_raises(shared_index, monkeypatch):
    """Every fault, not only a workspace fault, becomes a reason to fall
    back to the full build."""
    _register(monkeypatch, 'ws-a', 'ws-b', files={})

    def _broken_registry():
        raise ValueError('registry is malformed')

    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry', _broken_registry,
    )

    assert freshness._reembed_content_drift(shared_index) == (
        'the content drift check could not run (ValueError: registry is malformed)'
    )


def test_the_first_deciding_workspace_ends_the_check(
    shared_index, monkeypatch,
):
    """Both counters feed the same verdict, so the remaining source trees
    are not walked once one workspace has drifted; inside the activation
    every walk is user-visible downtime."""
    _register(monkeypatch, 'ws-a', 'ws-b', files={
        'ws-a': _present(ROWS['ws-a'], mtime=INDEXED_AT + 5),
    })

    def _resolve(entry, **_kw):
        if entry.workspace_id == 'ws-b':
            raise AssertionError('ws-b was resolved after the verdict')
        return SimpleNamespace(workspace_id=entry.workspace_id)

    monkeypatch.setattr(workspace_resolution, 'resolve_workspace_config', _resolve)

    assert freshness._reembed_content_drift(shared_index) == (
        '2 source file(s) changed since the last build'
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
    conn = connections.open_db(shared_index.index_path)
    try:
        conn.execute(
            "UPDATE chunks SET workspace_id = NULL WHERE source_path = 'b/one.md'"
        )
        conn.commit()
    finally:
        conn.close()

    assert freshness._reembed_content_drift(shared_index) == (
        '1 indexed source file(s) belong to no workspace'
    )


def test_the_check_reads_the_watermark_a_daemon_has_not_checkpointed(
    shared_index, monkeypatch,
):
    """The first run happens beside a serving daemon, whose newest
    ``indexed_at`` may still be WAL-only. A file without rows is new only
    when it is newer than that watermark; comparing against the main file's
    stale one would read every file the last delta admitted as new."""
    _register(monkeypatch, 'ws-a', 'ws-b', files={
        'ws-a': _present(ROWS['ws-a']) | _present(('a/three.md',), mtime=150.0),
        'ws-b': _present(ROWS['ws-b']),
    })
    writer = connections.open_db(shared_index.index_path)
    try:
        writer.execute('PRAGMA wal_autocheckpoint=0')
        metadata.set_meta(writer, 'indexed_at', '200.0')
        writer.commit()
        wal = Path(shared_index.index_path + '-wal')
        assert wal.exists() and wal.stat().st_size > 0

        assert freshness._reembed_content_drift(shared_index) is None
    finally:
        writer.close()
