"""Unit tests for the _check_workspace_registry doctor check.

The check owns registry posture for the global doctor run: every registered
root exists on disk and is absorbed into the shared index. The process cwd
only ever contributes an exit-neutral orientation note.

Cases:
  1. empty registry -> INFO pointing at `daecore absorb`
  2. registered + root present + zero chunks -> INFO pointing at `daecore refresh --all`
  3. registered + root missing on disk -> WARN
  4. corrupt/unloadable registry -> WARN naming the parse failure
  5. registered + absorbed chunks -> OK with display name + count
  6. unregistered cwd -> orientation note appended, status unchanged
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    """Redirect DAECORE_HOME to an isolated temp dir for every test."""
    home = tmp_path / 'daecore_home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    return home


def _make_config(tmp_path: Path) -> SimpleNamespace:
    from daecore.paths import home

    repo_root = tmp_path / 'repo'
    repo_root.mkdir(exist_ok=True)
    return SimpleNamespace(
        is_global=True,
        repo_root=str(repo_root),
        index_path=home() / 'index.db',
    )


def _get_check():
    from daecore.doctor.checks import _check_workspace_registry
    return _check_workspace_registry


def _workspace_id_for(root: Path) -> str:
    from daecore.workspace.identity import identify_workspace
    return identify_workspace(root).workspace_id


def _register(root: Path, name: str) -> str:
    from daecore.workspace.registry import WorkspaceEntry, register_workspace

    wsid = _workspace_id_for(root)
    register_workspace(WorkspaceEntry(
        workspace_id=wsid,
        display_name=name,
        root_path=str(root),
    ))
    return wsid


def _seed_index(home: Path, workspace_id: str, n_chunks: int) -> None:
    from daecore import storage

    conn = storage.open_db(str(home / 'index.db'))
    try:
        conn.execute(
            'CREATE TABLE IF NOT EXISTS chunks ('
            'id TEXT PRIMARY KEY, source TEXT, content TEXT, workspace_id TEXT)'
        )
        for i in range(n_chunks):
            conn.execute(
                'INSERT INTO chunks (id, source, content, workspace_id) '
                'VALUES (?,?,?,?)',
                (f'{workspace_id}-c{i}', 'docs', f'chunk {i}', workspace_id),
            )
        conn.commit()
    finally:
        conn.close()


def test_info_when_registry_empty(tmp_path):
    result = _get_check()(_make_config(tmp_path))
    assert result.status == 'INFO'
    assert 'no workspaces registered' in result.message
    assert 'absorb' in result.message


def test_info_when_registered_but_unabsorbed(tmp_path):
    cfg = _make_config(tmp_path)
    _register(Path(cfg.repo_root), 'test-repo')
    result = _get_check()(cfg)
    assert result.status == 'INFO', f'{result.status}: {result.message}'
    assert 'no absorbed chunks' in result.message
    assert 'test-repo' in result.message
    assert 'refresh --all' in result.message


def test_warn_when_registered_root_missing(tmp_path):
    cfg = _make_config(tmp_path)
    ghost = tmp_path / 'ghost'
    ghost.mkdir()
    _register(ghost, 'ghost-repo')
    ghost.rmdir()
    result = _get_check()(cfg)
    assert result.status == 'WARN', f'{result.status}: {result.message}'
    assert 'missing on disk' in result.message
    assert 'ghost-repo' in result.message


def test_warn_on_corrupt_registry(tmp_path):
    from daecore.paths import home

    reg_path = home() / 'config.toml'
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(
        'registry_version = 1\n[[projects]]\nworkspace_id = "ws-x"\nroot_path = "/x"\n',
        encoding='utf-8',
    )
    result = _get_check()(_make_config(tmp_path))
    assert result.status == 'WARN', f'{result.status}: {result.message}'
    assert 'not loadable' in result.message


def test_ok_when_registered_and_absorbed(tmp_path, _isolate_home):
    cfg = _make_config(tmp_path)
    wsid = _register(Path(cfg.repo_root), 'test-repo')
    _seed_index(_isolate_home, wsid, 3)
    result = _get_check()(cfg)
    assert result.status == 'OK', f'{result.status}: {result.message}'
    assert 'test-repo (3 chunks)' in result.message
    # cwd IS the registered workspace: no orientation note.
    assert 'not a registered workspace' not in result.message


def test_workspace_counts_use_doctor_pinned_index(tmp_path):
    cfg = _make_config(tmp_path)
    wsid = _register(Path(cfg.repo_root), 'test-repo')
    pinned = tmp_path / 'pinned-index.db'
    cfg.index_path = pinned
    _seed_index(pinned.parent, wsid, 3)
    (pinned.parent / 'index.db').replace(pinned)

    result = _get_check()(cfg)

    assert result.status == 'OK', f'{result.status}: {result.message}'
    assert 'test-repo (3 chunks)' in result.message


def test_unregistered_cwd_adds_note_without_changing_status(tmp_path, _isolate_home):
    cfg = _make_config(tmp_path)
    other = tmp_path / 'other'
    other.mkdir()
    wsid = _register(other, 'other-repo')
    _seed_index(_isolate_home, wsid, 2)
    result = _get_check()(cfg)
    assert result.status == 'OK', f'{result.status}: {result.message}'
    assert 'not a registered workspace' in result.message
    assert 'absorb' in result.message


def test_warn_when_enabled_workspace_has_stale_disable_mirror(tmp_path, _isolate_home):
    # A leftover `<root>/.daecore/disabled` (e.g. from the retired
    # `--scope project` verb) silences hooks and fences CLI verbs in that
    # root while the registry says enabled — doctor must flag the drift and
    # name the repairing verb.
    cfg = _make_config(tmp_path)
    wsid = _register(Path(cfg.repo_root), 'test-repo')
    _seed_index(_isolate_home, wsid, 2)
    sentinel = Path(cfg.repo_root) / '.daecore' / 'disabled'
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_text('{}', encoding='utf-8')

    result = _get_check()(cfg)

    assert result.status == 'WARN', f'{result.status}: {result.message}'
    assert 'availability mirror disagrees' in result.message
    assert 'daecore enable test-repo' in result.message


def test_warn_when_disabled_workspace_lacks_its_mirror(tmp_path, _isolate_home):
    # Registry disabled but no mirror file: hooks keep firing in a workspace
    # the operator turned off. Re-running the disable verb repairs it.
    from daecore.workspace.registry import set_workspace_disabled

    cfg = _make_config(tmp_path)
    wsid = _register(Path(cfg.repo_root), 'test-repo')
    _seed_index(_isolate_home, wsid, 2)
    set_workspace_disabled(wsid, True)

    result = _get_check()(cfg)

    assert result.status == 'WARN', f'{result.status}: {result.message}'
    assert 'availability mirror disagrees' in result.message
    assert 'daecore disable test-repo' in result.message


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(doctor_fix_authority):
    """Run every test in this module under the registered doctor-fix
    capability; direct check/remediation calls reach guarded writers that
    refuse without an admitted operation."""
    yield
