"""Unit tests for _check_cwd_workspace_absorbed doctor check.

Cases:
  1. is_global=False  -> SKIP (single-repo mode)
  2. global + cwd workspace registered -> OK
  3. global + cwd workspace NOT registered -> INFO with 'absorb' + 'other'
  4. corrupt/unloadable registry -> SKIP (no crash)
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


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    """Redirect DAECORE_HOME to an isolated temp dir for every test."""
    home = tmp_path / 'daecore_home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    return home


def _make_config(tmp_path: Path, *, is_global: bool = True) -> SimpleNamespace:
    """Build a minimal config SimpleNamespace with is_global + repo_root."""
    repo_root = tmp_path / 'repo'
    repo_root.mkdir(exist_ok=True)
    return SimpleNamespace(is_global=is_global, repo_root=str(repo_root))


def _get_check():
    from daecore.doctor.checks import _check_cwd_workspace_absorbed
    return _check_cwd_workspace_absorbed


def _workspace_id_for(root: Path) -> str:
    """Return the workspace_id that identify_workspace would derive for root."""
    from daecore.workspace.identity import identify_workspace
    return identify_workspace(root).workspace_id


# ---------------------------------------------------------------------------
# Case 1: empty registry (no workspaces absorbed yet) -> INFO not absorbed
# ---------------------------------------------------------------------------

def test_info_when_no_workspaces_absorbed(tmp_path):
    # No registry file -> zero workspaces. The check should report INFO (not
    # absorbed) rather than SKIP, since single-repo mode no longer exists.
    cfg = _make_config(tmp_path, is_global=True)
    result = _get_check()(cfg)
    # With an empty registry, workspace is not registered -> INFO with absorb hint.
    assert result.status == 'INFO'
    assert 'absorb' in result.message.lower()


# ---------------------------------------------------------------------------
# Case 2: global + cwd workspace IS registered -> OK
# ---------------------------------------------------------------------------

def test_ok_when_workspace_registered(tmp_path):
    from daecore.workspace.registry import WorkspaceEntry, register_workspace

    cfg = _make_config(tmp_path, is_global=True)
    repo_root = Path(cfg.repo_root)
    wsid = _workspace_id_for(repo_root)

    register_workspace(WorkspaceEntry(
        workspace_id=wsid,
        display_name='test-repo',
        root_path=str(repo_root),
    ))

    result = _get_check()(cfg)
    assert result.status == 'OK', f'expected OK, got {result.status!r}: {result.message}'
    assert wsid in result.message


# ---------------------------------------------------------------------------
# Case 3: global + cwd workspace NOT registered -> INFO with 'absorb'+'other'
# ---------------------------------------------------------------------------

def test_info_when_workspace_not_registered(tmp_path):
    from daecore.workspace.registry import WorkspaceEntry, register_workspace

    cfg = _make_config(tmp_path, is_global=True)
    repo_root = Path(cfg.repo_root)

    # Register a DIFFERENT workspace so the registry exists but cwd is absent.
    other_root = tmp_path / 'other'
    other_root.mkdir()
    other_id = _workspace_id_for(other_root)
    register_workspace(WorkspaceEntry(
        workspace_id=other_id,
        display_name='other-repo',
        root_path=str(other_root),
    ))

    result = _get_check()(cfg)
    assert result.status == 'INFO', f'expected INFO, got {result.status!r}: {result.message}'
    assert 'absorb' in result.message.lower(), (
        f"expected 'absorb' in message, got: {result.message!r}"
    )
    assert 'other' in result.message.lower(), (
        f"expected 'other' (referring to other workspaces) in message, got: {result.message!r}"
    )


# ---------------------------------------------------------------------------
# Case 4: corrupt/unloadable registry -> SKIP (no crash)
# ---------------------------------------------------------------------------

def test_skip_on_corrupt_registry(tmp_path, monkeypatch):
    """A malformed registry raises ValueError in load_registry; check degrades to SKIP."""
    from daecore.paths import home

    # Write a registry file that has the legacy [[projects]] key -- triggers ValueError.
    reg_path = home() / 'config.toml'
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(
        'registry_version = 1\n[[projects]]\nworkspace_id = "ws-x"\nroot_path = "/x"\n',
        encoding='utf-8',
    )

    cfg = _make_config(tmp_path, is_global=True)
    result = _get_check()(cfg)
    assert result.status == 'SKIP', f'expected SKIP on corrupt registry, got {result.status!r}'
