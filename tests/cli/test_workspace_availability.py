"""`daecore disable <workspace>` / `daecore enable <workspace>` behavior."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.cli.commands.lifecycle import cmd_disable, cmd_enable
from daecore.workspace.identity import qualified_name
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)

pytestmark = pytest.mark.usefixtures("control_plane_authority")


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    return tmp_path


def _register(tmp_path, name="repo-a", wsid="ws-aaa") -> WorkspaceEntry:
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    entry = WorkspaceEntry(
        workspace_id=wsid, display_name=name, root_path=str(root),
    )
    register_workspace(entry)
    return entry


def _args(workspace, **kw):
    return SimpleNamespace(workspace=workspace, reason=None, **kw)


def test_disable_flips_registry_and_writes_the_mirror(tmp_path, capsys):
    entry = _register(tmp_path)

    rc = cmd_disable(_args(entry.display_name))

    assert rc == exit_codes.OK
    assert load_registry().get(entry.workspace_id).disabled is True
    mirror = Path(entry.root_path) / ".daecore" / "disabled"
    assert mirror.exists(), "hook-visible mirror sentinel must be written"
    out = capsys.readouterr().out
    assert "workspace disabled" in out
    assert entry.display_name in out


def test_enable_clears_registry_flag_and_mirror(tmp_path, capsys):
    entry = _register(tmp_path)
    assert cmd_disable(_args(entry.display_name)) == exit_codes.OK

    rc = cmd_enable(_args(entry.display_name))

    assert rc == exit_codes.OK
    assert load_registry().get(entry.workspace_id).disabled is False
    mirror = Path(entry.root_path) / ".daecore" / "disabled"
    assert not mirror.exists()
    out = capsys.readouterr().out
    assert "workspace enabled" in out
    # The catch-up contract is stated on the receipt.
    assert "rescans this workspace" in out
    assert "daecore refresh" in out


def test_already_disabled_is_a_noop_that_still_repairs_the_mirror(tmp_path, capsys):
    entry = _register(tmp_path)
    assert cmd_disable(_args(entry.display_name)) == exit_codes.OK
    mirror = Path(entry.root_path) / ".daecore" / "disabled"
    mirror.unlink()  # operator drift: mirror deleted by hand

    rc = cmd_disable(_args(entry.display_name))

    assert rc == exit_codes.OK
    assert mirror.exists(), "a repeat call reconciles mirror drift"
    assert "already" in capsys.readouterr().out


def test_unknown_workspace_fails_loud(tmp_path, capsys):
    _register(tmp_path)

    rc = cmd_disable(_args("nope"))

    assert rc == exit_codes.FAILED
    err = capsys.readouterr().err
    assert "not registered" in err


def test_missing_root_warns_but_registry_flag_still_applies(tmp_path, capsys):
    root = tmp_path / "gone"
    root.mkdir()
    entry = WorkspaceEntry(
        workspace_id="ws-gone", display_name="gone", root_path=str(root),
    )
    register_workspace(entry)
    root.rmdir()

    rc = cmd_disable(_args("gone"))

    assert rc == exit_codes.OK
    assert load_registry().get("ws-gone").disabled is True
    captured = capsys.readouterr()
    assert "registry flag still applies" in captured.err


@pytest.mark.parametrize(('disable', 'fault'), [
    (True, PermissionError('mirror path is read-only')),
    (False, PermissionError('mirror path is read-only')),
    (True, RuntimeError()),
])
def test_mirror_write_failure_exits_drift_with_the_registry_flip_standing(
    tmp_path, capsys, monkeypatch, disable, fault,
):
    """The registry is authoritative and the flip stands, but a failed mirror
    write leaves hooks/CLI in that root on the stale state — scripts must see
    detected drift, not exit 0."""
    entry = _register(tmp_path)

    if not disable:
        assert cmd_disable(_args(entry.display_name)) == exit_codes.OK
    mirror = Path(entry.root_path) / '.daecore' / 'disabled'
    method = 'write_text' if disable else 'unlink'
    original = getattr(Path, method)

    def fail_mirror(path, *args, **kwargs):
        if path == mirror:
            raise fault
        return original(path, *args, **kwargs)

    command = cmd_disable if disable else cmd_enable
    with monkeypatch.context() as patched:
        patched.setattr(Path, method, fail_mirror)
        rc = command(_args(entry.display_name))

    assert rc == exit_codes.DRIFT
    assert load_registry().get(entry.workspace_id).disabled is disable
    assert mirror.exists() is not disable
    err = capsys.readouterr().err
    assert "could not update the workspace sentinel mirror" in err
    assert "stale mirror" in err
    assert (str(fault) or type(fault).__name__) in err
    assert command(_args(entry.display_name)) == exit_codes.OK
    assert mirror.exists() is disable


def test_ambiguous_display_name_is_reported_as_ambiguous(tmp_path, capsys):
    _register(tmp_path, name="repo-a", wsid="ws-aaa")
    other = tmp_path / "elsewhere" / "repo-a"
    other.mkdir(parents=True)
    register_workspace(WorkspaceEntry(
        workspace_id="ws-bbb", display_name="repo-a", root_path=str(other),
    ))

    rc = cmd_disable(_args("repo-a"))

    assert rc == exit_codes.FAILED
    err = capsys.readouterr().err
    assert "matches 2 workspaces" in err
    assert "repo-a@aaa" in err and "repo-a@bbb" in err


def test_qualified_name_selects_one_of_two_equal_names(tmp_path, capsys):
    first = _register(tmp_path, name="repo-a", wsid="ws-aaa")
    other = tmp_path / "elsewhere" / "repo-a"
    other.mkdir(parents=True)
    second = WorkspaceEntry(
        workspace_id="ws-bbb", display_name="repo-a", root_path=str(other),
    )
    register_workspace(second)

    token = qualified_name(first.display_name, first.workspace_id)
    assert cmd_disable(_args(token)) == exit_codes.OK
    assert load_registry().get(first.workspace_id).disabled is True
    assert load_registry().get(second.workspace_id).disabled is False
    assert token in capsys.readouterr().out


def test_bare_disable_still_reaches_the_installation_path(tmp_path, monkeypatch):
    # No workspace argument = the existing whole-installation semantics; pin
    # only the routing (the transition machinery has its own suite).
    sentinel = {}

    def _fake_transition(**_kw):
        sentinel["called"] = True
        return []

    monkeypatch.setattr("daecore.enablement.disable", _fake_transition)
    rc = cmd_disable(SimpleNamespace(workspace=None, reason=None))
    assert sentinel.get("called") is True
    assert rc == exit_codes.OK
