"""`daecore disable <workspace>` / `daecore enable <workspace>` behavior."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import enablement, exit_codes, paths
from daecore.cli.commands.lifecycle import cmd_disable, cmd_enable
from daecore.workspace.identity import qualified_name
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
)
from tests._helpers.workspace_registry import register_workspace
from tests.term.shape import shape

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
    return SimpleNamespace(workspace=workspace, **kw)


def test_disable_flips_registry_and_writes_the_mirror(tmp_path, capsys):
    entry = _register(tmp_path)

    rc = cmd_disable(_args(entry.display_name))

    assert rc == exit_codes.OK
    assert load_registry().get(entry.workspace_id).disabled is True
    mirror = enablement.sentinel_path('project', Path(entry.root_path))
    assert mirror.exists(), "hook-visible mirror sentinel must be written"
    assert not (Path(entry.root_path) / '.daecore').exists(), 'nothing is written in the workspace'
    out = capsys.readouterr().out
    assert f"{entry.display_name} disabled" in out
    assert "until `daecore enable" in out


def test_enable_clears_registry_flag_and_mirror(tmp_path, capsys):
    entry = _register(tmp_path)
    assert cmd_disable(_args(entry.display_name)) == exit_codes.OK

    rc = cmd_enable(_args(entry.display_name))

    assert rc == exit_codes.OK
    assert load_registry().get(entry.workspace_id).disabled is False
    mirror = enablement.sentinel_path('project', Path(entry.root_path))
    assert not mirror.exists()
    out = capsys.readouterr().out
    assert f"{entry.display_name} enabled" in out


def test_already_disabled_is_a_noop_that_still_repairs_the_mirror(tmp_path, capsys):
    entry = _register(tmp_path)
    assert cmd_disable(_args(entry.display_name)) == exit_codes.OK
    mirror = enablement.sentinel_path('project', Path(entry.root_path))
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


def test_a_workspace_whose_folder_is_gone_can_still_be_switched(tmp_path, capsys):
    entry = _register(tmp_path, "gone")
    Path(entry.root_path).rmdir()

    for command, disabled, note in (
        (cmd_disable, True, "Recall, indexing and syncing skip it until `daecore enable gone`"),
        (cmd_enable, False, f"Its folder is missing: {entry.root_path}"),
    ):
        assert command(_args("gone")) == exit_codes.OK
        assert load_registry().get(entry.workspace_id).disabled is disabled
        out, err = capsys.readouterr()
        # Nothing reads a marker for a folder that is gone, so it is no problem that none was written.
        assert err == "" and note in " ".join(out.split())


@pytest.mark.parametrize(("indexed", "automatic", "note"), [
    (True, True, "Automatic sync catches up its changed files"),
    (True, False, "Automatic sync is off; run `daecore sync` to catch up its changed files"),
    # A rebuild that ran while the workspace was off left its files out.
    (False, True, "The search index does not hold its files; run `daecore refresh` in its folder"),
])
def test_enable_gives_only_the_note_that_fits(tmp_path, monkeypatch, capsys, indexed, automatic, note):
    entry = _register(tmp_path)
    assert cmd_disable(_args(entry.display_name)) == exit_codes.OK
    capsys.readouterr()
    monkeypatch.setattr("daecore.config.load_config", lambda: SimpleNamespace(index_path=tmp_path / "index.db"))
    monkeypatch.setattr("daecore.storage.index.connections.open_db_readonly",
                        lambda *_a, **_k: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr("daecore.storage.index.file_ledger.read_workspace", lambda _conn, _id: object() if indexed else None)
    monkeypatch.setattr("daecore.server.watch.update_policy.automatic_sync_enabled", lambda: automatic)

    assert cmd_enable(_args(entry.display_name)) == exit_codes.OK

    title, *notes = (line.strip() for line in capsys.readouterr().out.splitlines() if line.strip())
    assert title.startswith("✓ repo-a enabled") and " ".join(notes) == note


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
    mirror = enablement.sentinel_path('project', Path(entry.root_path))
    from daecore import private_files
    original = private_files.control_directory

    def fail_mirror(path, *args, **kwargs):
        if path == mirror.parent:
            raise fault
        return original(path, *args, **kwargs)

    command = cmd_disable if disable else cmd_enable
    with monkeypatch.context() as patched:
        patched.setattr(private_files, 'control_directory', fail_mirror)
        rc = command(_args(entry.display_name))

    assert rc == exit_codes.DRIFT
    assert load_registry().get(entry.workspace_id).disabled is disable
    assert mirror.exists() is not disable
    out, err = capsys.readouterr()
    warning, fix = shape(err)
    assert warning == ("WARN The workspace's setting did not reach the agents — "
                       f"{mirror}: {str(fault) or 'no further detail was reported'}")
    assert fix == "fix: run the command again, or `daecore doctor`"
    assert f"{entry.display_name} {'disabled' if disable else 'enabled'}" in out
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
    calls = []

    def disable(**scope):
        calls.append(scope)
        return [SimpleNamespace(status="created")]

    monkeypatch.setattr("daecore.enablement.disable", disable)
    monkeypatch.setattr("daecore.daemon.disable.stop_disabled_daemon", lambda: SimpleNamespace(status="absent"))
    assert cmd_disable(SimpleNamespace(workspace=None)) == exit_codes.OK
    assert calls == [{"scope": "user"}]


@pytest.mark.parametrize('verb', ['disable', 'enable'])
def test_lifecycle_parser_has_one_optional_workspace_and_no_all(verb):
    from daecore.cli.parser.builder import build_parser

    parser = build_parser()
    assert parser.parse_args([verb]).workspace is None
    assert parser.parse_args([verb, 'repo-a']).workspace == 'repo-a'
    with pytest.raises(SystemExit) as rejected:
        parser.parse_args([verb, '--all'])
    assert rejected.value.code == 2


def test_a_workspace_marker_is_named_for_its_resolved_folder_under_the_home(tmp_path):
    entry = _register(tmp_path)
    root = Path(entry.root_path)
    marker = enablement.sentinel_path('project', root)
    assert marker.parent == paths.home() / 'disabled-workspaces'
    assert marker != enablement.sentinel_path('user')
    assert enablement.sentinel_path('project', root / '.' / 'sub' / '..') == marker
