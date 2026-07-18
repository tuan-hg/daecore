from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_disallowed_relocation_never_enters_apply_stage(
    monkeypatch,
    tmp_path,
    capsys,
):
    from daecore.cli import relocate_commands

    source = tmp_path / 'source'
    target = tmp_path / 'target'
    refusal = relocate_commands.RelocatePlan(
        source=source,
        target=target,
        allowed=False,
        reason='target filesystem refused (drive-remote)',
        action_hint='choose a local target',
    )
    monkeypatch.setattr(
        relocate_commands,
        'plan_relocate_home',
        lambda _source, _target: refusal,
    )
    monkeypatch.setattr(
        relocate_commands,
        'relocate_home',
        lambda *_args, **_kwargs: pytest.fail('apply must not run'),
    )

    rc = relocate_commands.cmd_relocate_home(SimpleNamespace(
        from_path=str(source),
        to=str(target),
        update_profile=False,
        dry_run=False,
        format='text',
    ))

    captured = capsys.readouterr()
    assert rc == 1
    assert 'relocation preflight refused' in captured.err
    assert 'apply:' not in captured.out
    assert 'Failed — target filesystem refused' in captured.out


def test_relocate_dry_run_has_one_connected_lifecycle_verdict(
    monkeypatch, tmp_path, capsys,
):
    from daecore.cli import relocate_commands

    source = tmp_path / 'source'
    target = tmp_path / 'target'
    source.mkdir()
    plan = relocate_commands.RelocatePlan(
        source=source,
        target=target,
        allowed=True,
        reason='local filesystem accepted',
        action_hint=None,
    )
    result = relocate_commands.RelocateResult(
        source=source,
        target=target,
        moved=False,
        dry_run=True,
        detail='dry-run; no files moved',
    )
    monkeypatch.setattr(relocate_commands, 'plan_relocate_home', lambda *_a: plan)
    monkeypatch.setattr(
        relocate_commands,
        '_relocate_home_fenced',
        lambda *_a, **_kw: result,
    )

    code = relocate_commands.cmd_relocate_home(
        SimpleNamespace(
            from_path=str(source), to=str(target), update_profile=False,
            dry_run=True, format='text',
        )
    )

    rendered = capsys.readouterr().out
    assert code == 0
    assert rendered.count('lifecycle: daecore store relocate') == 1
    assert rendered.count('  Success! —') == 1


def test_relocate_live_move_persists_unmodified_profile_guidance(
    monkeypatch, tmp_path, capsys,
):
    from daecore.cli import relocate_commands

    source = tmp_path / 'source'
    target = tmp_path / 'target'
    source.mkdir()
    plan = relocate_commands.RelocatePlan(
        source=source,
        target=target,
        allowed=True,
        reason='local filesystem accepted',
        action_hint=None,
    )
    result = relocate_commands.RelocateResult(
        source=source,
        target=target,
        moved=True,
        dry_run=False,
        detail=f'moved DAECORE_HOME to {target}',
    )
    monkeypatch.setattr(relocate_commands, 'plan_relocate_home', lambda *_a: plan)
    monkeypatch.setattr(
        relocate_commands,
        '_relocate_home_fenced',
        lambda *_a, **_kw: result,
    )

    code = relocate_commands.cmd_relocate_home(
        SimpleNamespace(
            from_path=str(source),
            to=str(target),
            update_profile=False,
            dry_run=False,
            format='text',
        )
    )

    rendered = capsys.readouterr().out
    assert code == 0
    assert 'profile not modified' in rendered
    assert '--update-profile' in rendered
    assert rendered.count('  Success! —') == 1


def test_relocate_home_refuses_virtualized_target(tmp_path):
    from daecore.cli.relocate_commands import plan_relocate_home

    current = tmp_path / "current"
    current.mkdir()
    target = tmp_path / "OneDrive" / "daecore"

    plan = plan_relocate_home(current, target)

    assert plan.allowed is False
    assert "store relocate" in plan.action_hint


def test_relocate_plan_refuses_property_unsafe_target_with_rule(monkeypatch, tmp_path):
    from daecore.cli import relocate_commands
    from daecore.storage.fs_safety import FsSafetyVerdict

    current = tmp_path / "current"
    current.mkdir()
    target = tmp_path / "mapped" / "daecore"
    monkeypatch.setattr(
        relocate_commands,
        "probe_path_safety",
        lambda path: FsSafetyVerdict(
            "unsafe",
            "drive-remote",
            "injected remote volume",
            path,
            False,
        ),
    )

    plan = relocate_commands.plan_relocate_home(current, target)

    assert plan.allowed is False
    assert "drive-remote" in plan.reason
    assert "injected remote volume" in plan.reason


def test_relocate_plan_refuses_indeterminate_target(monkeypatch, tmp_path):
    from daecore.cli import relocate_commands
    from daecore.storage.fs_safety import FsSafetyVerdict

    current = tmp_path / "current"
    current.mkdir()
    target = tmp_path / "unknown" / "daecore"
    monkeypatch.setattr(
        relocate_commands,
        "probe_path_safety",
        lambda path: FsSafetyVerdict(
            "indeterminate",
            "resolve-failed",
            "injected resolution failure",
            path,
            False,
        ),
    )

    plan = relocate_commands.plan_relocate_home(current, target)

    assert plan.allowed is False
    assert "resolve-failed" in plan.reason


def test_relocate_home_dry_run_still_plans(tmp_path):
    from daecore.cli.relocate_commands import relocate_home

    current = tmp_path / "current"
    current.mkdir()
    target = tmp_path / "local" / "daecore"

    result = relocate_home(current, target, dry_run=True)

    assert result.moved is False
    assert result.dry_run is True
    assert not target.exists()


def test_relocate_home_live_move_stops_and_restarts_daemon(tmp_path):
    """Live move: daemon is stopped, files migrate, marker writes, daemon restarts."""
    from daecore.cli.relocate_commands import relocate_home

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "memory").mkdir()
    (source / "memory" / "records.jsonl").write_text(
        '{"id":"m1"}\n', encoding="utf-8"
    )
    # Mock a running daemon by writing a pidfile.
    (source / "daemon.pid").write_text("12345", encoding="utf-8")

    target = tmp_path / "local" / "daecore"

    stop_calls: list[Path] = []
    restart_calls: list[Path] = []

    def fake_stop(src: Path) -> bool:
        stop_calls.append(src)
        return True

    def fake_restart(tgt: Path) -> bool:
        restart_calls.append(tgt)
        return True

    result = relocate_home(
        source,
        target,
        dry_run=False,
        update_profile=False,
        stop_daemon_fn=fake_stop,
        restart_daemon_fn=fake_restart,
    )

    assert result.moved is True
    assert result.dry_run is False
    assert result.daemon_stopped is True
    assert result.daemon_restarted is True
    assert stop_calls == [source]
    assert restart_calls == [target]

    # Files relocated.
    assert not source.exists()
    assert (target / "memory" / "records.jsonl").exists()

    # Marker written.
    assert result.marker is not None
    assert result.marker.exists()
    marker_data = json.loads(result.marker.read_text(encoding="utf-8"))
    assert marker_data["source"] == str(source)
    assert marker_data["target"] == str(target)
    assert marker_data["set_env"] is False
    assert "DAECORE_HOME" in marker_data["instruction"]

    # Backup created next to original source.
    assert result.backup is not None
    assert result.backup.exists()
    assert result.backup.name.startswith("source-home.backup-")
    assert (result.backup / "memory" / "records.jsonl").exists()
    retired = json.loads(
        (result.backup / "daecore.retired.json").read_text(encoding="utf-8")
    )
    assert retired["retired"] is True
    assert retired["reason"] == "relocate-backup"
    assert retired["source"] == str(source)
    assert retired["retired_at"].endswith("Z")


def test_fenced_relocation_moves_active_home_and_clears_barrier(
    monkeypatch,
    tmp_path,
):
    from daecore.cli import relocate_commands
    from daecore.daemon.maintenance.intent import read_maintenance_intent
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.scripts import mcp_launcher
    from daecore.storage.fs_safety import FsSafetyVerdict

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "operator-note.txt").write_text("preserve\n", encoding="utf-8")
    target = tmp_path / "local" / "daecore"
    monkeypatch.setenv("DAECORE_HOME", str(source))
    monkeypatch.setattr(
        relocate_commands,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )
    monkeypatch.setattr(
        relocate_commands,
        "restart_daemon",
        lambda _target: pytest.fail("an inactive daemon must not be started"),
    )
    monkeypatch.setattr(
        mcp_launcher,
        "daemon_endpoint_alive",
        lambda _host, _port: False,
    )

    result = relocate_commands._relocate_home_fenced(
        source,
        target,
        update_profile=False,
    )

    assert result.moved is True
    assert result.daemon_stopped is False
    assert result.daemon_restarted is False
    assert not source.exists()
    assert (target / "operator-note.txt").read_text(encoding="utf-8") == "preserve\n"
    assert result.backup is not None
    assert result.backup.exists()
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None


def test_relocate_moves_source_from_unsafe_named_path(monkeypatch, tmp_path):
    from daecore.cli import relocate_commands
    from daecore.storage.fs_safety import FsSafetyVerdict

    source = tmp_path / "OneDrive" / "source-home"
    source.mkdir(parents=True)
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "local" / "daecore"
    probed: list[Path] = []

    def safe_target(path):
        probed.append(path)
        return FsSafetyVerdict("safe", "ok", "local", path, False)

    monkeypatch.setattr(relocate_commands, "probe_path_safety", safe_target)

    result = relocate_commands.relocate_home(
        source,
        target,
        stop_daemon_fn=lambda _source: False,
        restart_daemon_fn=lambda _target: False,
    )

    assert result.moved is True
    assert probed == [target]
    assert (target / "records.jsonl").exists()


def test_relocate_home_default_does_not_mutate_shell_profile(tmp_path, monkeypatch):
    """`--update-profile=False` (default) leaves shell profile untouched.

    Marker still records ``set_env=False`` so operators get explicit
    instructions instead of a silent mutation.
    """
    from daecore.cli.relocate_commands import relocate_home

    fake_home = tmp_path / "fake-user-home"
    fake_home.mkdir()
    # Seed bashrc + zshrc so the test would catch a mistaken write.
    bashrc = fake_home / ".bashrc"
    zshrc = fake_home / ".zshrc"
    bashrc.write_text("# bashrc\n", encoding="utf-8")
    zshrc.write_text("# zshrc\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "local" / "daecore"

    result = relocate_home(
        source,
        target,
        dry_run=False,
        update_profile=False,
        stop_daemon_fn=lambda _src: False,
        restart_daemon_fn=lambda _tgt: True,
    )

    assert result.moved is True
    assert result.profile_updated is False

    # Both profile files unchanged.
    assert bashrc.read_text(encoding="utf-8") == "# bashrc\n"
    assert zshrc.read_text(encoding="utf-8") == "# zshrc\n"

    # Marker carries set_env=False so operator sees explicit hint, not
    # a misleading shell-update claim.
    marker_data = json.loads(result.marker.read_text(encoding="utf-8"))
    assert marker_data["set_env"] is False


def test_relocate_home_no_daemon_pidfile_still_moves(tmp_path):
    """No daemon → stop_daemon returns False; move still proceeds; restart skipped."""
    from daecore.cli.relocate_commands import relocate_home

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "local" / "daecore"

    restart_was_called: list[bool] = []

    def fake_stop(_src: Path) -> bool:
        return False  # no daemon running

    def fake_restart(_tgt: Path) -> bool:
        restart_was_called.append(True)
        return True

    result = relocate_home(
        source,
        target,
        dry_run=False,
        update_profile=False,
        stop_daemon_fn=fake_stop,
        restart_daemon_fn=fake_restart,
    )

    assert result.moved is True
    assert result.daemon_stopped is False
    # restart is gated on daemon_stopped — skipping the spawn when there
    # was no daemon to begin with avoids spurious launcher boots.
    assert result.daemon_restarted is False
    assert restart_was_called == []


def test_stop_daemon_returns_false_when_no_pidfile(tmp_path):
    from daecore.cli.relocate_commands import stop_daemon

    source = tmp_path / "empty-home"
    source.mkdir()

    assert stop_daemon(source) is False


def test_stop_daemon_returns_false_on_dead_pidfile(tmp_path):
    """Stale pidfile with dead pid — stop_daemon must not signal anyone."""
    from daecore.cli.relocate_commands import stop_daemon

    source = tmp_path / "stale-home"
    source.mkdir()
    # PID 0 is reserved on every supported platform → never alive.
    (source / "daemon.pid").write_text("0", encoding="utf-8")

    assert stop_daemon(source) is False


# --- A relocation backup must be inert from its first byte ---


def test_relocate_backup_survives_crash_mid_copy_as_inert(monkeypatch, tmp_path):
    """A crash mid-copytree must still leave the backup dir INERT (its
    retired marker present and valid) even though the payload copy never
    finished — proving the marker-before-copy ordering, not just the
    happy-path end state.
    """
    from daecore.cli import relocate_commands
    from daecore.storage import fs_safety

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "local" / "daecore"

    def crashing_copytree(_src, _dst, **_kwargs):
        raise OSError("simulated crash mid-copy")

    monkeypatch.setattr(shutil, "copytree", crashing_copytree)

    with pytest.raises(OSError, match="simulated crash"):
        relocate_commands.relocate_home(
            source,
            target,
            stop_daemon_fn=lambda _src: False,
            restart_daemon_fn=lambda _tgt: False,
        )

    backups = list(tmp_path.glob("source-home.backup-*"))
    assert len(backups) == 1
    backup = backups[0]

    # Marker is present + valid despite the content copy never finishing.
    assert fs_safety.is_retired(backup) is True
    verdict = fs_safety.probe_path_safety(backup)
    assert verdict.status == "unsafe"
    assert verdict.rule == "retired-marker"

    # The payload itself never made it in — proving the marker really was
    # written BEFORE, not after, the (crashed) content copy.
    assert not (backup / "records.jsonl").exists()

    # Source is untouched — the crash happened before the move step.
    assert source.exists()
    assert (source / "records.jsonl").exists()


def test_relocate_backup_with_corrupted_marker_refused_for_active_use(tmp_path):
    """A backup whose marker is present but corrupted (e.g. an
    interrupted write under the OLD non-atomic code) must still be
    refused for active use, not silently re-admitted.
    """
    from daecore.storage import fs_safety

    backup = tmp_path / "source-home.backup-20260101T000000Z"
    backup.mkdir()
    (backup / "records.jsonl").write_text("{}\n", encoding="utf-8")
    fs_safety.retired_marker_path(backup).write_text(
        '{"retired": tr', encoding="utf-8",
    )

    verdict = fs_safety.probe_path_safety(backup)

    assert verdict.status == "unsafe"
    assert verdict.rule == "retired-marker"
    with pytest.raises(fs_safety.StoreFsUnsafeError, match="retired-marker"):
        fs_safety.ensure_active_store_fs(backup)
