from __future__ import annotations

import json
from pathlib import Path


def test_relocate_home_refuses_virtualized_target(tmp_path):
    from daecore.cli.relocate_commands import plan_relocate_home

    current = tmp_path / "current"
    current.mkdir()
    target = tmp_path / "OneDrive" / "daecore"

    plan = plan_relocate_home(current, target)

    assert plan.allowed is False
    assert "relocate-home" in plan.action_hint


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
