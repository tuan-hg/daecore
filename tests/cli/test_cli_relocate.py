from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_disallowed_relocation_never_enters_apply_stage(
    monkeypatch,
    tmp_path,
    capsys,
):
    from daecore.cli.commands import relocate as relocate_commands

    source = tmp_path / "source"
    target = tmp_path / "target"
    refusal = relocate_commands.RelocatePlan(
        source=source,
        target=target,
        allowed=False,
        reason="target filesystem refused (drive-remote)",
        action_hint="choose a local target",
    )
    monkeypatch.setattr(
        relocate_commands,
        "plan_relocate_home",
        lambda _source, _target: refusal,
    )
    monkeypatch.setattr(
        relocate_commands,
        "relocate_home",
        lambda *_args, **_kwargs: pytest.fail("apply must not run"),
    )

    rc = relocate_commands.cmd_relocate_home(
        SimpleNamespace(
            to=str(target),
            dry_run=False,
        )
    )

    captured = capsys.readouterr()
    assert rc == 1
    assert "relocation preflight refused" in captured.err
    assert "apply:" not in captured.out
    assert "Failed — target filesystem refused" in captured.out


def test_relocate_dry_run_has_one_connected_lifecycle_verdict(
    monkeypatch,
    tmp_path,
    capsys,
):
    from daecore.cli.commands import relocate as relocate_commands

    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    plan = relocate_commands.RelocatePlan(
        source=source,
        target=target,
        allowed=True,
        reason="local filesystem accepted",
        action_hint=None,
    )
    result = relocate_commands.RelocateResult(
        source=source,
        target=target,
        moved=False,
        dry_run=True,
        detail="dry-run; no files moved",
    )
    monkeypatch.setattr(relocate_commands, "plan_relocate_home", lambda *_a: plan)
    monkeypatch.setattr(
        relocate_commands,
        "_relocate_home_fenced",
        lambda *_a, **_kw: result,
    )

    code = relocate_commands.cmd_relocate_home(
        SimpleNamespace(
            to=str(target),
            dry_run=True,
        )
    )

    rendered = capsys.readouterr().out
    assert code == 0
    assert rendered.count("lifecycle: Storage relocation") == 1
    assert rendered.count("  Success! —") == 1


def test_relocate_live_move_renders_one_success_and_reports_activation(
    monkeypatch,
    tmp_path,
    capsys,
):
    from daecore.cli.commands import relocate as relocate_commands

    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    plan = relocate_commands.RelocatePlan(
        source=source,
        target=target,
        allowed=True,
        reason="local filesystem accepted",
        action_hint=None,
    )
    result = relocate_commands.RelocateResult(
        source=source,
        target=target,
        moved=True,
        dry_run=False,
        detail=f"moved DAECORE_HOME to {target}",
        activated=True,
    )
    monkeypatch.setattr(relocate_commands, "plan_relocate_home", lambda *_a: plan)
    monkeypatch.setattr(
        relocate_commands,
        "_relocate_home_fenced",
        lambda *_a, **_kw: result,
    )

    code = relocate_commands.cmd_relocate_home(
        SimpleNamespace(
            to=str(target),
            dry_run=False,
            yes=True,
            json=False,
        )
    )

    rendered = capsys.readouterr().out
    assert code == 0
    assert rendered.count("  Success! —") == 1


def test_relocate_home_refuses_virtualized_target(tmp_path):
    from daecore.cli.commands.relocate import plan_relocate_home

    current = tmp_path / "current"
    current.mkdir()
    target = tmp_path / "OneDrive" / "daecore"

    plan = plan_relocate_home(current, target)

    assert plan.allowed is False
    assert "store relocate" in plan.action_hint


def test_relocate_plan_refuses_property_unsafe_target_with_rule(monkeypatch, tmp_path):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.storage.database import FsSafetyVerdict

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
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.storage.database import FsSafetyVerdict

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


def test_relocate_plan_reports_exact_sealed_residual_without_deleting_it(
    monkeypatch,
    tmp_path,
):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.daemon.relocation_state import (
        publish_relocation_marker,
        relocation_staging_path,
    )
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    source.mkdir()
    target = tmp_path / "target"
    staging = relocation_staging_path(target)
    staging.mkdir()
    publish_relocation_marker(
        staging,
        source=source,
        target=target,
        journal_id="a" * 32,
        state="copying",
        payload_sha256=None,
    )
    (staging / "partial.bin").write_bytes(b"partial")
    monkeypatch.setattr(
        relocate_commands,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    plan = relocate_commands.plan_relocate_home(source, target)

    assert plan.allowed is True
    assert plan.residual is not None
    assert plan.residual.path == staging
    assert "restart" in plan.reason
    assert (staging / "partial.bin").is_file()


def test_relocate_rerun_refuses_when_promoted_target_is_the_only_live_copy(
    monkeypatch,
    tmp_path,
):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.daemon.relocation_state import (
        payload_tree_sha256,
        publish_relocation_marker,
    )
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    target = tmp_path / "target"
    target.mkdir()
    live_payload = target / "memory" / "records.jsonl"
    live_payload.parent.mkdir()
    live_payload.write_text('{"id":"only-copy"}\n', encoding="utf-8")
    publish_relocation_marker(
        target,
        source=source,
        target=target,
        journal_id="a" * 32,
        state="verified",
        payload_sha256=payload_tree_sha256(target),
    )
    monkeypatch.setattr(
        relocate_commands,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    plan = relocate_commands.plan_relocate_home(source, target)
    result = relocate_commands.relocate_home(
        source,
        target,
        before_move=lambda: None,
        stop_daemon_fn=lambda _source: False,
        restart_daemon_fn=lambda _target: False,
    )

    assert plan.allowed is False
    assert "source" in plan.reason
    assert result.moved is False
    assert live_payload.read_text(encoding="utf-8") == '{"id":"only-copy"}\n'


def test_relocate_plan_refuses_overlapping_source_and_target(monkeypatch, tmp_path):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    source.mkdir()
    target = source / "nested-target"
    monkeypatch.setattr(
        relocate_commands,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    plan = relocate_commands.plan_relocate_home(source, target)

    assert plan.allowed is False
    assert "overlap" in plan.reason


def test_relocate_plan_refuses_an_inert_source_home(monkeypatch, tmp_path):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.daemon.relocation_state import publish_relocation_marker
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    publish_relocation_marker(
        source,
        source=source,
        target=target,
        journal_id="a" * 32,
        state="copying",
        payload_sha256=None,
        reason="relocate-staging",
    )
    monkeypatch.setattr(
        relocate_commands,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    plan = relocate_commands.plan_relocate_home(source, target)

    assert plan.allowed is False
    assert "inert" in plan.reason


def test_relocate_plan_normalizes_relative_paths_before_sealing(
    monkeypatch,
    tmp_path,
):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.storage.database import FsSafetyVerdict

    monkeypatch.chdir(tmp_path)
    Path("source").mkdir()
    monkeypatch.setattr(
        relocate_commands,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    plan = relocate_commands.plan_relocate_home(Path("source"), Path("target"))

    assert plan.allowed is True
    assert plan.source == tmp_path / "source"
    assert plan.target == tmp_path / "target"


def test_relocate_home_dry_run_still_plans(tmp_path):
    from daecore.cli.commands.relocate import relocate_home

    current = tmp_path / "current"
    current.mkdir()
    target = tmp_path / "local" / "daecore"

    result = relocate_home(current, target, dry_run=True)

    assert result.moved is False
    assert result.dry_run is True
    assert not target.exists()


def test_relocate_home_live_move_stops_and_restarts_daemon(tmp_path):
    """Live move: daemon is stopped, files migrate, marker writes, daemon restarts."""
    from daecore.cli.commands.relocate import relocate_home

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "memory").mkdir()
    (source / "memory" / "records.jsonl").write_text('{"id":"m1"}\n', encoding="utf-8")
    # Mock a running daemon by writing a current-schema pidfile.
    (source / "daemon.pid").write_text(
        json.dumps({"schema": 2, "state": "running", "pid": 12345,
                    "host": "127.0.0.1", "port": 7424}),
        encoding="utf-8",
    )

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
    assert marker_data["set_env"] is True
    assert "DAECORE_HOME" in marker_data["instruction"]
    assert len(marker_data["receipt_hash"]) == 64
    assert not (target / "daecore.retired.json").exists()
    from daecore.daemon.relocation_state import relocation_staging_path

    assert not relocation_staging_path(target).exists()

    # Backup created next to original source.
    assert result.backup is not None
    assert result.backup.exists()
    assert result.backup.name.startswith("source-home.backup-")
    assert (result.backup / "memory" / "records.jsonl").exists()
    retired = json.loads((result.backup / "daecore.retired.json").read_text(encoding="utf-8"))
    assert retired["retired"] is True
    assert retired["reason"] == "relocate-backup"
    assert retired["source"] == str(source)
    assert retired["retired_at"].endswith("Z")


def test_same_filesystem_relocation_renames_source_into_staging(
    monkeypatch,
    tmp_path,
):
    from daecore.cli.commands import relocate as relocate_commands

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text('{"id":"m1"}\n', encoding="utf-8")
    target = tmp_path / "target-home"
    monkeypatch.setattr(
        relocate_commands,
        "copy_relocation_payload",
        lambda *_args: pytest.fail("same-filesystem relocation must not copy staging"),
    )

    result = relocate_commands.relocate_home(
        source,
        target,
        stop_daemon_fn=lambda _source: False,
        restart_daemon_fn=lambda _target: False,
    )

    assert result.moved is True
    assert not source.exists()
    assert (target / "records.jsonl").read_text(encoding="utf-8") == '{"id":"m1"}\n'
    assert result.backup is not None
    assert (result.backup / "records.jsonl").is_file()


def test_cross_filesystem_relocation_keeps_the_sealed_copy_path(
    monkeypatch,
    tmp_path,
):
    from daecore.cli.commands import relocate as relocate_commands

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text('{"id":"m1"}\n', encoding="utf-8")
    target = tmp_path / "target-home"
    copied: list[tuple[Path, Path]] = []
    real_copy = relocate_commands.copy_relocation_payload
    monkeypatch.setattr(relocate_commands, "_same_filesystem", lambda *_args: False)

    def observe_copy(copy_source: Path, staging: Path) -> None:
        copied.append((copy_source, staging))
        real_copy(copy_source, staging)

    monkeypatch.setattr(relocate_commands, "copy_relocation_payload", observe_copy)

    result = relocate_commands.relocate_home(
        source,
        target,
        stop_daemon_fn=lambda _source: False,
        restart_daemon_fn=lambda _target: False,
    )

    assert result.moved is True
    assert copied == [(source, relocate_commands.relocation_staging_path(target))]
    assert (target / "records.jsonl").is_file()


def test_sealed_residual_cleanup_runs_after_cutover_callback(
    monkeypatch,
    tmp_path,
):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.daemon.relocation_state import publish_relocation_marker
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "target"
    target.mkdir()
    publish_relocation_marker(
        target,
        source=source,
        target=target,
        journal_id="a" * 32,
        state="copying",
        payload_sha256=None,
    )
    (target / "partial.bin").write_bytes(b"partial")
    monkeypatch.setattr(
        relocate_commands,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )
    events: list[str] = []
    real_remove = relocate_commands.remove_relocation_residual

    def remove_after_cutover(*args, **kwargs):
        assert events == ["cutover"]
        events.append("cleanup")
        return real_remove(*args, **kwargs)

    monkeypatch.setattr(
        relocate_commands,
        "remove_relocation_residual",
        remove_after_cutover,
    )

    result = relocate_commands.relocate_home(
        source,
        target,
        before_move=lambda: events.append("cutover"),
        journal_id="b" * 32,
        stop_daemon_fn=lambda _source: False,
        restart_daemon_fn=lambda _target: False,
    )

    assert result.moved is True
    assert result.superseded_journal_id == "a" * 32
    assert events == ["cutover", "cleanup"]
    assert (target / "records.jsonl").is_file()
    assert not (target / "partial.bin").exists()


def test_relative_target_rerun_uses_the_normalized_plan_path(
    monkeypatch,
    tmp_path,
):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.daemon.relocation_state import (
        publish_relocation_marker,
        relocation_staging_path,
    )
    from daecore.storage.database import FsSafetyVerdict

    monkeypatch.chdir(tmp_path)
    source = Path("source")
    target = Path("target")
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    staging = relocation_staging_path(target)
    staging.mkdir()
    publish_relocation_marker(
        staging,
        source=source,
        target=target,
        journal_id="a" * 32,
        state="copying",
        payload_sha256=None,
    )
    monkeypatch.setattr(
        relocate_commands,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    result = relocate_commands.relocate_home(
        source,
        target,
        before_move=lambda: None,
        journal_id="b" * 32,
        stop_daemon_fn=lambda _source: False,
        restart_daemon_fn=lambda _target: False,
    )

    assert result.moved is True
    assert result.source == tmp_path / "source"
    assert result.target == tmp_path / "target"
    assert (result.target / "records.jsonl").is_file()


def test_staging_residual_rerun_removes_an_allowed_empty_target_shell(
    monkeypatch,
    tmp_path,
):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.daemon.relocation_state import (
        publish_relocation_marker,
        relocation_staging_path,
    )
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    target = tmp_path / "target"
    staging = relocation_staging_path(target)
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target.mkdir()
    staging.mkdir()
    publish_relocation_marker(
        staging,
        source=source,
        target=target,
        journal_id="a" * 32,
        state="copying",
        payload_sha256=None,
    )
    monkeypatch.setattr(
        relocate_commands,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    result = relocate_commands.relocate_home(
        source,
        target,
        before_move=lambda: None,
        journal_id="b" * 32,
        stop_daemon_fn=lambda _source: False,
        restart_daemon_fn=lambda _target: False,
    )

    assert result.moved is True
    assert (target / "records.jsonl").is_file()


def test_empty_markerless_staging_rerun_completes_without_a_superseded_journal(
    monkeypatch,
    tmp_path,
):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.daemon.relocation_state import relocation_staging_path
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    relocation_staging_path(target).mkdir()
    monkeypatch.setattr(
        relocate_commands,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    result = relocate_commands.relocate_home(
        source,
        target,
        before_move=lambda: None,
        journal_id="b" * 32,
        stop_daemon_fn=lambda _source: False,
        restart_daemon_fn=lambda _target: False,
    )

    assert result.moved is True
    assert result.superseded_journal_id is None
    assert (target / "records.jsonl").is_file()


def test_sealed_residual_changed_at_cutover_is_preserved(
    monkeypatch,
    tmp_path,
):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.daemon.relocation_state import (
        RelocationStateError,
        publish_relocation_marker,
    )
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "target"
    target.mkdir()
    publish_relocation_marker(
        target,
        source=source,
        target=target,
        journal_id="a" * 32,
        state="copying",
        payload_sha256=None,
    )
    partial = target / "partial.bin"
    partial.write_bytes(b"partial")
    monkeypatch.setattr(
        relocate_commands,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    def change_marker() -> None:
        publish_relocation_marker(
            target,
            source=source,
            target=target,
            journal_id="c" * 32,
            state="copying",
            payload_sha256=None,
        )

    with pytest.raises(RelocationStateError, match="changed"):
        relocate_commands.relocate_home(
            source,
            target,
            before_move=change_marker,
            journal_id="b" * 32,
            stop_daemon_fn=lambda _source: False,
            restart_daemon_fn=lambda _target: False,
        )

    assert source.is_dir()
    assert partial.is_file()


def test_fenced_relocation_moves_active_home_and_clears_barrier(
    monkeypatch,
    tmp_path,
):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.daemon.maintenance.intent import read_maintenance_intent
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.relay_support import identity
    from daecore.storage.database import FsSafetyVerdict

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
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)

    activated: list[Path] = []
    monkeypatch.setattr(
        relocate_commands.move,
        "apply_activation",
        lambda plan: activated.append(plan.intended),
    )

    result = relocate_commands._relocate_home_fenced(
        source,
        target,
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


def test_activation_failure_keeps_the_physical_move_truth_and_arms_recovery(
    monkeypatch,
    tmp_path,
):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.cli.commands.relocate.activation import ActivationError
    from daecore.daemon.maintenance.intent import read_maintenance_intent
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.relay_support import identity
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / 'source-home'
    source.mkdir()
    (source / 'operator-note.txt').write_text('preserve\n', encoding='utf-8')
    target = tmp_path / 'target-home'
    monkeypatch.setenv('DAECORE_HOME', str(source))
    monkeypatch.setattr(
        relocate_commands,
        'probe_path_safety',
        lambda path: FsSafetyVerdict('safe', 'ok', 'local', path, False),
    )
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(
        relocate_commands.move,
        'apply_activation',
        lambda _plan: (_ for _ in ()).throw(ActivationError('profile refused')),
    )

    result = relocate_commands._relocate_home_fenced(source, target)

    assert result.moved is True
    assert result.activated is False
    assert result.recovery_required is True
    assert result.successful is False
    assert not source.exists()
    assert (target / 'operator-note.txt').is_file()
    assert read_maintenance_intent() is not None
    assert read_maintenance_manifest() is not None


def test_fenced_relocation_does_not_activate_before_reopen_verifies(
    monkeypatch,
    tmp_path,
):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.daemon import fence as fence_module
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "target-home"
    monkeypatch.setenv("DAECORE_HOME", str(source))
    monkeypatch.setattr(
        relocate_commands,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )
    activations: list[Path] = []
    monkeypatch.setattr(
        relocate_commands.move,
        "apply_activation",
        lambda plan: activations.append(plan.intended) or True,
    )

    class FakeFence:
        def __init__(self, config, operation_context):
            from daecore.operations.lease import acquire_operation_admission_lease

            self.config = config
            self.operation_context = operation_context
            admission_lease = acquire_operation_admission_lease(exclusive=True)
            assert admission_lease is not None
            operation_context.bind_admission_lease(admission_lease)
            operation_context._set_offline_phase("fenced")
            self.manifest = SimpleNamespace(phase=MaintenancePhase.FENCED)
            self.daemon_was_running = False

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def mark_cutover(self):
            self.manifest.phase = MaintenancePhase.CUTOVER
            self.operation_context._set_offline_phase("cutover")

        def release_home_local_daemon_lock(self):
            return None

        def begin_verification(self, **_kwargs):
            raise RuntimeError("injected verification failure")

    monkeypatch.setattr(
        fence_module,
        "enter_offline_maintenance",
        lambda config, *, operation_context, **_kwargs: FakeFence(
            config,
            operation_context,
        ),
    )

    with pytest.raises(RuntimeError, match="verification failure"):
        relocate_commands._relocate_home_fenced(source, target)

    assert activations == []


def test_fenced_relocation_rebinds_runtime_to_the_normalized_target(
    monkeypatch,
    tmp_path,
):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.daemon import fence as fence_module
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.operations.lease import acquire_operation_admission_lease
    from daecore.storage.database import FsSafetyVerdict

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = Path("target-home")
    normalized_target = tmp_path / target
    monkeypatch.setenv("DAECORE_HOME", str(source))
    monkeypatch.setattr(
        relocate_commands,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )
    observed: dict[str, Path | str] = {}

    class FakeFence:
        def __init__(self, config, operation_context):
            self.config = config
            self.operation_context = operation_context
            admission_lease = acquire_operation_admission_lease(exclusive=True)
            assert admission_lease is not None
            operation_context.bind_admission_lease(admission_lease)
            operation_context._set_offline_phase("fenced")
            self.manifest = SimpleNamespace(phase=MaintenancePhase.FENCED)
            self.daemon_was_running = False

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def mark_cutover(self):
            self.manifest.phase = MaintenancePhase.CUTOVER
            self.operation_context._set_offline_phase("cutover")

        def release_home_local_daemon_lock(self):
            return None

        def begin_verification(self, **_kwargs):
            observed["env"] = os.environ["DAECORE_HOME"]
            observed["config"] = self.config.repo_root

        def reopen(self):
            return None

    monkeypatch.setattr(
        fence_module,
        "enter_offline_maintenance",
        lambda config, *, operation_context, **_kwargs: FakeFence(
            config,
            operation_context,
        ),
    )

    activated: list[Path] = []
    monkeypatch.setattr(
        relocate_commands.move,
        "apply_activation",
        lambda plan: activated.append(plan.intended),
    )

    result = relocate_commands._relocate_home_fenced(
        source,
        target,
    )

    assert result.target == normalized_target
    assert observed == {
        "env": str(normalized_target),
        "config": normalized_target,
    }


def test_relocate_moves_source_from_unsafe_named_path(monkeypatch, tmp_path):
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.storage.database import FsSafetyVerdict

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


def test_relocate_home_moves_data_without_activating(tmp_path, monkeypatch):
    """The data move never writes activation state of its own.

    Activation is applied once, by the fenced coordinator, after the moved
    home reopens and verifies. A mover that also activated would repoint
    future processes at a home that had not yet proved itself readable.
    """
    from daecore.cli.commands.relocate import relocate_home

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
        stop_daemon_fn=lambda _src: False,
        restart_daemon_fn=lambda _tgt: True,
    )

    assert result.moved is True
    assert result.activated is False

    # Both profile files unchanged.
    assert bashrc.read_text(encoding="utf-8") == "# bashrc\n"
    assert zshrc.read_text(encoding="utf-8") == "# zshrc\n"


def test_relocate_home_no_daemon_pidfile_still_moves(tmp_path):
    """No daemon → stop_daemon returns False; move still proceeds; restart skipped."""
    from daecore.cli.commands.relocate import relocate_home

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
    from daecore.cli.commands.relocate import stop_daemon

    source = tmp_path / "empty-home"
    source.mkdir()

    assert stop_daemon(source) is False


def test_stop_daemon_returns_false_on_dead_pidfile(tmp_path):
    """Stale pidfile with dead pid — stop_daemon must not signal anyone."""
    from daecore.cli.commands.relocate import stop_daemon

    source = tmp_path / "stale-home"
    source.mkdir()
    # PID 0 is reserved on every supported platform → never alive.
    (source / "daemon.pid").write_text(
        json.dumps({"schema": 2, "state": "running", "pid": 0,
                    "host": "127.0.0.1", "port": 7424}),
        encoding="utf-8",
    )

    assert stop_daemon(source) is False


def test_stop_daemon_reports_failure_when_force_kill_does_not_settle(
    monkeypatch, tmp_path,
):
    from daecore.cli.commands.relocate import move

    source = tmp_path / 'home'
    source.mkdir()
    clock = iter([0.0, 1.0, 2.0, 4.0])
    monkeypatch.setattr(move, '_read_daemon_pid', lambda _source: 4242)
    monkeypatch.setattr('daecore.daemon.process_control.process_alive', lambda _pid: True)
    monkeypatch.setattr(move, '_send_terminate', lambda _pid: None)
    monkeypatch.setattr(move, '_send_force_kill', lambda _pid: None)
    monkeypatch.setattr(move.time, 'monotonic', lambda: next(clock))
    monkeypatch.setattr(move.time, 'sleep', lambda _seconds: None)

    assert move.stop_daemon(source, timeout=0.0) is False


# --- A relocation backup must be inert from its first byte ---


def test_relocate_backup_survives_crash_mid_copy_as_inert(monkeypatch, tmp_path):
    """A crash mid-copytree must still leave the backup dir INERT (its
    retired marker present and valid) even though the payload copy never
    finished — proving the marker-before-copy ordering, not just the
    happy-path end state.
    """
    from daecore.cli.commands import relocate as relocate_commands
    from daecore.daemon.relocation_state import normalize_relocation_path
    from daecore.storage import database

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

    # Marker is complete despite the content copy never finishing.
    marker = json.loads((backup / "daecore.retired.json").read_text(encoding="utf-8"))
    assert marker["retired"] is True
    assert marker["reason"] == "relocate-backup"
    assert marker["source"] == str(normalize_relocation_path(source))
    verdict = database.probe_path_safety(backup)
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
    from daecore.storage import database

    backup = tmp_path / "source-home.backup-20260101T000000Z"
    backup.mkdir()
    (backup / "records.jsonl").write_text("{}\n", encoding="utf-8")
    (backup / "daecore.retired.json").write_text(
        '{"retired": tr',
        encoding="utf-8",
    )

    verdict = database.probe_path_safety(backup)

    assert verdict.status == "unsafe"
    assert verdict.rule == "retired-marker"
    with pytest.raises(database.StoreFsUnsafeError, match="retired-marker"):
        database.ensure_active_store_fs(backup)


@pytest.mark.skipif(os.name != "nt", reason="console windows exist only on Windows")
def test_relocation_restart_starts_its_launcher_without_a_window(monkeypatch, tmp_path):
    import subprocess
    import sys

    from daecore.cli.commands import relocate as relocate_commands

    launched: list[tuple[list[str], int]] = []
    monkeypatch.setattr("daecore.daemon.spawn_guard.daemon_spawn_refusal", lambda: None)
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda cmd, **kwargs: launched.append((cmd, kwargs.get("creationflags", 0))),
    )

    assert relocate_commands.restart_daemon(tmp_path / "home") is True

    [(cmd, flags)] = launched
    assert flags & subprocess.CREATE_NO_WINDOW
    assert not flags & subprocess.DETACHED_PROCESS
    assert cmd[0] == str(Path(sys.executable).with_name('python.exe'))
