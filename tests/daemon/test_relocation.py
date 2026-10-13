from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import daecore.daemon.relocation_state as relocation_state
import daecore.home_activation as home_activation
import daecore.storage.database as database
from daecore.daemon.relocation import plan_relocate_home
from daecore.home_activation import apply_activation, restore_activation

pytestmark = pytest.mark.usefixtures("isolated_home_profiles")


def test_relocate_home_refuses_virtualized_target(tmp_path):
    from daecore.daemon.relocation import plan_relocate_home

    current = tmp_path / "current"
    current.mkdir()
    target = tmp_path / "OneDrive" / "daecore"

    plan = plan_relocate_home(current, target)

    assert plan.allowed is False
    assert "store relocate" in plan.action_hint


def test_relocate_plan_refuses_property_unsafe_target_with_rule(monkeypatch, tmp_path):
    from daecore.daemon import relocation
    from daecore.storage.database import FsSafetyVerdict

    current = tmp_path / "current"
    current.mkdir()
    target = tmp_path / "mapped" / "daecore"
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict(
            "unsafe",
            "drive-remote",
            "injected remote volume",
            path,
            False,
        ),
    )

    plan = relocation.plan_relocate_home(current, target)

    assert plan.allowed is False
    assert "drive-remote" in plan.reason
    assert "injected remote volume" in plan.reason


def test_relocate_plan_refuses_indeterminate_target(monkeypatch, tmp_path):
    from daecore.daemon import relocation
    from daecore.storage.database import FsSafetyVerdict

    current = tmp_path / "current"
    current.mkdir()
    target = tmp_path / "unknown" / "daecore"
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict(
            "indeterminate",
            "resolve-failed",
            "injected resolution failure",
            path,
            False,
        ),
    )

    plan = relocation.plan_relocate_home(current, target)

    assert plan.allowed is False
    assert "resolve-failed" in plan.reason


def test_relocate_plan_requires_original_recovery_for_a_sealed_residual(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon import relocation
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
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    plan = relocation.plan_relocate_home(source, target)

    assert plan.allowed is False
    assert 'original maintenance recovery journal' in plan.reason
    assert (staging / "partial.bin").is_file()


def test_relocate_rerun_refuses_when_promoted_target_is_the_only_live_copy(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon import relocation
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
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    plan = relocation.plan_relocate_home(source, target)
    result = relocation.move_home_payload(
        relocation.plan_relocate_home(source, target),
        before_move=lambda: None,
    )

    assert plan.allowed is False
    assert "source" in plan.reason
    assert result.moved is False
    assert live_payload.read_text(encoding="utf-8") == '{"id":"only-copy"}\n'


def test_relocate_plan_refuses_overlapping_source_and_target(monkeypatch, tmp_path):
    from daecore.daemon import relocation
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    source.mkdir()
    target = source / "nested-target"
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    plan = relocation.plan_relocate_home(source, target)

    assert plan.allowed is False
    assert "overlap" in plan.reason


def test_relocate_plan_refuses_an_inert_source_home(monkeypatch, tmp_path):
    from daecore.daemon import relocation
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
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    plan = relocation.plan_relocate_home(source, target)

    assert plan.allowed is False
    assert "inert" in plan.reason


def test_relocate_plan_normalizes_relative_paths_before_sealing(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon import relocation
    from daecore.storage.database import FsSafetyVerdict

    monkeypatch.chdir(tmp_path)
    Path("source").mkdir()
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    plan = relocation.plan_relocate_home(Path("source"), Path("target"))

    assert plan.allowed is True
    assert plan.source == tmp_path / "source"
    assert plan.target == tmp_path / "target"


def test_relocate_home_dry_run_still_plans(tmp_path):
    from daecore.daemon.relocation import move_home_payload

    current = tmp_path / "current"
    current.mkdir()
    target = tmp_path / "local" / "daecore"

    result = move_home_payload(plan_relocate_home(current, target), dry_run=True)

    assert result.moved is False
    assert result.dry_run is True
    assert not target.exists()


def test_payload_move_preserves_files_backup_and_sealed_receipt(tmp_path):
    """Payload movement retains bytes, inert backup, and exact receipt identity."""
    from daecore.daemon.relocation import move_home_payload

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "memory").mkdir()
    (source / "memory" / "records.jsonl").write_text('{"id":"m1"}\n', encoding="utf-8")
    # Mock a running daemon by writing a current-schema pidfile.
    (source / "daemon.pid").write_text(
        json.dumps({"schema": 3, "state": "running", "pid": 12345,
                    "host": "127.0.0.1", "port": 7424}),
        encoding="utf-8",
    )

    target = tmp_path / "local" / "daecore"

    result = move_home_payload(
        plan_relocate_home(source, target),
        dry_run=False,
    )

    assert result.moved is True
    assert result.dry_run is False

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
    from daecore.daemon import relocation

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text('{"id":"m1"}\n', encoding="utf-8")
    target = tmp_path / "target-home"
    monkeypatch.setattr(
        relocation_state,
        "copy_relocation_payload",
        lambda *_args: pytest.fail("same-filesystem relocation must not copy staging"),
    )

    result = relocation.move_home_payload(
        relocation.plan_relocate_home(source, target),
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
    from daecore.daemon import relocation

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text('{"id":"m1"}\n', encoding="utf-8")
    target = tmp_path / "target-home"
    copied: list[tuple[Path, Path]] = []
    real_copy = relocation_state.copy_relocation_payload
    monkeypatch.setattr(relocation, "_same_filesystem", lambda *_args: False)

    def observe_copy(copy_source: Path, staging: Path) -> None:
        copied.append((copy_source, staging))
        real_copy(copy_source, staging)

    monkeypatch.setattr(relocation_state, "copy_relocation_payload", observe_copy)

    result = relocation.move_home_payload(
        relocation.plan_relocate_home(source, target),
    )

    assert result.moved is True
    assert copied == [(source, relocation.relocation_staging_path(target))]
    assert (target / "records.jsonl").is_file()


@pytest.mark.skipif(os.name == 'nt', reason='POSIX runtime executable permissions')
def test_cross_filesystem_move_and_rollback_keep_private_executables(tmp_path, monkeypatch):
    import stat

    from daecore.daemon import relocation
    from daecore.daemon.relocation_recovery import _restore_backup_if_absent
    from daecore.private_files import create_private_directory

    source, target = tmp_path / 'source', tmp_path / 'target'
    runtime = source / 'runtime/bin'
    runtime.mkdir(parents=True)
    for name, mode in [('python', 0o755), ('settings', 0o644)]:
        (runtime / name).write_bytes(b'runtime payload')
        (runtime / name).chmod(mode)
    monkeypatch.setattr(relocation, '_same_filesystem', lambda *_args: False)
    result = relocation.move_home_payload(relocation.plan_relocate_home(source, target))
    assert result.moved and result.backup is not None
    restored = tmp_path / 'restored'
    create_private_directory(restored)
    _restore_backup_if_absent(result.backup, restored)
    for root in (target, result.backup, restored):
        for name, mode in [('python', 0o700), ('settings', 0o600)]:
            path = root / 'runtime/bin' / name
            assert stat.S_IMODE(path.stat().st_mode) == mode
            assert path.read_bytes() == b'runtime payload'


def test_new_maintenance_cannot_delete_a_forged_copying_marker(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon import relocation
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
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )
    events: list[str] = []
    real_remove = relocation_state.remove_relocation_residual

    def remove_after_cutover(*args, **kwargs):
        assert events == ["cutover"]
        events.append("cleanup")
        return real_remove(*args, **kwargs)

    monkeypatch.setattr(
        relocation_state,
        "remove_relocation_residual",
        remove_after_cutover,
    )

    result = relocation.move_home_payload(
        relocation.plan_relocate_home(source, target),
        before_move=lambda: events.append("cutover"),
        journal_id="b" * 32,
    )

    assert result.moved is False
    assert result.superseded_journal_id is None
    assert events == []
    assert (source / "records.jsonl").read_text(encoding='utf-8') == '{}\n'
    assert (target / "partial.bin").read_bytes() == b'partial'
    assert not list(tmp_path.glob('source.backup-*'))


def test_relative_target_rerun_uses_the_normalized_plan_path(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon import relocation
    from daecore.daemon.relocation_state import (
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
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    result = relocation.move_home_payload(
        relocation.plan_relocate_home(source, target),
        before_move=lambda: None,
        journal_id="b" * 32,
    )

    assert result.moved is True
    assert result.source == tmp_path / "source"
    assert result.target == tmp_path / "target"
    assert (result.target / "records.jsonl").is_file()


def test_staging_residual_rerun_removes_an_allowed_empty_target_shell(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon import relocation
    from daecore.daemon.relocation_state import (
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
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    result = relocation.move_home_payload(
        relocation.plan_relocate_home(source, target),
        before_move=lambda: None,
        journal_id="b" * 32,
    )

    assert result.moved is True
    assert (target / "records.jsonl").is_file()


def test_empty_markerless_staging_rerun_completes_without_a_superseded_journal(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon import relocation
    from daecore.daemon.relocation_state import relocation_staging_path
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    relocation_staging_path(target).mkdir()
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )

    result = relocation.move_home_payload(
        relocation.plan_relocate_home(source, target),
        before_move=lambda: None,
        journal_id="b" * 32,
    )

    assert result.moved is True
    assert result.superseded_journal_id is None
    assert (target / "records.jsonl").is_file()


def test_recovery_residual_changed_after_classification_is_preserved(
    monkeypatch,
    tmp_path,
):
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
        database,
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

    residual = relocation_state.classify_relocation_residual(source, target, journal_id='a' * 32)
    change_marker()
    with pytest.raises(RelocationStateError, match='journal|changed'):
        relocation_state.remove_relocation_residual(residual, source=source, target=target, journal_id='a' * 32)

    assert source.is_dir()
    assert partial.is_file()


def test_fenced_relocation_moves_active_home_and_clears_barrier(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon import relocation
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
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )
    monkeypatch.setattr(
        relocation,
        "restart_daemon",
        lambda _target: pytest.fail("an inactive daemon must not be started"),
    )
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)

    activated: list[Path] = []
    monkeypatch.setattr(
        home_activation,
        "apply_activation",
        lambda plan: activated.append(plan.intended),
    )

    result = relocation.relocate_home(
        relocation.plan_relocate_home(source, target),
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
    from daecore.daemon import relocation
    from daecore.daemon.maintenance.intent import read_maintenance_intent
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.home_activation import ActivationError
    from daecore.relay_support import identity
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / 'source-home'
    source.mkdir()
    (source / 'operator-note.txt').write_text('preserve\n', encoding='utf-8')
    target = tmp_path / 'target-home'
    monkeypatch.setenv('DAECORE_HOME', str(source))
    monkeypatch.setattr(
        database,
        'probe_path_safety',
        lambda path: FsSafetyVerdict('safe', 'ok', 'local', path, False),
    )
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(
        home_activation,
        'apply_activation',
        lambda _plan: (_ for _ in ()).throw(ActivationError('profile refused')),
    )

    result = relocation.relocate_home(relocation.plan_relocate_home(source, target))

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
    from daecore.daemon import fence as fence_module
    from daecore.daemon import relocation
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "target-home"
    monkeypatch.setenv("DAECORE_HOME", str(source))
    monkeypatch.setattr(
        database,
        "probe_path_safety",
        lambda path: FsSafetyVerdict("safe", "ok", "local", path, False),
    )
    activations: list[Path] = []
    monkeypatch.setattr(
        home_activation,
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
        relocation.relocate_home(relocation.plan_relocate_home(source, target))

    assert activations == []


def test_reopen_failure_restores_activation_and_keeps_recovery_closed(
    tmp_path, monkeypatch, isolated_home_profiles,
):
    from daecore.daemon import relocation
    from daecore.daemon.fence import OfflineMaintenanceFence
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.relay_support import identity

    source = tmp_path / 'source-home'
    source.mkdir()
    (source / 'operator-note').write_bytes(b'preserve')
    target = tmp_path / 'target-home'
    profiles = [isolated_home_profiles / name for name in ('.bashrc', '.zshrc')]
    for profile in profiles:
        profile.write_bytes(b'# exact preimage\r\nexport KEEP=yes\r\n')
    before = [profile.read_bytes() for profile in profiles]
    monkeypatch.setenv('DAECORE_HOME', str(source))
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(home_activation, 'apply_activation', apply_activation)
    monkeypatch.setattr(home_activation, 'restore_activation', restore_activation)
    real_reopen = OfflineMaintenanceFence.reopen

    def refuse_reopen(fence):
        assert fence.manifest.phase is MaintenancePhase.VERIFYING
        assert home_activation.read_activation() == str(target)
        raise RuntimeError('reopen failed after activation')

    monkeypatch.setattr(OfflineMaintenanceFence, 'reopen', refuse_reopen)
    with pytest.raises(RuntimeError, match='reopen failed after activation'):
        relocation.relocate_home(relocation.plan_relocate_home(source, target))

    assert not source.exists()
    assert (target / 'operator-note').read_bytes() == b'preserve'
    assert [profile.read_bytes() for profile in profiles] == before
    assert home_activation.read_activation() is None
    assert read_maintenance_manifest().phase is MaintenancePhase.RECOVERY_REQUIRED

    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery

    monkeypatch.setattr(OfflineMaintenanceFence, 'reopen', real_reopen)
    recovered = attempt_automatic_maintenance_recovery(restart_daemon=False)
    assert recovered.recovered, recovered.reason
    assert os.environ['DAECORE_HOME'] == str(source)
    assert not target.exists()
    assert (source / 'operator-note').read_bytes() == b'preserve'
    assert [profile.read_bytes() for profile in profiles] == before
    assert read_maintenance_manifest() is None


def test_fenced_relocation_rebinds_runtime_to_the_normalized_target(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon import fence as fence_module
    from daecore.daemon import relocation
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
        database,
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
        home_activation,
        "apply_activation",
        lambda plan: activated.append(plan.intended),
    )

    result = relocation.relocate_home(
        relocation.plan_relocate_home(source, target),
    )

    assert result.target == normalized_target
    assert observed == {
        "env": str(normalized_target),
        "config": normalized_target,
    }


def test_relocate_moves_source_from_unsafe_named_path(monkeypatch, tmp_path):
    from daecore.daemon import relocation
    from daecore.storage.database import FsSafetyVerdict

    source = tmp_path / "OneDrive" / "source-home"
    source.mkdir(parents=True)
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "local" / "daecore"
    probed: list[Path] = []

    def safe_target(path):
        probed.append(path)
        return FsSafetyVerdict("safe", "ok", "local", path, False)

    monkeypatch.setattr(database, "probe_path_safety", safe_target)

    result = relocation.move_home_payload(
        relocation.plan_relocate_home(source, target),
    )

    assert result.moved is True
    # Resolve the displayed plan, then revalidate its destination before moving.
    assert probed == [target, target]
    assert (target / "records.jsonl").exists()


def test_relocate_home_moves_data_without_activating(tmp_path, monkeypatch):
    """The data move never writes activation state of its own.

    Activation is applied once, by the fenced coordinator, after the moved
    home reopens and verifies. A mover that also activated would repoint
    future processes at a home that had not yet proved itself readable.
    """
    from daecore.daemon.relocation import move_home_payload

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

    result = move_home_payload(
        plan_relocate_home(source, target),
        dry_run=False,
    )

    assert result.moved is True
    assert result.activated is False

    # Both profile files unchanged.
    assert bashrc.read_text(encoding="utf-8") == "# bashrc\n"
    assert zshrc.read_text(encoding="utf-8") == "# zshrc\n"










# --- A relocation backup must be inert from its first byte ---


def test_relocate_backup_survives_crash_mid_copy_as_inert(monkeypatch, tmp_path):
    """A crash mid-copytree must still leave the backup dir INERT (its
    retired marker present and valid) even though the payload copy never
    finished — proving the marker-before-copy ordering, not just the
    happy-path end state.
    """
    from daecore.daemon import relocation
    from daecore.daemon.relocation_state import normalize_relocation_path
    from daecore.storage import database

    source = tmp_path / "source-home"
    source.mkdir()
    (source / "records.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "local" / "daecore"

    def crashing_copytree(_src, _dst, **_kwargs):
        raise OSError("simulated crash mid-copy")

    monkeypatch.setattr(relocation, "copy_private_tree", crashing_copytree)

    with pytest.raises(OSError, match="simulated crash"):
        relocation.move_home_payload(
            relocation.plan_relocate_home(source, target),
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

    from daecore.daemon import relocation

    launched: list[tuple[list[str], int]] = []
    monkeypatch.setattr("daecore.daemon.spawn_guard.daemon_spawn_refusal", lambda: None)
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda cmd, **kwargs: launched.append((cmd, kwargs.get("creationflags", 0))),
    )

    assert relocation.restart_daemon(tmp_path / "home") is True

    [(cmd, flags)] = launched
    assert flags & subprocess.CREATE_NO_WINDOW
    assert not flags & subprocess.DETACHED_PROCESS
    assert cmd[0] == str(Path(sys.executable).with_name('python.exe'))
