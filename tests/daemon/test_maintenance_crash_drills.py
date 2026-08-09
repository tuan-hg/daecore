from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from daecore.daemon.lifecycle_gate import read_lifecycle_decision
from daecore.daemon.maintenance.intent import read_maintenance_intent
from daecore.daemon.maintenance.manifest import read_maintenance_manifest
from daecore.daemon.maintenance.status import read_maintenance_status
from daecore.daemon.spawn_guard import daemon_spawn_refusal
from tests._helpers.processes import kill_process_tree

_CRASH_OWNER = textwrap.dedent(
    """
    import os
    import sys
    import threading
    from pathlib import Path

    from daecore.daemon.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
    from daecore.daemon.maintenance.intent import begin_maintenance_intent
    from daecore.daemon.maintenance.manifest import (
        InstallationIdentity,
        MaintenancePhase,
        begin_maintenance_manifest,
        transition_maintenance_manifest,
    )
    from daecore.operations.registry import policy_binding_for
    from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION
    from daecore.storage.schema import SCHEMA_VERSION


    def identity(seed: str) -> InstallationIdentity:
        return InstallationIdentity(
            runtime_fingerprint=seed * 32,
            store_semantic_sha256=seed * 64,
            store_schema_version=str(ENCRYPTED_SCHEMA_VERSION),
            store_record_count=12,
            projection_outbox_count=2,
            projection_outbox_max_seq=19,
            index_generation=7,
            index_pointer_sha256=seed * 64,
            index_semantic_sha256=seed * 64,
            index_schema_version=str(SCHEMA_VERSION),
            index_config_hash=seed * 16,
            index_chunk_count=120,
            source_indexed_at_micro="1784300000.25",
            config_sha256=seed * 64,
            config_index_signature=seed * 16,
            captured_at="2026-07-17T12:00:00Z",
        )


    phase = sys.argv[1]
    ready = Path(sys.argv[2])
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation="daecore.cli.store.restore",
    )
    assert attempt.lease is not None
    lease = attempt.lease
    intent = begin_maintenance_intent(lease=lease)
    if phase != "intent_only":
        manifest = begin_maintenance_manifest(
            lease=lease,
            intent=intent,
            operation_journal_kind="crash-drill",
            operation_journal_id="journal-1",
            daemon_was_running=True,
            operation_binding=policy_binding_for("daecore.cli.store.restore"),
        )
        if phase != "entering":
            manifest = transition_maintenance_manifest(
                lease=lease,
                expected_manifest_hash=manifest.manifest_hash,
                target_phase=MaintenancePhase.FENCED,
                installation_identity=identity("a"),
            )
        if phase == "cutover":
            manifest = transition_maintenance_manifest(
                lease=lease,
                expected_manifest_hash=manifest.manifest_hash,
                target_phase=MaintenancePhase.CUTOVER,
            )
        elif phase == "rollback":
            manifest = transition_maintenance_manifest(
                lease=lease,
                expected_manifest_hash=manifest.manifest_hash,
                target_phase=MaintenancePhase.ROLLBACK,
            )
        elif phase in {"verifying", "reopening"}:
            manifest = transition_maintenance_manifest(
                lease=lease,
                expected_manifest_hash=manifest.manifest_hash,
                target_phase=MaintenancePhase.VERIFYING,
                installation_identity=identity("b"),
            )
            if phase == "reopening":
                manifest = transition_maintenance_manifest(
                    lease=lease,
                    expected_manifest_hash=manifest.manifest_hash,
                    target_phase=MaintenancePhase.REOPENING,
                    verification_sha256="f" * 64,
                )
    ready.write_text("ready", encoding="utf-8")
    threading.Event().wait(300)
    os._exit(92)
    """
)


@pytest.fixture
def isolated_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "system-home"))
    monkeypatch.setenv(
        "DAECORE_MEMORY_HOME",
        str(tmp_path / "memory-home" / "projects"),
    )
    if os.name == "nt":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    else:
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))


def _kill_owner(phase: str, ready: Path) -> None:
    env = os.environ.copy()
    source_root = str(Path(__file__).resolve().parents[2] / "src")
    env["PYTHONPATH"] = os.pathsep.join(
        value
        for value in (source_root, env.get("PYTHONPATH"))
        if value
    )
    process = subprocess.Popen(
        [sys.executable, "-c", _CRASH_OWNER, phase, str(ready)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 10.0
    while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)
    if not ready.exists():
        stdout, stderr = process.communicate(timeout=5)
        pytest.fail(
            f"crash-drill owner did not arm state: exit={process.returncode}; "
            f"stdout={stdout!r}; stderr={stderr!r}"
        )
    kill_process_tree(process)


@pytest.mark.parametrize(
    ("crash_phase", "persisted_phase"),
    [
        ("intent_only", None),
        ("entering", "entering"),
        ("fenced", "fenced"),
        ("cutover", "cutover"),
        ("verifying", "verifying"),
        ("rollback", "rollback"),
        ("reopening", "reopening"),
    ],
)
def test_owner_death_preserves_barrier_and_requires_recovery(
    isolated_control: None,
    tmp_path: Path,
    crash_phase: str,
    persisted_phase: str | None,
) -> None:
    _kill_owner(crash_phase, tmp_path / "owner-ready")

    assert read_lifecycle_decision().active is False
    assert read_maintenance_intent() is not None
    manifest = read_maintenance_manifest()
    if persisted_phase is None:
        assert manifest is None
    else:
        assert manifest is not None
        assert manifest.phase.value == persisted_phase

    status = read_maintenance_status()
    assert status.active is True
    assert status.recovery_required is True
    assert daemon_spawn_refusal() is not None
