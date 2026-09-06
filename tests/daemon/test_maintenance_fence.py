from __future__ import annotations

import contextlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon.lifecycle_gate import read_lifecycle_decision
from daecore.daemon.maintenance import fence as fence_module
from daecore.daemon.maintenance.fence import (
    DaemonStopResult,
    MaintenanceFenceError,
    enter_offline_maintenance,
)
from daecore.daemon.maintenance.intent import read_maintenance_intent
from daecore.daemon.maintenance.manifest import (
    InstallationIdentity,
    MaintenancePhase,
    read_maintenance_manifest,
)
from daecore.daemon.maintenance.verification import (
    MaintenanceVerification,
    installation_identity_sha256,
)
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION
from daecore.storage.schema import SCHEMA_VERSION

_CLASSIFIER_OPERATION = "daecore.cli.memory.reclassify.apply"
_RESTORE_OPERATION = "daecore.cli.store.restore"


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


def _identity(seed: str = "a") -> InstallationIdentity:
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


def _config(tmp_path: Path):
    return SimpleNamespace(index_path=tmp_path / "index.db")


def _verification(seed: str = "b") -> MaintenanceVerification:
    identity = _identity(seed)
    return MaintenanceVerification(
        selected_identity=identity,
        selected_identity_sha256=installation_identity_sha256(identity),
        operation_verification_sha256="e" * 64,
        verification_sha256="f" * 64,
    )


def test_entry_stops_daemon_holds_lock_then_captures_frozen_identity(
    isolated_control: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    def stop(_intent, *, timeout_sec):
        events.append(f"stop:{timeout_sec}")
        return DaemonStopResult(was_running=True, detail="stopped")

    @contextlib.contextmanager
    def daemon_lock():
        events.append("lock-enter")
        try:
            yield object()
        finally:
            events.append("lock-exit")

    monkeypatch.setattr(fence_module, "_quiesce_and_stop_daemon", stop)
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: True)
    monkeypatch.setattr(fence_module, "_daemon_lock_context", daemon_lock)
    monkeypatch.setattr(
        fence_module,
        "capture_installation_identity",
        lambda _config: events.append("identity") or _identity(),
    )

    with operation_scope(_CLASSIFIER_OPERATION, initiator=Initiator.CLI) as operation:
        handle = enter_offline_maintenance(
            _config(tmp_path),
            operation_context=operation,
            operation_journal_kind="classifier-promotion",
            operation_journal_id="promotion-1",
            timeout_sec=4.0,
        )
        try:
            assert events == ["stop:4.0", "lock-enter", "identity"]
            assert handle.manifest.phase is MaintenancePhase.FENCED
            assert handle.manifest.frozen_identity == _identity()
            assert read_maintenance_intent() is not None
        finally:
            handle.defer_to_recovery()

    assert events[-1] == "lock-exit"
    assert read_maintenance_manifest().phase is MaintenancePhase.RECOVERY_REQUIRED
    assert read_lifecycle_decision().active is False


def test_entry_never_extends_the_caller_timeout_for_admission(
    isolated_control: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_timeouts: list[float] = []
    real_acquire = fence_module.acquire_operation_admission_lease
    clock = iter((100.0, 102.5))

    monkeypatch.setattr(
        fence_module,
        "_quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(False, "not running"),
    )
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: False)
    monkeypatch.setattr(
        fence_module,
        "capture_installation_identity",
        lambda _config: _identity(),
    )
    monkeypatch.setattr(
        fence_module,
        "time",
        SimpleNamespace(monotonic=lambda: next(clock)),
    )

    def acquire(*, exclusive: bool, timeout_sec: float):
        observed_timeouts.append(timeout_sec)
        return real_acquire(exclusive=exclusive, timeout_sec=timeout_sec)

    monkeypatch.setattr(
        fence_module,
        "acquire_operation_admission_lease",
        acquire,
    )

    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        handle = enter_offline_maintenance(
            _config(tmp_path),
            operation_context=operation,
            operation_journal_kind="store-restore-v1",
            operation_journal_id="restore-timeout-budget",
            timeout_sec=2.0,
        )
        handle.defer_to_recovery()

    assert observed_timeouts == [0.0]


def test_safe_entry_failure_removes_provisional_barriers(
    isolated_control: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_stop(_intent, *, timeout_sec):
        raise fence_module._SafeMaintenanceEntryError("daemon quiescence failed")

    monkeypatch.setattr(fence_module, "_quiesce_and_stop_daemon", fail_stop)
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: False)

    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        with pytest.raises(MaintenanceFenceError, match="quiescence failed"):
            enter_offline_maintenance(
                _config(tmp_path),
                operation_context=operation,
                operation_journal_kind="store-restore",
                operation_journal_id="restore-1",
            )

    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None
    assert read_lifecycle_decision().active is False


def test_unproven_daemon_identity_is_a_safe_entry_abort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing was sent to a listener that cannot prove the secret, so the
    provisional entry unwinds instead of leaving the installation awaiting
    recovery; the challenge is retried before giving up."""
    seen_attempts: list[int] = []

    def no_credential(_host, _port, *, timeout, attempts=1):
        seen_attempts.append(attempts)
        return None

    monkeypatch.setattr(fence_module, "_admin_credential", no_credential)
    intent = SimpleNamespace(intent_hash="a" * 64, correlation_id="b" * 32)

    with pytest.raises(
        fence_module._SafeMaintenanceEntryError, match="did not prove its identity",
    ):
        fence_module._request_daemon_quiescence(
            "127.0.0.1", 7424, intent, timeout_sec=3.0,
        )

    assert seen_attempts == [3]


def test_ambiguous_entry_failure_leaves_durable_recovery_barrier(
    isolated_control: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_stop(_intent, *, timeout_sec):
        raise MaintenanceFenceError("daemon quiescence outcome is unknown")

    monkeypatch.setattr(fence_module, "_quiesce_and_stop_daemon", fail_stop)
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: True)

    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        with pytest.raises(MaintenanceFenceError, match="outcome is unknown"):
            enter_offline_maintenance(
                _config(tmp_path),
                operation_context=operation,
                operation_journal_kind="store-restore",
                operation_journal_id="restore-ambiguous",
            )

    assert read_maintenance_intent() is not None
    assert read_maintenance_manifest().phase is MaintenancePhase.RECOVERY_REQUIRED
    assert read_lifecycle_decision().active is False


def test_reopen_treats_mid_window_user_disable_as_deliberate_service_posture(
    isolated_control: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.sentinel.lifecycle import disable

    monkeypatch.setattr(
        fence_module,
        "_quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(True, "stopped"),
    )
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: True)
    monkeypatch.setattr(
        fence_module,
        "capture_installation_identity",
        lambda _config: _identity(),
    )
    monkeypatch.setattr(
        fence_module,
        "verify_reopen_state",
        lambda *_args, **_kwargs: _verification("a"),
    )
    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        handle = enter_offline_maintenance(
            _config(tmp_path),
            operation_context=operation,
            operation_journal_kind="store-restore-v1",
            operation_journal_id="encrypt-user-disable",
        )
        handle.begin_verification(
            expected_identity_sha256=installation_identity_sha256(_identity()),
            operation_verification_sha256="e" * 64,
        )
        with operation_scope("daecore.cli.disable", initiator=Initiator.CLI):
            assert disable(scope="user")[0].status == "created"

        handle.reopen()

    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None
    assert read_lifecycle_decision().active is False


def test_daemon_identity_change_during_quiescence_refuses_termination(
    isolated_control: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.scripts import mcp_launcher

    pid_reads = iter((101, 202))
    terminated: list[int] = []
    intent = SimpleNamespace(intent_hash="a" * 64, correlation_id="b" * 32)

    monkeypatch.setattr(
        mcp_launcher,
        "_resolve_daemon_url",
        lambda: ("http://127.0.0.1:7424", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(mcp_launcher, "_tcp_alive", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        mcp_launcher,
        "_read_daemon_health",
        lambda *_args, **_kwargs: {"version": "1", "drain": {}},
    )
    monkeypatch.setattr(mcp_launcher, "_health_claims_daecore", lambda _health: True)
    monkeypatch.setattr(mcp_launcher, "_pidfile_claims_daemon", lambda *_args: True)
    monkeypatch.setattr(mcp_launcher, "_pidfile_daemon_pid", lambda *_a, **_k: next(pid_reads))
    monkeypatch.setattr(
        fence_module,
        "_request_daemon_quiescence",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        mcp_launcher,
        "_terminate_pid",
        lambda pid: terminated.append(pid) or True,
    )

    with pytest.raises(MaintenanceFenceError, match="changed while quiescing"):
        fence_module._quiesce_and_stop_daemon(intent, timeout_sec=3.0)

    assert terminated == []


def test_verified_reopen_clears_barriers_before_restarting_prior_daemon(
    isolated_control: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identities = iter((_identity("a"), _identity("b")))
    restarted: list[bool] = []

    monkeypatch.setattr(
        fence_module,
        "_quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(True, "stopped"),
    )
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: True)
    monkeypatch.setattr(
        fence_module,
        "capture_installation_identity",
        lambda _config: next(identities),
    )
    monkeypatch.setattr(
        fence_module,
        "verify_reopen_state",
        lambda *_args, **_kwargs: _verification("b"),
    )

    def restart() -> bool:
        assert read_maintenance_intent() is None
        assert read_maintenance_manifest() is None
        assert read_lifecycle_decision().active is False
        restarted.append(True)
        return True

    monkeypatch.setattr(fence_module, "_restart_daemon", restart)

    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        handle = enter_offline_maintenance(
            _config(tmp_path),
            operation_context=operation,
            operation_journal_kind="store-restore-v1",
            operation_journal_id="encrypt-1",
        )
        selected = handle.begin_verification(
            expected_identity_sha256=installation_identity_sha256(_identity("b")),
            operation_verification_sha256="e" * 64,
        )
        assert selected.selected_identity == _identity("b")

        handle.reopen()

    assert restarted == [True]
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None


def test_recovery_artifacts_finalize_only_after_selected_identity_is_sealed(
    isolated_control: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identities = iter((_identity("a"), _identity("b")))
    events: list[str] = []
    monkeypatch.setattr(
        fence_module,
        "_quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(False, "not running"),
    )
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: False)
    monkeypatch.setattr(
        fence_module,
        "capture_installation_identity",
        lambda _config: next(identities),
    )
    monkeypatch.setattr(
        fence_module,
        "verify_reopen_state",
        lambda *_args, **_kwargs: _verification("b"),
    )

    def finalize() -> None:
        persisted = read_maintenance_manifest()
        assert persisted is not None
        assert persisted.phase is MaintenancePhase.VERIFYING
        assert persisted.selected_identity == _identity("b")
        assert read_maintenance_intent() is not None
        events.append("finalize")

    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        handle = enter_offline_maintenance(
            _config(tmp_path),
            operation_context=operation,
            operation_journal_kind="store-restore-v1",
            operation_journal_id="restore-finalize",
        )
        handle.verify_current_and_reopen(
            evidence={"outcome": "restored"},
            finalize=finalize,
        )

    assert events == ["finalize"]
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None


def test_reopen_restart_failure_is_reported_after_safe_barrier_clear(
    isolated_control: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        fence_module,
        "_quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(True, "stopped"),
    )
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: True)
    monkeypatch.setattr(
        fence_module,
        "capture_installation_identity",
        lambda _config: _identity(),
    )
    monkeypatch.setattr(
        fence_module,
        "verify_reopen_state",
        lambda *_args, **_kwargs: _verification("a"),
    )
    monkeypatch.setattr(fence_module, "_restart_daemon", lambda: False)
    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        handle = enter_offline_maintenance(
            _config(tmp_path),
            operation_context=operation,
            operation_journal_kind="store-restore-v1",
            operation_journal_id="encrypt-2",
        )
        handle.begin_verification(
            expected_identity_sha256=installation_identity_sha256(_identity()),
            operation_verification_sha256="e" * 64,
        )

        with pytest.raises(MaintenanceFenceError, match="verified.*restart"):
            handle.reopen()

    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None
    assert read_lifecycle_decision().active is False


def test_admin_credential_retries_the_identity_proof_not_only_the_challenge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A daemon still loading its models answers /health late, so the first
    pidfile-to-health proof can fail; the proof is retried with the challenge
    instead of one late answer reading as a listener that never proves
    itself."""
    import time as time_module

    from daecore import relay

    proofs = iter([None, None, "secret"])
    seen: list[str] = []

    def secret_for(_host, _port):
        value = next(proofs)
        seen.append("proof:none" if value is None else "proof:ok")
        return value

    def header(_host, _port, secret, *, timeout):
        seen.append(f"challenge:{secret}")
        return {"Authorization": "Ticket t"}

    monkeypatch.setattr(relay, "daemon_secret_for", secret_for)
    monkeypatch.setattr(relay, "credential_header", header)
    monkeypatch.setattr(time_module, "sleep", lambda _seconds: None)

    credential = fence_module._admin_credential(
        "127.0.0.1", 7424, timeout=5.0, attempts=3,
    )

    assert credential == {"Authorization": "Ticket t"}
    assert seen == ["proof:none", "proof:none", "proof:ok", "challenge:secret"]


def test_admin_credential_gives_up_after_its_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time as time_module

    from daecore import relay

    proofs: list[int] = []
    monkeypatch.setattr(
        relay, "daemon_secret_for", lambda _h, _p: proofs.append(1),
    )
    monkeypatch.setattr(
        relay, "credential_header",
        lambda *_a, **_k: pytest.fail("no challenge without a proven secret"),
    )
    monkeypatch.setattr(time_module, "sleep", lambda _seconds: None)

    assert fence_module._admin_credential(
        "127.0.0.1", 7424, timeout=5.0, attempts=3,
    ) is None
    assert len(proofs) == 3
