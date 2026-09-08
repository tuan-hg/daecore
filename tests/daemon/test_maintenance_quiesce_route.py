from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path

import pytest

from daecore.daemon.drain import DrainController, DrainState
from daecore.daemon.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
from daecore.daemon.maintenance.intent import (
    begin_maintenance_intent,
    maintenance_intent_path,
)
from daecore.daemon.maintenance.manifest import begin_maintenance_manifest
from daecore.daemon.maintenance.quiescence import MaintenanceQuiescenceController
from daecore.operations.registry import policy_binding_for
from daecore.server import transport as transport_module
from daecore.server.transport import (
    maintenance_admission_refusal,
    quiesce_for_maintenance,
    reopen_after_failed_maintenance,
)
from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION

_OPERATION_TYPE = "daecore.cli.memory.reclassify.apply"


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


def _intent():
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=_OPERATION_TYPE,
    )
    assert attempt.lease is not None
    intent = begin_maintenance_intent(lease=attempt.lease)
    begin_maintenance_manifest(
        lease=attempt.lease,
        intent=intent,
        operation_journal_kind="classifier-promotion",
        operation_journal_id="promotion-test",
        daemon_was_running=True,
        operation_binding=policy_binding_for(_OPERATION_TYPE),
    )
    return attempt.lease, intent


def test_exact_intent_drains_content_and_quiesces_background(
    isolated_control: None,
) -> None:
    lease, intent = _intent()
    controller = DrainController()
    quiescence = MaintenanceQuiescenceController()
    try:
        body, status = quiesce_for_maintenance(
            {
                "intent_hash": intent.intent_hash,
                "correlation_id": intent.correlation_id,
            },
            controller=controller,
            quiescence_controller=quiescence,
            timeout_sec=0.1,
        )
    finally:
        lease.release()

    assert status == 200
    assert body["quiesced"] is True
    assert body["drain_state"] == DrainState.DRAINED.value
    assert quiescence.snapshot().requested is True


def test_a_failed_quiesce_reopens_content_and_background_admission(
    isolated_control: None,
) -> None:
    controller = DrainController()
    quiescence = MaintenanceQuiescenceController()
    try:
        with quiescence.mutation_unit("projection drain") as admitted:
            assert admitted is True
            lease, intent = _intent()
            try:
                body, status = quiesce_for_maintenance(
                    {
                        "intent_hash": intent.intent_hash,
                        "correlation_id": intent.correlation_id,
                    },
                    controller=controller,
                    quiescence_controller=quiescence,
                    timeout_sec=0.01,
                )
            finally:
                lease.release()

        assert status == 409
        assert controller.is_accepting_requests()
        assert not quiescence.snapshot().requested
    finally:
        quiescence.reopen_after_failed_maintenance()


def test_durable_intent_refuses_content_before_explicit_drain(
    isolated_control: None,
) -> None:
    lease, intent = _intent()
    try:
        refusal = maintenance_admission_refusal()
    finally:
        lease.release()

    assert refusal is not None
    assert refusal["kind"] == "daecore.lifecycle.maintenance"
    assert refusal["operation"] == intent.operation
    assert refusal["retryable"] is True


def test_corrupt_intent_refuses_content_without_rewrite(
    isolated_control: None,
) -> None:
    path = maintenance_intent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    hostile = b"{not-json"
    path.write_bytes(hostile)

    refusal = maintenance_admission_refusal()

    assert refusal is not None
    assert refusal["retryable"] is True
    assert "unavailable" in str(refusal["reason"])
    assert path.read_bytes() == hostile


def test_mismatched_intent_cannot_close_daemon_admission(
    isolated_control: None,
) -> None:
    lease, intent = _intent()
    controller = DrainController()
    quiescence = MaintenanceQuiescenceController()
    try:
        body, status = quiesce_for_maintenance(
            {
                "intent_hash": "f" * 64,
                "correlation_id": intent.correlation_id,
            },
            controller=controller,
            quiescence_controller=quiescence,
            timeout_sec=0.1,
        )
    finally:
        lease.release()

    assert status == 409
    assert body["quiesced"] is False
    assert controller.state.value == "active"
    assert quiescence.snapshot().requested is False


def test_corrupt_intent_fails_closed_without_rewrite(
    isolated_control: None,
) -> None:
    path = maintenance_intent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"{not-json")

    body, status = quiesce_for_maintenance(
        {"intent_hash": "a" * 64, "correlation_id": "b" * 32},
        controller=DrainController(),
        quiescence_controller=MaintenanceQuiescenceController(),
        timeout_sec=0.1,
    )

    assert status == 409
    assert body["quiesced"] is False
    assert path.read_bytes() == b"{not-json"


def test_drain_timeout_reopens_content_admission(
    isolated_control: None,
) -> None:
    lease, intent = _intent()
    controller = DrainController()
    assert controller.try_admit_request() is True
    try:
        body, status = quiesce_for_maintenance(
            {
                "intent_hash": intent.intent_hash,
                "correlation_id": intent.correlation_id,
            },
            controller=controller,
            quiescence_controller=MaintenanceQuiescenceController(),
            timeout_sec=0.0,
        )
    finally:
        controller.finish_request()
        lease.release()

    assert status == 409
    assert body["drain_state"] == DrainState.FORCED.value
    assert controller.state is DrainState.ACTIVE
    assert controller.is_accepting_requests() is True


def test_background_quiescence_timeout_reopens_content_admission(
    isolated_control: None,
) -> None:
    controller = DrainController()
    quiescence = MaintenanceQuiescenceController()
    with quiescence.mutation_unit("projection drain") as admitted:
        assert admitted is True
        lease, intent = _intent()
        try:
            body, status = quiesce_for_maintenance(
                {
                    "intent_hash": intent.intent_hash,
                    "correlation_id": intent.correlation_id,
                },
                controller=controller,
                quiescence_controller=quiescence,
                timeout_sec=0.01,
            )
        finally:
            lease.release()

    assert status == 409
    assert body["error"] == "background mutation did not quiesce"
    assert controller.state is DrainState.ACTIVE
    assert controller.is_accepting_requests() is True
    assert quiescence.snapshot().requested is False


def test_quiesce_uses_one_total_timeout_budget(
    isolated_control: None,
) -> None:
    lease, intent = _intent()
    controller = DrainController()
    quiescence = MaintenanceQuiescenceController()
    observed: list[float] = []

    def slow_wait(*, timeout_sec: float, cancel_event=None) -> bool:
        observed.append(timeout_sec)
        return True

    quiescence.wait_for_quiescence = slow_wait  # type: ignore[method-assign]
    assert controller.try_admit_request() is True

    def release_after_delay() -> None:
        import time

        time.sleep(0.03)
        controller.finish_request()

    worker = threading.Thread(target=release_after_delay)
    worker.start()
    try:
        body, status = quiesce_for_maintenance(
            {
                "intent_hash": intent.intent_hash,
                "correlation_id": intent.correlation_id,
            },
            controller=controller,
            quiescence_controller=quiescence,
            timeout_sec=0.10,
        )
    finally:
        worker.join(timeout=1.0)
        lease.release()

    assert status == 200
    assert body["quiesced"] is True
    assert len(observed) == 1
    assert 0.0 < observed[0] < 0.09


def test_cancel_reopens_a_completed_provisional_quiescence(
    isolated_control: None,
) -> None:
    lease, intent = _intent()
    controller = DrainController()
    quiescence = MaintenanceQuiescenceController()
    try:
        body, status = quiesce_for_maintenance(
            {
                "intent_hash": intent.intent_hash,
                "correlation_id": intent.correlation_id,
            },
            controller=controller,
            quiescence_controller=quiescence,
            timeout_sec=0.1,
        )
        assert status == 200
        assert body["quiesced"] is True

        reopened, reopen_status = reopen_after_failed_maintenance(
            {
                "intent_hash": intent.intent_hash,
                "correlation_id": intent.correlation_id,
            },
            controller=controller,
            quiescence_controller=quiescence,
        )
    finally:
        lease.release()

    assert reopen_status == 200
    assert reopened["reopened"] is True
    assert controller.state is DrainState.ACTIVE
    assert quiescence.snapshot().requested is False


def test_cancel_refuses_after_operation_reaches_fenced_phase(
    isolated_control: None,
) -> None:
    from daecore.daemon.maintenance.manifest import (
        InstallationIdentity,
        MaintenancePhase,
        read_maintenance_manifest,
        transition_maintenance_manifest,
    )

    lease, intent = _intent()
    manifest = read_maintenance_manifest()
    assert manifest is not None
    identity = InstallationIdentity(
        runtime_fingerprint="a" * 32,
        store_semantic_sha256="a" * 64,
        store_schema_version=str(ENCRYPTED_SCHEMA_VERSION),
        store_record_count=0,
        projection_outbox_count=0,
        projection_outbox_max_seq=0,
        index_generation=-1,
        index_pointer_sha256=None,
        index_semantic_sha256=None,
        index_schema_version=None,
        index_config_hash=None,
        index_chunk_count=0,
        source_indexed_at_micro=None,
        config_sha256=None,
        config_index_signature=None,
        captured_at="2026-07-17T12:00:00Z",
    )
    transition_maintenance_manifest(
        lease=lease,
        expected_manifest_hash=manifest.manifest_hash,
        target_phase=MaintenancePhase.FENCED,
        installation_identity=identity,
    )
    try:
        body, status = reopen_after_failed_maintenance(
            {
                "intent_hash": intent.intent_hash,
                "correlation_id": intent.correlation_id,
            },
            controller=DrainController(),
            quiescence_controller=MaintenanceQuiescenceController(),
        )
    finally:
        lease.release()

    assert status == 409
    assert body["reopened"] is False
    assert "provisional" in body["error"]


def test_cancel_allows_recovery_required_entry_that_never_froze_identity() -> None:
    """A failed entry marks itself RECOVERY_REQUIRED with no frozen identity.

    Its quiesce is still provisional — the daemon it drained is alive and
    refusing content — so recovery must be able to cancel it. Refusing here
    left that daemon serving 503s until a manual restart.
    """
    from daecore.daemon.maintenance.manifest import (
        MaintenancePhase,
        read_maintenance_manifest,
        transition_maintenance_manifest,
    )

    lease, intent = _intent()
    manifest = read_maintenance_manifest()
    assert manifest is not None
    transition_maintenance_manifest(
        lease=lease,
        expected_manifest_hash=manifest.manifest_hash,
        target_phase=MaintenancePhase.RECOVERY_REQUIRED,
    )
    controller = DrainController()
    controller.request_drain()
    controller.wait_for_drain(timeout_sec=0.0)
    try:
        body, status = reopen_after_failed_maintenance(
            {
                "intent_hash": intent.intent_hash,
                "correlation_id": intent.correlation_id,
            },
            controller=controller,
            quiescence_controller=MaintenanceQuiescenceController(),
        )
    finally:
        lease.release()

    assert status == 200
    assert body["reopened"] is True
    assert controller.is_accepting_requests()


def test_maintenance_admission_cache_reads_off_loop_once() -> None:
    loop_thread = threading.get_ident()
    reader_threads: list[int] = []

    def reader() -> dict[str, object]:
        reader_threads.append(threading.get_ident())
        return {"kind": "daecore.lifecycle.maintenance"}

    async def exercise() -> tuple[dict[str, object] | None, dict[str, object] | None]:
        cache = transport_module._MaintenanceAdmissionCache(
            reader,
            ttl_sec=60.0,
        )
        return await cache.get(), await cache.get()

    first, second = asyncio.run(exercise())

    assert first == {"kind": "daecore.lifecycle.maintenance"}
    assert second == first
    assert len(reader_threads) == 1
    assert reader_threads[0] != loop_thread
