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
from daecore.daemon.maintenance.quiescence import MaintenanceQuiescenceController
from daecore.server import transport as transport_module
from daecore.server.transport import (
    maintenance_admission_refusal,
    quiesce_for_maintenance,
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


def _intent():
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation="classifier promotion",
    )
    assert attempt.lease is not None
    return attempt.lease, begin_maintenance_intent(lease=attempt.lease)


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
            get_active_count=lambda: 0,
            timeout_sec=0.1,
        )
    finally:
        lease.release()

    assert status == 200
    assert body["quiesced"] is True
    assert body["drain_state"] == DrainState.DRAINED.value
    assert quiescence.snapshot().requested is True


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
            get_active_count=lambda: 0,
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
        get_active_count=lambda: 0,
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
    try:
        body, status = quiesce_for_maintenance(
            {
                "intent_hash": intent.intent_hash,
                "correlation_id": intent.correlation_id,
            },
            controller=controller,
            quiescence_controller=MaintenanceQuiescenceController(),
            get_active_count=lambda: 1,
            timeout_sec=0.0,
        )
    finally:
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
                get_active_count=lambda: 0,
                timeout_sec=0.01,
            )
        finally:
            lease.release()

    assert status == 409
    assert body["error"] == "background mutation did not quiesce"
    assert controller.state is DrainState.ACTIVE
    assert controller.is_accepting_requests() is True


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
