"""The maintenance quiesce advertises its drain in the pidfile.

`/admin/replace` publishes 'draining' when it closes admission; the quiesce
path must do the same, or the pidfile keeps saying 'running' while the drain
gate refuses every request — and a failed quiesce that reopens admission
must restore 'running' symmetrically.

Sibling of ``test_maintenance_quiesce_route.py`` (test-file size ratchet);
the intent/manifest harness is deliberately duplicated to keep both files
self-contained.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from daecore.daemon.drain import DrainController
from daecore.daemon.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
from daecore.daemon.maintenance.intent import begin_maintenance_intent
from daecore.daemon.maintenance.manifest import begin_maintenance_manifest
from daecore.daemon.maintenance.quiescence import MaintenanceQuiescenceController
from daecore.operations.registry import policy_binding_for
from daecore.server import transport as transport_module
from daecore.server.transport import quiesce_for_maintenance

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


@pytest.fixture
def published(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    record: list[str] = []
    monkeypatch.setattr(
        transport_module,
        "_publish_pidfile_state_draining",
        lambda: record.append("draining"),
    )
    monkeypatch.setattr(
        transport_module,
        "_publish_pidfile_state_running",
        lambda: record.append("running"),
    )
    return record


def test_quiesce_advertises_the_drain_in_the_pidfile(
    isolated_control: None, published: list[str],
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
    # Successful quiescence keeps the fence armed: 'draining' stands until
    # the maintenance operation reopens or the daemon restarts.
    assert published == ["draining"]


def test_failed_quiesce_restores_the_running_pidfile_state(
    isolated_control: None, published: list[str],
) -> None:
    lease, intent = _intent()
    controller = DrainController()
    # A held request the 0.05s budget cannot drain forces the failure path.
    assert controller.try_admit_request()
    quiescence = MaintenanceQuiescenceController()
    try:
        body, status = quiesce_for_maintenance(
            {
                "intent_hash": intent.intent_hash,
                "correlation_id": intent.correlation_id,
            },
            controller=controller,
            quiescence_controller=quiescence,
            timeout_sec=0.05,
        )
    finally:
        controller.finish_request()
        lease.release()

    assert status == 409
    assert body["quiesced"] is False
    assert published == ["draining", "running"]
