"""Doctor's serialized contract when the command cannot complete."""
from __future__ import annotations

import json
from argparse import Namespace

import pytest

import daecore.cli.commands.doctor as doctor_command
from daecore import exit_codes


def test_failure_keeps_the_interrupted_scan_shape(monkeypatch, capsys) -> None:
    monkeypatch.setattr("daecore.status.snapshot.setup_absent", lambda: False)
    monkeypatch.setattr(
        "daecore.doctor.session.run_doctor",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("proof failed")),
    )

    code = doctor_command.cmd_doctor(
        Namespace(json=True, verbose=False, project_root=None)
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.FAILED
    assert payload["error"] == "proof failed"
    assert payload["schema_version"] == 11
    assert "tier" not in payload
    assert payload["completed"] is False
    assert payload["scan"] == {
        "scan_id": None,
        "completeness": "interrupted",
        "baseline_digest": None,
        "seal_digest": None,
        "providers": [],
        "started_at": None,
        "ended_at": None,
        "changed": [],
    }


@pytest.mark.parametrize("kind", ["admission", "model-execution-as-cause"])
def test_a_failed_coordination_lock_names_the_operator_and_the_repair(monkeypatch, capsys, kind) -> None:
    import errno

    from daecore._exclusive_lock import ExecutionQueueLockError, OperationAdmissionLockError

    if kind == "admission":
        error = fault = OperationAdmissionLockError.from_fault("operation writer lock", OSError(errno.EACCES, "denied"))
    else:
        fault = ExecutionQueueLockError("control", errno.EACCES, 5)
        error = RuntimeError("the model check failed")
        error.__cause__ = fault
    monkeypatch.setattr("daecore.status.snapshot.setup_absent", lambda: False)
    monkeypatch.setattr("daecore.doctor.session.run_doctor", lambda **_kwargs: (_ for _ in ()).throw(error))
    from daecore.cli.results import result_boundary

    args = Namespace(cmd="doctor", json=True, verbose=False, project_root=None)
    # Doctor hands the fault to the command boundary, which reports it for every command alike.
    with pytest.raises(type(error)), result_boundary(args):
        doctor_command.cmd_doctor(args)
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == str(fault) and str(fault).startswith("Daecore could not acquire its ")
    assert payload["blocker"]["reason_code"] == fault.code
    assert payload["blocker"]["owner"] == "operator" and "daecore doctor" in payload["blocker"]["action"]


@pytest.mark.parametrize("machine", [True, False])
def test_a_busy_store_failure_names_its_holder_in_local_time(monkeypatch, capsys, machine) -> None:
    from datetime import UTC, datetime, timedelta, timezone

    from daecore import time_utils
    from daecore._exclusive_lock import LockHolder
    from daecore.local_zone import tzinfo_zone
    from daecore.memory.canonical.access_lock import StoreAccessBusyError

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, "calendar", lambda: local)
    monkeypatch.setattr(time_utils, "utc_now", lambda: datetime(2026, 11, 1, tzinfo=UTC))
    busy = StoreAccessBusyError.held(
        "waited 1 s for the store lease", LockHolder(4242, datetime(2026, 10, 22, 2, 52, tzinfo=UTC), "memory import"))
    monkeypatch.setattr("daecore.status.snapshot.setup_absent", lambda: False)
    monkeypatch.setattr("daecore.doctor.session.run_doctor", lambda **_kwargs: (_ for _ in ()).throw(busy))

    code = doctor_command.cmd_doctor(Namespace(json=machine, verbose=False, project_root=None))
    captured = capsys.readouterr()
    shown = json.loads(captured.out)["error"] if machine else " ".join((captured.out + captured.err).split())
    assert code == exit_codes.FAILED
    # --json keeps the exact local time; the screen shows it as people read dates.
    assert f"memory import in process 4242 since {'2026-10-21T21:52:00-05:00' if machine else '21 Oct 21:52'}" in shown
    assert "02:52:00Z" not in shown
