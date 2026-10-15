"""CLI rendering for operation-admission refusals."""
from __future__ import annotations

import json
import sys

import pytest

import daecore.cli.dispatch as cli_dispatch
import daecore.cli.entry as cli_entry
from daecore.operations.errors import OperationRefusal, OperationRefusedError


def test_operation_refusal_is_rendered_without_a_crash_frame(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    refusal = OperationRefusal(
        code="operation.maintenance_active",
        requested_operation="daecore.cli.refresh",
        blocked_by="daecore.cli.store.restore",
        posture="offline",
        retryable=True,
        retry_after_class="after-maintenance",
        recovery_action="run `daecore status`",
        correlation_id="corr-1",
        reason="installation maintenance is active",
    )
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(sys, "argv", ["daecore", "version"])
    monkeypatch.setattr(
        cli_dispatch,
        "_dispatch",
        lambda: (_ for _ in ()).throw(OperationRefusedError(refusal)),
    )

    with pytest.raises(SystemExit) as raised:
        cli_entry.main()

    assert raised.value.code == 1
    stderr = capsys.readouterr().err
    assert "Daecore maintenance is active" in stderr
    assert "Another maintenance task is changing the installation" in stderr
    assert "daecore status" in stderr
    assert "operation.maintenance_active" not in stderr
    assert "daecore.cli.store.restore" not in stderr
    assert "unexpected error" not in stderr


@pytest.mark.parametrize("argv", [["daecore", "search", "needle"], ["daecore", "status"]],
                         ids=["refused", "status"])
@pytest.mark.parametrize("unsafe", ["folder", "record"])
def test_a_control_folder_others_can_change_is_named_instead_of_maintenance(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv,
    unsafe,
) -> None:
    """Commands refuse with the folder or record and its fix; status shows the same row."""
    from daecore.daemon.maintenance.intent import maintenance_intent_path
    from daecore.lifecycle_gate import lifecycle_state_dir
    from daecore.private_files import control_refusal, custody_refusal
    from tests._helpers.access import grant_others_write
    from tests.cli.test_status_scope_contract import _isolate_dispatch_control

    _isolate_dispatch_control(tmp_path, monkeypatch)
    state = lifecycle_state_dir()
    state.mkdir(parents=True)
    if unsafe == "folder":
        grant_others_write(state)
        problem, remedy = custody_refusal(control_refusal(state))
        place = state
    else:
        # The folder stays private; only the record file is open to others.
        place = maintenance_intent_path()
        place.write_text("{}", encoding="utf-8")
        grant_others_write(place)
        from daecore.private_files import ControlCustodyError

        problem, remedy = custody_refusal(ControlCustodyError("refused", place, "write", directory=False))
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as raised:
        cli_entry.main()

    refused = argv[1] != "status"
    assert raised.value.code == (1 if refused else 0)
    captured = capsys.readouterr()
    shown = captured.err if refused else captured.out
    assert problem in shown
    assert str(place) in shown
    assert f"fix: {remedy}" in shown
    for misleading in ("maintenance is active", "Preserve the maintenance artifacts", "Work in progress"):
        assert misleading not in captured.out + captured.err


def test_busy_deep_doctor_returns_the_typed_immediate_result(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    refusal = OperationRefusal(
        code="operation.admission_busy",
        requested_operation="daecore.cli.doctor.deep",
        blocked_by="another active Daecore operation",
        posture="restricted-read",
        retryable=True,
        retry_after_class="after-active-operation",
        recovery_action=None,
        correlation_id=None,
        reason="another Daecore operation remained active until the wait ended",
    )
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(sys, "argv", ["embedded-host"])
    monkeypatch.setattr(
        cli_dispatch,
        "_dispatch",
        lambda: (_ for _ in ()).throw(OperationRefusedError(refusal)),
    )

    with pytest.raises(SystemExit) as raised:
        cli_entry.main()

    assert raised.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "Complete diagnosis is unavailable" in captured.out
    assert "Diagnosis incomplete" in captured.out
    assert "another active Daecore operation" in captured.out
    assert "five minutes" not in captured.out


def test_busy_deep_doctor_json_keeps_the_schema_five_scan_shape(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    refusal = OperationRefusal(
        code="operation.admission_busy",
        requested_operation="daecore.cli.doctor.deep",
        blocked_by="another active Daecore operation",
        posture="restricted-read",
        retryable=True,
        retry_after_class="after-active-operation",
        recovery_action="retry after the active operation finishes",
        correlation_id=None,
        reason="another Daecore operation is active",
    )
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(sys, "argv", ["daecore", "doctor", "--json"])
    monkeypatch.setattr(
        cli_dispatch,
        "_resolve_dispatch_residency",
        lambda *_args: (_ for _ in ()).throw(OperationRefusedError(refusal)),
    )

    with pytest.raises(SystemExit) as raised:
        cli_entry.main()

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert raised.value.code == 1
    assert captured.err == ""
    assert payload["schema_version"] == 5
    assert payload["tier"] == "deep"
    assert payload["completed"] is False
    assert payload["blocker"] == {
        "reason_code": "operation.admission_busy",
        "owner": "another active Daecore operation",
        "action": "retry after the active operation finishes",
    }
    assert payload["scan"]["completeness"] == "interrupted"
    assert payload["scan"]["providers"] == []
