"""CLI rendering for operation-admission refusals."""
from __future__ import annotations

import sys

import pytest

from daecore.cli import parser as cli_parser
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
        cli_parser,
        "_dispatch",
        lambda: (_ for _ in ()).throw(OperationRefusedError(refusal)),
    )

    with pytest.raises(SystemExit) as raised:
        cli_parser.main()

    assert raised.value.code == 1
    stderr = capsys.readouterr().err
    assert "Daecore maintenance is active" in stderr
    assert "Another maintenance task is changing the installation" in stderr
    assert "daecore status" in stderr
    assert "operation.maintenance_active" not in stderr
    assert "daecore.cli.store.restore" not in stderr
    assert "unexpected error" not in stderr


def test_busy_deep_doctor_explains_the_wait_and_retry(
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
    monkeypatch.setattr(sys, "argv", ["daecore", "doctor", "--deep"])
    monkeypatch.setattr(
        cli_parser,
        "_dispatch",
        lambda: (_ for _ in ()).throw(OperationRefusedError(refusal)),
    )

    with pytest.raises(SystemExit) as raised:
        cli_parser.main()

    assert raised.value.code == 1
    stderr = capsys.readouterr().err
    assert "Deep Doctor could not get a stable view" in stderr
    assert "did not finish within five minutes" in stderr
    assert "daecore sync --status" in stderr
    assert "daecore doctor --deep" in stderr
    assert "operation.admission_busy" not in stderr
    assert "restricted-read" not in stderr
    assert "unexpected error" not in stderr
