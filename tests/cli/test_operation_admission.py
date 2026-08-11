from __future__ import annotations

import sys
from contextlib import contextmanager

import pytest

from daecore.cli import parser as cli_parser
from daecore.cli import setup_commands
from daecore.operations.contract import Initiator
from daecore.operations.errors import OperationRefusal, OperationRefusedError


def test_dispatch_admits_before_autonomous_preambles_and_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    @contextmanager
    def _scope(operation_type, *, initiator, **_kwargs):
        assert operation_type == "daecore.cli.version"
        assert initiator is Initiator.CLI
        order.append("admit")
        yield object()

    monkeypatch.setattr(sys, "argv", ["daecore", "version"])
    monkeypatch.setattr("daecore.operations.runtime.operation_scope", _scope)
    monkeypatch.setattr(
        cli_parser,
        "_maybe_autonomous_forget_sweep",
        lambda _args: order.append("forget"),
    )
    monkeypatch.setattr(
        cli_parser,
        "_maybe_capture_drift",
        lambda _args: order.append("drift"),
    )
    handlers = cli_parser._build_command_handlers()
    handlers["version"] = lambda _args: order.append("handler") or 0
    monkeypatch.setattr(cli_parser, "_build_command_handlers", lambda: handlers)

    assert cli_parser._dispatch() == 0
    assert order == ["admit", "forget", "drift", "handler"]


def test_delegated_dispatch_is_admitted_before_forget_sweep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    @contextmanager
    def _scope(operation_type, *, initiator, **_kwargs):
        assert operation_type == "daecore.cli.setup"
        assert initiator is Initiator.CLI
        order.append("admit")
        yield object()

    monkeypatch.setattr(sys, "argv", ["daecore", "setup"])
    monkeypatch.setattr("daecore.operations.runtime.operation_scope", _scope)
    monkeypatch.setattr(
        cli_parser, "_maybe_autonomous_forget_sweep",
        lambda _args: order.append("forget"),
    )
    monkeypatch.setattr(setup_commands, "cmd_setup", lambda _args: order.append("handler") or 0)

    assert cli_parser._dispatch() == 0
    assert order == ["admit", "forget", "handler"]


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
    assert "operation refused" in stderr
    assert "operation.maintenance_active" in stderr
    assert "daecore.cli.store.restore" in stderr
    assert "daecore status" in stderr
    assert "unexpected error" not in stderr
