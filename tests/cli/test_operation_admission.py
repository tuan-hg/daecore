from __future__ import annotations

import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from daecore.cli import parser as cli_parser
from daecore.cli import setup_commands
from daecore.cli.parser import dispatch as parser_dispatch
from daecore.operations.contract import Initiator
from daecore.operations.lease import acquire_operation_admission_lease


def _isolate_operation_control(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setenv("DAECORE_MEMORY_HOME", str(home / "projects"))
    if sys.platform == "win32":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    else:
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))


@contextmanager
def _active_work_for(delay_sec: float) -> Iterator[None]:
    ready = threading.Event()
    release = threading.Event()
    lease_box = []

    def hold() -> None:
        lease = acquire_operation_admission_lease(exclusive=False)
        lease_box.append(lease)
        ready.set()
        if lease is not None:
            release.wait(delay_sec + 2.0)
            lease.release()

    blocker = threading.Thread(target=hold)
    blocker.start()
    assert ready.wait(1.0)
    assert lease_box and lease_box[0] is not None
    timer = threading.Timer(delay_sec, release.set)
    timer.start()
    try:
        yield
    finally:
        release.set()
        timer.cancel()
        blocker.join(2.0)
        assert not blocker.is_alive()


def _stub_doctor_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parser_dispatch, "_maybe_release_notice", lambda _args: None)
    handlers = cli_parser._build_command_handlers()
    handlers["doctor"] = lambda _args: 0
    monkeypatch.setattr(cli_parser, "_build_command_handlers", lambda: handlers)


def test_dispatch_admits_before_preambles_and_handler(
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
        parser_dispatch,
        "_maybe_release_notice",
        lambda _args: order.append("release"),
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
    assert order == ["admit", "release", "drift", "handler"]


def test_delegated_dispatch_is_admitted_before_its_handler(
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
        parser_dispatch,
        "_maybe_release_notice",
        lambda _args: order.append("release"),
    )
    monkeypatch.setattr(setup_commands, "cmd_setup", lambda _args: order.append("handler") or 0)

    assert cli_parser._dispatch() == 0
    assert order == ["admit", "release", "handler"]


def test_deep_dispatch_refuses_active_work_without_waiting(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _isolate_operation_control(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["daecore", "doctor", "--deep"])
    _stub_doctor_handler(monkeypatch)

    with _active_work_for(0.1):
        with pytest.raises(Exception) as raised:
            cli_parser._dispatch()

    from daecore.operations.errors import OperationRefusedError

    assert isinstance(raised.value, OperationRefusedError)
    assert raised.value.refusal.code == "operation.admission_busy"
    assert capsys.readouterr().out == ""


def test_deep_dispatch_json_refusal_is_immediate_and_silent_before_rendering(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _isolate_operation_control(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["daecore", "doctor", "--deep", "--json"])
    _stub_doctor_handler(monkeypatch)

    with _active_work_for(0.1):
        with pytest.raises(Exception) as raised:
            cli_parser._dispatch()

    from daecore.operations.errors import OperationRefusedError

    assert isinstance(raised.value, OperationRefusedError)
    assert raised.value.refusal.code == "operation.admission_busy"
    assert capsys.readouterr().out == ""
