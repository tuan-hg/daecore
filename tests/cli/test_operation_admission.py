from __future__ import annotations

import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import daecore.cli.dispatch as cli_dispatch
import daecore.cli.handlers as cli_handlers
from daecore.cli import main
from daecore.cli.commands import setup as setup_commands
from daecore.operations import registry
from daecore.operations.contract import Initiator
from daecore.operations.lease import acquire_operation_admission_lease


def _isolate_operation_control(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DAECORE_HOME", str(home))
    if sys.platform == "win32":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    else:
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))


@pytest.mark.parametrize("command", ["serve", "status"])
def test_boot_recovery_is_left_to_serve_before_any_background_work(
    tmp_path, monkeypatch, command,
):
    from daecore.daemon import automatic_recovery, drift_state

    _isolate_operation_control(tmp_path, monkeypatch)
    events = []

    def recover(*, restart_daemon=True, **_kwargs):
        events.append(("recovery", restart_daemon))
        return automatic_recovery.AutomaticRecoveryResult(
            automatic_recovery.AutomaticRecoveryState.NOT_NEEDED,
        )

    monkeypatch.setattr(automatic_recovery, "attempt_automatic_maintenance_recovery", recover)
    monkeypatch.setattr(drift_state, "capture_cli_preamble", lambda _config: events.append("drift"))
    monkeypatch.setattr(sys, "argv", ["daecore", command])
    handlers = cli_handlers._build_command_handlers()
    handlers[command] = lambda _args: events.append("handler") or 0
    monkeypatch.setattr(cli_handlers, "_build_command_handlers", lambda: handlers)

    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    # Startup and observation must reach their handler before any background
    # recovery. The serve handler keeps service start in the outer process.
    assert events == ["handler"]


def test_ordinary_cli_drift_capture_still_uses_background_admission(tmp_path, monkeypatch):
    from daecore.daemon import automatic_recovery, drift_state
    from daecore.operations.context import current_operation_context

    _isolate_operation_control(tmp_path, monkeypatch)
    events = []
    monkeypatch.setattr(
        automatic_recovery, "attempt_automatic_maintenance_recovery",
        lambda **_options: events.append("admission-recovery") or automatic_recovery.AutomaticRecoveryResult(
            automatic_recovery.AutomaticRecoveryState.NOT_NEEDED,
        ),
    )
    def capture(_config):
        assert current_operation_context().descriptor.operation_type == registry.BACKGROUND_ENTRYPOINT_OPERATION_TYPES[
            "cli-activation-drift-capture"
        ]
        events.append("drift")

    monkeypatch.setattr(drift_state, "capture_cli_preamble", capture)
    monkeypatch.setattr(sys, "argv", ["daecore", "refresh"])
    handlers = cli_handlers._build_command_handlers()
    handlers['refresh'] = lambda _args: events.append('handler') or 0
    monkeypatch.setattr(cli_handlers, '_build_command_handlers', lambda: handlers)

    with pytest.raises(SystemExit) as result:
        main()

    assert result.value.code == 0
    # The public entry admits both the command and its background preamble.
    assert events == ["admission-recovery", "admission-recovery", "drift", "handler"]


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
    monkeypatch.setattr(cli_dispatch, "_maybe_release_notice", lambda _args: None)
    handlers = cli_handlers._build_command_handlers()
    handlers["doctor"] = lambda _args: 0
    monkeypatch.setattr(cli_handlers, "_build_command_handlers", lambda: handlers)


def test_dispatch_admits_before_preambles_and_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    @contextmanager
    def _scope(operation_type, *, initiator, **_kwargs):
        assert operation_type == "daecore.cli.remember"
        assert initiator is Initiator.CLI
        order.append("admit")
        context = SimpleNamespace(cli_exit_code=None)
        yield context
        assert context.cli_exit_code == 0

    monkeypatch.setattr(sys, "argv", ["daecore", "remember", "A retained fact"])
    monkeypatch.setattr("daecore.operations.runtime.operation_scope", _scope)
    monkeypatch.setattr(
        cli_dispatch,
        "_maybe_release_notice",
        lambda _args: order.append("release"),
    )
    monkeypatch.setattr(
        cli_dispatch,
        "_maybe_capture_drift",
        lambda _args: order.append("drift"),
    )
    handlers = cli_handlers._build_command_handlers()
    handlers["remember"] = lambda _args: order.append("handler") or 0
    monkeypatch.setattr(cli_handlers, "_build_command_handlers", lambda: handlers)

    assert cli_dispatch._dispatch() == 0
    assert order == ["admit", "release", "drift", "handler"]


def test_delegated_dispatch_is_admitted_before_its_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    @contextmanager
    def _scope(operation_type, *, initiator, **_kwargs):
        assert operation_type == "daecore.cli.install"
        assert initiator is Initiator.CLI
        order.append("admit")
        context = SimpleNamespace(cli_exit_code=None)
        yield context
        assert context.cli_exit_code == 0

    monkeypatch.setattr(sys, "argv", ["daecore", "setup"])
    monkeypatch.setattr("daecore.operations.runtime.operation_scope", _scope)
    monkeypatch.setattr(
        cli_dispatch,
        "_maybe_release_notice",
        lambda _args: order.append("release"),
    )
    monkeypatch.setattr(setup_commands, "cmd_setup", lambda _args: order.append("handler") or 0)

    assert cli_dispatch._dispatch() == 0
    assert order == ["admit", "release", "handler"]


def test_doctor_dispatch_waits_briefly_for_active_work_to_finish(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _isolate_operation_control(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["daecore", "doctor"])
    _stub_doctor_handler(monkeypatch)

    with _active_work_for(0.1):
        assert cli_dispatch._dispatch() == 0

    assert capsys.readouterr().out == ""


def test_doctor_wait_can_be_cancelled_without_stopping_the_writer(tmp_path, monkeypatch):
    _isolate_operation_control(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'doctor', '--json'])
    _stub_doctor_handler(monkeypatch)

    def interrupt():
        raise KeyboardInterrupt

    monkeypatch.setattr('daecore.cli.commands.doctor.waiting_notice', lambda: interrupt)
    # The writer outlasts the block, so Doctor always finds it and only the wait ends.
    with _active_work_for(30.0):
        with pytest.raises(KeyboardInterrupt):
            cli_dispatch._dispatch()
        assert acquire_operation_admission_lease(exclusive=True) is None
    lease = acquire_operation_admission_lease(exclusive=True)
    assert lease is not None
    lease.release()
