"""A lost terminal note never changes the structured spawn refusal."""
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext

import pytest

from daecore import term
from daecore.daemon.spawn_guard import render_daemon_spawn_refusal
from daecore.lifecycle_gate import LifecycleMode, MaintenanceDecision
from daecore.relay_support import runtime_selection
from daecore.relay_support.protocol import maintenance_refusal
from tests._helpers.broken_stream import BROKEN_STREAM_ERRORS, BrokenStream, full_stderr_pipe


@BROKEN_STREAM_ERRORS
@pytest.mark.parametrize('failure', ['enter', 'write', 'exit'])
@pytest.mark.parametrize('explicit', [False, True])
def test_spawn_refusal_contains_the_terminal_wrapper_too(
    monkeypatch, capsys, stream_error, failure, explicit,
):
    stream_error = type(stream_error)(str(stream_error))
    decision = MaintenanceDecision(
        active=True, mode=LifecycleMode.STARTUP, operation='serve',
        retryable=True, reason='a verified start owns the lease',
    )
    target = BrokenStream(stream_error) if failure == 'write' else io.StringIO()
    entered = []

    @contextmanager
    def suspension(*, stream):
        assert stream is target
        entered.append(True)
        if failure == 'enter':
            raise stream_error
        try:
            yield
        finally:
            if failure == 'exit':
                raise stream_error

    monkeypatch.setattr(term, 'suspend_live_output', suspension)
    with monkeypatch.context() as patch:
        patch.setattr(sys, 'stderr', target)
        render_daemon_spawn_refusal(decision, **({'stream': target} if explicit else {}))
    assert entered == [True]
    if failure == 'exit':
        assert json.loads(target.getvalue()) == maintenance_refusal(**decision.as_dict())
    assert capsys.readouterr().out == ''


def test_spawn_refusal_without_stderr_never_writes_to_stdout(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'stderr', None)
    monkeypatch.setattr(
        term, 'suspend_live_output',
        lambda **kw: pytest.fail('there is no terminal to suspend'),
    )
    render_daemon_spawn_refusal(MaintenanceDecision(active=True, reason='blocked'))
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize('entry', ['render', 'launcher-uninstall', 'launcher-maintenance',
                                  'launcher-peer-timeout', 'launcher-spawn-refusal', 'stdio'])
def test_lifecycle_refusal_finishes_with_a_full_stderr_pipe(tmp_path, monkeypatch, entry):
    from daecore.daemon import automatic_recovery, process_control, spawn_guard
    from daecore.relay_support import identity, spawn_tracking, startup
    from daecore.server import transport
    from tests.scripts.mcp_launcher._support import load_launcher

    decision = MaintenanceDecision(active=True, mode=LifecycleMode.STARTUP, reason='another start owns the lease')
    if entry.startswith('launcher'):
        launcher = load_launcher(monkeypatch, tmp_path)
        monkeypatch.setattr(startup, 'update_in_progress', lambda *_args: False)
        monkeypatch.setattr(automatic_recovery, 'attempt_automatic_maintenance_recovery', lambda: None)
        monkeypatch.setattr(spawn_guard, 'uninstall_spawn_refusal',
                            lambda: decision if entry == 'launcher-uninstall' else None)
        monkeypatch.setattr(spawn_guard, 'maintenance_artifact_spawn_refusal',
                            lambda: decision if entry == 'launcher-maintenance' else None)
        if entry in ('launcher-peer-timeout', 'launcher-spawn-refusal'):
            monkeypatch.delenv('DAECORE_DAEMON_URL', raising=False)
            monkeypatch.setenv('DAECORE_DAEMON_MODE', 'auto')
            monkeypatch.setattr(process_control, 'resolve_endpoint',
                                lambda: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False))
            monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_kw: False)
            monkeypatch.setattr(spawn_guard, 'daemon_spawn_refusal', lambda **_kw: None)
            monkeypatch.setattr(process_control, 'spawn_lock',
                                lambda **_kw: nullcontext(entry == 'launcher-spawn-refusal'))
            monkeypatch.setattr(process_control, 'peer_spawn_wait_timeout', lambda: 0)
            monkeypatch.setattr(spawn_tracking, 'pending_spawn_message', lambda *_a: None)

            def cannot_spawn(*_args, **_kwargs):
                raise runtime_selection.DaemonRuntimeError('runtime is not available')

            monkeypatch.setattr(process_control, 'spawn_detached', cannot_spawn)

        def refuse():
            with pytest.raises(SystemExit) as caught:
                launcher.main()
            assert caught.value.code == 2
    elif entry == 'stdio':
        monkeypatch.setattr(spawn_guard, 'maintenance_artifact_spawn_refusal', lambda: decision)
        refuse = transport.run_stdio
    else:
        def refuse():
            render_daemon_spawn_refusal(decision, bounded=True)
    with ThreadPoolExecutor(max_workers=1) as worker:
        with full_stderr_pipe(monkeypatch):
            worker.submit(refuse).result(timeout=1)
