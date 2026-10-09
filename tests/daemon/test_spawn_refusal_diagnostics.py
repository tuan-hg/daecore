"""A lost terminal note never changes the structured spawn refusal."""
import io
import json
import sys
from contextlib import contextmanager

import pytest

from daecore import term
from daecore.daemon.spawn_guard import render_daemon_spawn_refusal
from daecore.lifecycle_gate import LifecycleMode, MaintenanceDecision
from daecore.relay_support.protocol import maintenance_refusal
from tests._helpers.broken_stream import BROKEN_STREAM_ERRORS, BrokenStream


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
