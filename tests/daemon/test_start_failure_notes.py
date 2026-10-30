"""Launcher refusals keep their result when their terminal note is lost."""
import sys
from contextlib import nullcontext

import pytest

from daecore.daemon import process_control, spawn_guard
from daecore.relay_support import spawn_tracking, startup_files
from daecore.relay_support.runtime_selection import DaemonRuntimeError
from tests._helpers.broken_stream import BrokenStream


@pytest.mark.parametrize('stream', ['normal', 'closed', 'broken-pipe', 'missing'])
@pytest.mark.parametrize('outcome', ['peer', 'runtime'])
def test_start_failure_note_keeps_its_result(tmp_path, monkeypatch, capsys, stream, outcome):
    monkeypatch.setattr(spawn_guard, 'daemon_spawn_refusal', lambda **kwargs: None)
    monkeypatch.setattr(process_control, 'wait_for_daemon', lambda *args, **kwargs: False)
    monkeypatch.setattr(spawn_tracking, 'pending_spawn_message', lambda *_: None)
    monkeypatch.setattr(process_control, 'home', lambda: tmp_path)
    monkeypatch.setattr(process_control, 'spawn_lock', lambda **kwargs: nullcontext(outcome == 'runtime'))
    monkeypatch.setattr(process_control.identity, 'tcp_alive', lambda *_: False)

    def refuse_runtime(*args, **kwargs):
        raise DaemonRuntimeError('runtime selection unavailable')

    monkeypatch.setattr(process_control, 'spawn_detached', refuse_runtime)
    with monkeypatch.context() as streams:
        if stream != 'normal':
            streams.setattr(sys, 'stderr', {
                'closed': BrokenStream(ValueError('closed stderr')),
                'broken-pipe': BrokenStream(BrokenPipeError('broken stderr')),
                'missing': None,
            }[stream])
        assert process_control.spawn_and_wait('127.0.0.1', 49371, False, budget_sec=5) is False
    output = capsys.readouterr()
    assert output.out == ''
    if stream == 'normal':
        if outcome == 'peer':
            assert 'another Daecore start failed or timed out' in output.err
            assert 'Daecore did not become ready at 127.0.0.1:49371 within ' in output.err
            assert str(startup_files.boot_log_path(tmp_path)) in output.err
        else:
            assert 'Daecore start refused' in output.err
            assert 'runtime selection unavailable' in output.err
    else:
        assert output.err == ''
