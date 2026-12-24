"""Status watches observations, never takes ownership of the work it shows."""
from __future__ import annotations

import io
import json
import os
import queue
import subprocess
import sys
import threading
from argparse import Namespace
from dataclasses import replace

import pytest

from daecore.cli.commands.status.command import cmd_status
from tests._helpers.status import status_snapshot


@pytest.mark.parametrize('encoding', ['ascii', 'utf-8'])
@pytest.mark.parametrize('watch', [False, True])
def test_status_and_watch_use_destination_glyphs(monkeypatch, encoding, watch):
    class Terminal(io.TextIOWrapper):
        def isatty(self):
            return watch

    snapshot = status_snapshot()
    snapshot = replace(
        snapshot, runtime=replace(snapshot.runtime, repair_needed=True),
        workspaces=[{'workspace_id': 'ws-alpha', 'name': 'Alpha', 'disabled': False,
                     'availability': 'missing', 'root': 'C:/work/alpha'}],
        live_updates={'corpus': {'state': 'active', 'queue_depth': 2, 'inflight': 1}},
        operations={'recent': [{'operation': 'daecore.cli.sync.manual', 'correlation_id': 'one',
                                'outcome': 'succeeded', 'recorded_at': '2026-10-11T00:00:00Z'}]},
        inventory={**snapshot.inventory, 'memory': {
            **snapshot.inventory['memory'], 'state': 'retained', 'error': 'store busy',
        }},
    )

    def feed(**kwargs):
        yield snapshot
        raise KeyboardInterrupt

    monkeypatch.setattr('daecore.cli.commands.status.command.build_status_snapshot', lambda **kwargs: snapshot)
    monkeypatch.setattr('daecore.status.watch.observations', feed)
    monkeypatch.setenv('COLUMNS', '120')
    with io.BytesIO() as buffer, Terminal(buffer, encoding=encoding, errors='strict') as stream:
        with monkeypatch.context() as patch:
            patch.setattr(sys, 'stdout', stream)
            assert cmd_status(Namespace(watch=watch, verbose=True)) == (130 if watch else 4)
        stream.flush()
        output = buffer.getvalue().decode(encoding)
    assert 'Daecore status' in output and 'incomplete' in output
    assert ('2 queued · 1 in progress' if encoding == 'utf-8' else '2 queued - 1 in progress') in output


@pytest.mark.parametrize('json_mode', [True, False])
def test_watch_emits_only_changed_states_and_keeps_watching_after_completion(monkeypatch, capsys, json_mode):
    first = replace(status_snapshot(), observed_at='2026-10-11T00:00:00+00:00')
    aging = replace(first, observed_at='2026-10-11T00:00:01+00:00',
                    maintenance={**first.maintenance, 'age_seconds': 1})
    # Tick aging is excluded even when the producer starts including its age.
    first = replace(first, maintenance={**first.maintenance, 'age_seconds': 0})
    done = replace(aging, operations={'recent': [{'operation': 'daecore.cli.update',
                                               'correlation_id': 'one', 'outcome': 'succeeded', 'exit_code': 0}],
                                      'last': {'daecore.cli.update': {'outcome': 'succeeded', 'recorded_at': None}}})
    later = replace(done, daemon=replace(done.daemon, pid=987, started_at=100.0))
    closed = []

    def feed(**kwargs):
        try:
            yield first
            yield aging
            yield done
            yield replace(done, observed_at='2026-10-11T00:00:03+00:00')
            yield later
            raise KeyboardInterrupt
        finally:
            closed.append(True)

    monkeypatch.setattr('daecore.status.watch.observations', feed)
    assert cmd_status(Namespace(watch=True, json=json_mode, verbose=True)) == 130
    output = capsys.readouterr()
    if json_mode:
        rows = [json.loads(line) for line in output.out.splitlines()]
        assert len(rows) == 3
        assert rows[1]['operations']['recent'][0]['outcome'] == 'succeeded'
        assert rows[2]['daemon']['pid'] == 987
    else:
        assert output.out.count('Daecore status') == 3
        assert 'Last update        succeeded' in output.out and '\x1b' not in output.out
    assert output.err == '' and closed == [True]


def test_stopping_real_watch_leaves_another_processes_work_owned(tmp_path):
    from daecore.lifecycle_gate import (
        LifecycleMode,
        acquire_lifecycle_lease,
        read_lifecycle_decision,
    )

    attempt = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='daecore.cli.update')
    assert attempt.lease is not None
    child = None
    try:
        program = """
import _thread, sys, threading
def cancel():
    sys.stdin.readline()
    _thread.interrupt_main()
threading.Thread(target=cancel, daemon=True).start()
sys.argv = ['daecore', 'status', '--watch', '--json']
from daecore.cli.entry import main
main()
"""
        child = subprocess.Popen(
            [sys.executable, '-c', program], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', env={**os.environ, 'PYTHONUTF8': '1'},
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        lines = queue.Queue()
        threading.Thread(target=lambda: lines.put(child.stdout.readline()), daemon=True).start()
        first = json.loads(lines.get(timeout=20))
        assert first['operations']['active']['correlation_id'] == attempt.lease.correlation_id
        child.stdin.write('stop\n')
        child.stdin.flush()
        rest, error = child.communicate(timeout=10)
        assert child.returncode == 130, error
        assert all(isinstance(json.loads(line), dict) for line in rest.splitlines())
        assert read_lifecycle_decision().correlation_id == attempt.lease.correlation_id
        contender = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='test contender')
        assert contender.lease is None
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.communicate(timeout=10)
        attempt.lease.release()
