"""The stable entries another runtime's Python runs: their dispatch, answers and refusals."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from daecore import entry
from daecore.daemon.update_protocol import PROTOCOL_VERSION

_SRC = Path(__file__).resolve().parents[1] / 'src'
_RUN_ENTRY = (f'import runpy, sys\nsys.path.insert(0, {str(_SRC)!r})\n'
              "runpy.run_module('daecore.entry', run_name='__main__', alter_sys=True)\n")


@pytest.mark.parametrize('argv', [['no-such-entry'], [], ['']])
def test_a_runtime_without_the_entry_refuses_with_the_usage_status(capsys, argv):
    assert entry.main(argv) == 2, 'a missing entry is refused with status 2, which callers rely on'
    assert 'has no entry' in capsys.readouterr().err


def test_the_update_protocol_entry_answers_one_json_object(capsys):
    assert entry.main(['update-protocol']) == 0
    assert json.loads(capsys.readouterr().out) == {'runtime_update_protocol': PROTOCOL_VERSION}
    assert entry.main(['update-protocol', 'extra']) == entry.USAGE


def test_the_status_snapshot_entry_prints_the_daemon_status_with_sorted_keys(capsys):
    assert entry.main(['status-snapshot']) == 0
    printed = capsys.readouterr().out.strip()
    snapshot = json.loads(printed)
    assert printed == json.dumps(snapshot, sort_keys=True)
    assert snapshot['alive'] is False, 'no daemon serves the test home'
    assert entry.main(['status-snapshot', 'extra']) == entry.USAGE


def test_an_entry_runs_after_the_barrier_reader_is_installed(monkeypatch, capsys):
    from daecore.daemon import admission_barriers, status

    calls = []
    monkeypatch.setattr(admission_barriers, 'install', lambda: calls.append('install'))
    monkeypatch.setattr(status, 'build_snapshot', lambda: calls.append('entry') or {})

    assert entry.main(['status-snapshot']) == 0
    assert calls == ['install', 'entry']


def test_an_interruption_reaches_the_caller_unless_the_entry_names_a_status(monkeypatch):
    from daecore.daemon import status

    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(status, 'build_snapshot', interrupted)
    with pytest.raises(KeyboardInterrupt):
        entry.main(['status-snapshot'])


@pytest.mark.parametrize(('name', 'status'), [('update-protocol', 0), ('no-such-entry', 2)])
def test_an_entry_runs_as_its_own_process(name, status):
    # Run from the source tree the way another runtime's Python runs it, with nothing installed beforehand.
    child = subprocess.run(
        [sys.executable, '-I', '-c', _RUN_ENTRY, name],
        capture_output=True, text=True, timeout=120, check=False, env=dict(os.environ),
    )
    assert child.returncode == status, child.stderr
    if status == 0:
        assert json.loads(child.stdout) == {'runtime_update_protocol': PROTOCOL_VERSION}
