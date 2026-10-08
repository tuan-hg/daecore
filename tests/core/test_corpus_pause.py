"""Durable corpus pause persistence, shared by publication and serving."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from daecore import corpus_pause
from daecore.held_lock import acquire_held_lock


def test_corpus_pause_is_durable_idempotent_and_clearable(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.corpus_pause import (
        clear_corpus_pause,
        latch_corpus_pause,
        read_corpus_pause,
    )

    assert latch_corpus_pause(
        scope='ws-a',
        reason='passage_geometry_drift',
        detail='old geometry',
        required_action='daecore refresh --all',
    ) is True
    first = read_corpus_pause(scope='ws-a')
    assert first is not None
    assert first.scope == 'ws-a'
    assert first.reason == 'passage_geometry_drift'
    assert first.required_action == 'daecore refresh --all'

    assert latch_corpus_pause(
        scope='ws-a',
        reason='passage_geometry_drift',
        detail='new duplicate detail',
        required_action='daecore refresh --all',
    ) is False
    assert read_corpus_pause(scope='ws-a') == first
    assert json.loads((tmp_path / 'watcher-state.json').read_text())['schema_version'] == 2

    assert clear_corpus_pause(scope='ws-a') is True
    assert read_corpus_pause(scope='ws-a') is None
    assert clear_corpus_pause(scope='ws-a') is False


def test_corpus_pauses_are_isolated_by_workspace_scope(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.corpus_pause import (
        clear_corpus_pause,
        latch_corpus_pause,
        read_corpus_pause,
        read_corpus_pauses,
    )

    for scope in ('ws-a', 'ws-b'):
        assert latch_corpus_pause(
            scope=scope,
            reason='passage_geometry_drift',
            detail=f'{scope} geometry changed',
            required_action='daecore refresh --all',
        )

    assert read_corpus_pause(scope='ws-a').scope == 'ws-a'
    assert read_corpus_pause(scope='ws-b').scope == 'ws-b'
    assert tuple(pause.scope for pause in read_corpus_pauses()) == ('ws-a', 'ws-b')

    assert clear_corpus_pause(scope='ws-a') is True
    assert read_corpus_pause(scope='ws-a') is None
    assert read_corpus_pause(scope='ws-b') is not None
    assert clear_corpus_pause() is True
    assert read_corpus_pauses() == ()


def test_failed_publication_preserves_prior_pause_bytes(monkeypatch):
    assert corpus_pause.latch_corpus_pause(scope='ws-a', reason='first', detail='keep', required_action='repair')
    path = corpus_pause.watcher_state_path()
    before = path.read_bytes()
    monkeypatch.setattr(corpus_pause, 'atomic_write_bytes', lambda *_args: False)

    with pytest.raises(OSError, match='could not persist'):
        corpus_pause.latch_corpus_pause(scope='ws-b', reason='second', detail='new', required_action='repair')

    assert path.read_bytes() == before
    assert [pause.scope for pause in corpus_pause.read_corpus_pauses()] == ['ws-a']


def test_mutation_reads_fresh_under_the_lock_even_when_the_stat_memo_matches():
    assert corpus_pause.latch_corpus_pause(scope='ws-a', reason='first', detail='keep', required_action='repair')
    path = corpus_pause.watcher_state_path()
    assert corpus_pause.read_corpus_pause().scope == 'ws-a'
    stat = path.stat()
    # A different writer can publish equal-sized bytes with the same timestamp.
    # Ordinary reads may reuse the memo, but a mutation must start from disk.
    path.write_bytes(path.read_bytes().replace(b'ws-a', b'ws-b'))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert corpus_pause.latch_corpus_pause(scope='ws-c', reason='second', detail='new', required_action='repair')

    assert [pause.scope for pause in corpus_pause.read_corpus_pauses()] == ['ws-b', 'ws-c']


@pytest.mark.parametrize('malformed', [
    b'{malformed', b'[]', b'null', b'{"schema_version": 2, "corpus_pauses": []}',
])
def test_malformed_state_stays_paused_until_a_global_clear(malformed):
    path = corpus_pause.watcher_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(malformed)

    pause = corpus_pause.read_corpus_pause(scope='ws-a')
    assert pause.scope == '*'
    assert pause.reason == 'watcher_state_unreadable'
    assert pause.required_action == 'daecore refresh --all'
    with pytest.raises(OSError, match='watcher state is unreadable'):
        corpus_pause.clear_corpus_pause(scope='ws-a')
    assert path.read_bytes() == malformed
    assert corpus_pause.clear_corpus_pause()
    assert corpus_pause.read_corpus_pauses() == ()


def test_a_held_state_lock_refuses_publication_without_changing_state():
    path = corpus_pause.watcher_state_path()
    lock = acquire_held_lock(path.with_suffix('.lock'))
    assert lock is not None
    with lock, pytest.raises(OSError, match='locked by another process'):
        corpus_pause.latch_corpus_pause(scope='ws-a', reason='changed', detail='new', required_action='repair')
    assert not path.exists()
    assert corpus_pause.latch_corpus_pause(scope='ws-a', reason='changed', detail='new', required_action='repair')


def test_two_processes_latch_distinct_scopes_without_lost_updates(tmp_path):
    code = '''
import sys, time
from pathlib import Path
from daecore import corpus_pause
gate, ready, prefix, expected_module = sys.argv[1:]
assert Path(corpus_pause.__file__).resolve() == Path(expected_module)
Path(ready).write_text('ready')
deadline = time.monotonic() + 20
while not Path(gate).exists():
    if time.monotonic() >= deadline:
        raise TimeoutError('start gate never opened')
    time.sleep(0.01)
for index in range(4):
    assert corpus_pause.latch_corpus_pause(scope=f'{prefix}-{index}', reason='changed',
                                           detail=prefix, required_action='repair')
'''
    gate = tmp_path / 'start'
    ready_paths = [tmp_path / f'ready-{index}' for index in range(2)]
    source = str(Path(__file__).resolve().parents[2] / 'src')
    child_env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        value for value in (source, os.environ.get('PYTHONPATH')) if value
    ))
    workers = []
    try:
        for index, ready in enumerate(ready_paths):
            workers.append(subprocess.Popen(
                [sys.executable, '-B', '-c', code, str(gate), str(ready), f'ws-{index}',
                 str(Path(corpus_pause.__file__).resolve())],
                env=child_env,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            ))
        deadline = time.monotonic() + 20
        while not all(path.exists() for path in ready_paths):
            assert time.monotonic() < deadline, 'pause writers did not reach the start gate'
            time.sleep(0.01)
        gate.write_text('go')
        for worker in workers:
            _stdout, stderr = worker.communicate(timeout=20)
            assert worker.returncode == 0, stderr
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait(timeout=5)

    assert {pause.scope for pause in corpus_pause.read_corpus_pauses()} == {
        f'ws-{worker}-{index}' for worker in range(2) for index in range(4)
    }
