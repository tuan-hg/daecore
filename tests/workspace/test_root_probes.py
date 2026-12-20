"""An actually blocked helper cannot hold healthy roots or accumulate workers."""
import os
import time

import psutil
import pytest

from daecore.workspace.filesystem import RootObservation
from daecore.workspace.probes import RootProbePool, probe_workspaces
from daecore.workspace.registry import WorkspaceEntry


@pytest.mark.skipif(os.name != 'nt', reason='Windows worker creation flags')
def test_probe_start_uses_windowless_spawn_policy(monkeypatch):
    import _winapi
    import subprocess

    events = []
    def start(*args):
        events.append(args[5])
        raise OSError('mocked worker start')

    monkeypatch.setattr(_winapi, 'CreateProcess', start)
    pool = RootProbePool()
    try:
        with pytest.raises(OSError, match='mocked worker start'):
            pool.poll((WorkspaceEntry('ws-windowless', 'test', 'uninspected'),))
    finally:
        pool.close()
    assert events == [subprocess.CREATE_NO_WINDOW]


@pytest.fixture
def delayed_start(monkeypatch, tmp_path):
    from tests.workspace.test_checker_faults import _peer

    _peer(monkeypatch, tmp_path, r"""
time.sleep(.5)
send(b'DCF1\tready')
parts = read().split(b'\t', 4)
send(b'\t'.join([*parts[:3], b'present', b'1,2,3,', parts[4]]))
read()
""")


def test_closing_during_bootstrap_releases_both_pipe_ends(delayed_start):
    entries = [WorkspaceEntry(f'ws-{i:08}', 'starting', 'healthy') for i in range(2)]
    pool = RootProbePool()
    try:
        assert pool.poll(entries) == ()
    finally:
        pool.close()


def test_helper_bootstrap_does_not_spend_the_filesystem_deadline(delayed_start):
    pool = RootProbePool(timeout=.2, workers=1)
    entry = WorkspaceEntry('ws-abcdefgh', 'healthy', 'healthy')
    result = None
    deadline = time.monotonic() + 5
    try:
        while result is None and time.monotonic() < deadline:
            finished = pool.poll((entry,))
            if finished:
                result = finished[0][1]
            time.sleep(.01)
    finally:
        pool.close()
    assert result is not None and result.state == 'present'


def test_stuck_io_is_terminated_while_other_roots_complete(tmp_path):
    entries = [WorkspaceEntry(f'ws-{name}', name, str(tmp_path)) for name in ('aaaa', 'bbbb', 'cccc')]
    pool = RootProbePool(timeout=1.0)
    results = {}
    longest_poll = 0.0
    try:
        initial = [WorkspaceEntry(f'ws-init{i}', 'ready', str(tmp_path)) for i in range(2)]
        deadline = time.monotonic() + 15
        while initial:
            if time.monotonic() >= deadline:
                pytest.fail('worker startup timed out')
            for entry, result in pool.poll(initial):
                assert result.state == 'present'
                initial.remove(entry)
            time.sleep(.01)
        psutil.Process(pool._slots[0].process.pid).suspend()
        started = time.monotonic()
        while len(results) < 3 and time.monotonic() - started < 8:
            before = time.monotonic()
            finished = pool.poll([entry for entry in entries if entry.workspace_id not in results])
            longest_poll = max(longest_poll, time.monotonic() - before)
            for entry, observation in finished:
                results[entry.workspace_id] = observation
            time.sleep(0.01)
    finally:
        pool.close()
    assert len(results) == 3
    assert results['ws-bbbb'].state == results['ws-cccc'].state == 'present'
    assert results['ws-aaaa'].state == 'inaccessible'
    assert 'timed out' in results['ws-aaaa'].detail
    assert longest_poll < 0.75, 'poll waited for blocked filesystem I/O'
    assert time.monotonic() - started < 8


def test_refresh_preflight_uses_real_child_probes(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    entry = WorkspaceEntry('ws-abcdefgh', 'example', str(root))
    result = probe_workspaces((entry,))[entry.workspace_id]
    assert result.state == 'present' and result.identity


def test_dead_idle_worker_is_replaced_before_sampling_another_root(tmp_path):
    pool = RootProbePool(timeout=1., workers=1)
    first = WorkspaceEntry('ws-abcdefgh', 'first', str(tmp_path))
    second = WorkspaceEntry('ws-ijklmnop', 'second', str(tmp_path))

    def sample(entry):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            for sampled, result in pool.poll((entry,)):
                if sampled == entry:
                    return result
            time.sleep(.01)
        raise AssertionError('healthy root was never sampled')

    try:
        assert sample(first).state == 'present'
        worker = pool._slots[0].process
        worker.terminate()
        worker.join(timeout=1)
        assert sample(second).state == 'present'
    finally:
        pool.close()


def test_preflight_has_a_deadline_even_if_no_slot_produces_a_result(monkeypatch):
    from daecore.workspace import probes

    closed = []

    class ExitingProcess:
        pid = 42
        alive = True

        def is_alive(self):
            return self.alive

        def terminate(self):
            pass

        kill = terminate

        def join(self, timeout):
            if timeout > 0:
                self.alive = False

        def close(self):
            assert not self.alive

    class StalledPool(RootProbePool):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            pipe = SimpleNamespace(close=lambda: None, stopped=lambda deadline: deadline == 4.)
            self._slots.append(SimpleNamespace(process=ExitingProcess(), pipe=pipe))

        def poll(self, entries):
            return ()

        def close(self, *, timeout):
            closed.append(timeout)
            super().close(timeout=timeout)

        def batch_timeout(self, count):
            return 2.0

    from types import SimpleNamespace

    clock = [0.]

    def sleep(_delay):
        clock[0] += 1.

    monkeypatch.setattr(probes, 'RootProbePool', StalledPool)
    monkeypatch.setattr(probes, 'time', SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    entry = WorkspaceEntry('ws-abcdefgh', 'blocked', 'blocked')
    result = probe_workspaces((entry,), timeout=.1)[entry.workspace_id]
    assert result.state == 'inaccessible' and 'deadline' in result.detail
    assert closed == [2.]


def test_preflight_reaping_uses_remaining_operation_time(monkeypatch):
    from types import SimpleNamespace

    from daecore.workspace import probes

    clock, reaped = [100.], []

    class CompletedPool:
        def __init__(self, **_kwargs):
            pass

        def batch_timeout(self, count):
            return 13.

        def poll(self, entries):
            clock[0] += 4.
            return [(entry, RootObservation('present', entry.root_path)) for entry in entries]

        def close(self, *, timeout=2.):
            # Model an OS exit requiring longer than the old private cutoff.
            # No extra budget is minted after sampling spent four seconds.
            assert timeout == 11.
            reaped.append(True)

    monkeypatch.setattr(probes, 'RootProbePool', CompletedPool)
    monkeypatch.setattr(probes, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    entry = WorkspaceEntry('ws-abcdefgh', 'healthy', 'healthy')
    assert probe_workspaces((entry,))[entry.workspace_id].state == 'present'
    assert reaped == [True]
