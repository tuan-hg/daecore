"""Daecore's own memory: the service, the workers it starts and each agent app's connection."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from daecore import lifecycle_gate
from daecore.daemon import trust
from daecore.lifecycle_gate import lifecycle_control_dir
from daecore.paths import relay_script_path
from daecore.relay_support import processes
from daecore.status.process_memory import measure_process_memory
from daecore.subprocesses import WINDOWS_RELAY_LOADER, no_window_kwargs
from tests._helpers.processes import correct_wall_clock, publish_service


def _started(child, script):
    # A command line can be visible before the interpreter has loaded its script.
    ready = script.with_suffix('.ready')
    deadline = time.monotonic() + 20
    while not ready.exists():
        assert child.poll() is None, f'relay exited with {child.returncode}'
        assert time.monotonic() < deadline, 'the relay never started'
        time.sleep(0.05)
    assert str(script) in psutil.Process(child.pid).cmdline()


def _others_private_memory_readable(pid) -> bool:
    """Whether this system tells an ordinary account another process's private memory; macOS refuses."""
    try:
        psutil.Process(pid).memory_full_info()
    except psutil.AccessDenied:
        return False
    return True


@pytest.mark.parametrize('loader', [('-I',), WINDOWS_RELAY_LOADER], ids=['script', 'runpy'])
def test_status_measures_the_service_its_workers_and_the_relays_agent_apps_start(tmp_path, loader):
    script = relay_script_path()
    script.parent.mkdir(parents=True)
    script.write_text(
        "import time\nfrom pathlib import Path\nPath(__file__).with_suffix('.ready').touch()\ntime.sleep(60)\n",
        encoding='utf-8',
    )
    # Hosts start the relay with a base interpreter; a venv launcher would add a second process.
    interpreter = getattr(sys, '_base_executable', sys.executable)
    children = []
    try:
        children.append(subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(60)'],
                                         **no_window_kwargs()))
        children.append(subprocess.Popen([interpreter, '-I', '-c', 'import time; time.sleep(60)', str(script)],
                                         **no_window_kwargs()))
        children.append(subprocess.Popen([interpreter, *loader, str(script)], **no_window_kwargs()))
        _started(children[-1], script)
        # Where the system refuses, status reports another process's private memory as unknown, never as zero.
        readable = _others_private_memory_readable(children[-1].pid)
        stopped = measure_process_memory(None, tmp_path)
        assert stopped['service']['processes'] == stopped['workers']['processes'] == 0
        connections = stopped['connections']
        assert connections['processes'] == 1
        assert stopped['total']['processes'] == 1
        assert stopped['total']['private_bytes'] == connections['private_bytes']
        assert connections['private_bytes'] > 0 if readable else connections['private_bytes'] is None
        assert stopped['gpu'] is None
        publish_service()
        running = measure_process_memory(os.getpid(), tmp_path)
        service = running['service']
        assert service['processes'] == 1 and service['private_bytes'] > 0
        # Both ordinary children are workers. The relay is also a child, but counts only once.
        workers = running['workers']
        assert workers['processes'] >= 2
        assert running['connections']['processes'] == 1
        assert running['total']['processes'] == workers['processes'] + 2
        if readable:
            assert running['total']['private_bytes'] == sum(
                running[role]['private_bytes'] for role in ('service', 'workers', 'connections')
            )
        else:
            assert running['total']['private_bytes'] is None
            assert running['total']['measured_bytes'] >= service['private_bytes']
        assert workers['private_bytes'] > 0 if readable else workers['private_bytes'] is None
        if os.name == 'nt' or sys.platform.startswith('linux'):
            assert service['peak_bytes'] >= service['private_bytes']
        assert (running['committed_bytes'] is not None) is (os.name == 'nt')
        start = processes.process_start_token(os.getpid())
        publish_service(process_start_token=start[:-1] + str((int(start[-1]) + 1) % 10))
        assert measure_process_memory(os.getpid(), tmp_path)['service']['processes'] == 0  # a recycled PID
    finally:
        for child in children:
            child.kill()
            child.wait()


@pytest.mark.skipif(sys.platform != 'linux', reason='only Linux derives a start time from the boot time')
def test_a_clock_correction_leaves_the_service_counted(tmp_path, monkeypatch):
    # The service records the time moments after its process began.
    publish_service(started_at=psutil.Process().create_time() + 1)
    correct_wall_clock(tmp_path, monkeypatch, os.getpid())
    assert measure_process_memory(os.getpid(), tmp_path)['service']['processes'] == 1


def test_a_console_host_is_no_worker_and_gpu_use_counts_only_daecores_processes(monkeypatch, tmp_path):
    import daecore.inference.memory_budget as budget

    class Fake:
        def __init__(self, pid, name, *, cmdline=(), children=()):
            self.pid, self._name, self._cmdline, self._children = pid, name, list(cmdline), list(children)
            self.info = {'name': name}

        def name(self):
            return self._name

        def cmdline(self):
            return self._cmdline

        def children(self, recursive=False):
            return self._children

        def create_time(self):
            return 10.0 + self.pid

        def memory_info(self):
            return SimpleNamespace(rss=self.pid << 20, peak_wset=self.pid << 21, private=self.pid << 20)

        def is_running(self):
            return True

    worker, console = Fake(2, 'python.exe'), Fake(3, 'conhost.exe')
    service = Fake(1, 'pythonw.exe', children=[worker, console])
    relay = Fake(4, 'pythonw.exe', cmdline=['pythonw.exe', str(relay_script_path())])
    elsewhere = Fake(5, 'python.exe', cmdline=['python.exe', str(tmp_path / 'other' / 'mcp_relay.py')])
    monkeypatch.setattr(psutil, 'Process', {fake.pid: fake for fake in (service, worker, console)}.__getitem__)
    monkeypatch.setattr(psutil, 'process_iter', lambda attrs=None: [relay, elsewhere, Fake(6, 'chrome.exe')])
    monkeypatch.setattr(budget, 'private_resident_bytes', lambda pid: pid << 20)
    monkeypatch.setattr(lifecycle_gate, 'process_start_mark', lambda process: process.create_time())
    monkeypatch.setattr(trust, 'published_start_token', lambda pid: 'a start')
    monkeypatch.setattr(processes, 'process_start_token', lambda pid: 'a start')
    recorded = budget.recorded_gpu_use
    asked = []
    monkeypatch.setattr(budget, 'recorded_gpu_use',
                        lambda identities: asked.append(sorted(identities)) or {'used_bytes': 5, 'total_bytes': 8})
    memory = measure_process_memory(1, tmp_path)
    assert memory['workers'] == {'processes': 1, 'private_bytes': 2 << 20, 'peak_bytes': 2 << 21}
    assert memory['connections'] == {'processes': 1, 'private_bytes': 4 << 20, 'peak_bytes': 4 << 21}
    # Only the service and its worker hold Daecore's GPU memory.
    assert asked == [[(1, 11.0), (2, 12.0)]] and memory['gpu'] == {'used_bytes': 5, 'total_bytes': 8}
    assert memory['committed_bytes'] == 3 << 20
    assert memory['total'] == {'private_bytes': 7 << 20, 'processes': 3, 'measured_processes': 3,
                               'measured_bytes': 7 << 20, 'enumerated': True}
    with monkeypatch.context() as patch:
        named = Fake(7, processes.RELAY_IMAGE, cmdline=[processes.RELAY_IMAGE, str(relay_script_path())])
        unrelated = Fake(8, processes.RELAY_IMAGE, cmdline=[processes.RELAY_IMAGE, 'other.py'])
        command = [processes.RELAY_IMAGE, *WINDOWS_RELAY_LOADER, str(relay_script_path())]
        loaded = Fake(9, processes.RELAY_IMAGE, cmdline=command)
        extra = Fake(10, processes.RELAY_IMAGE, cmdline=[*command, 'extra'])
        other = Fake(11, processes.RELAY_IMAGE, cmdline=[*command[:-1], str(tmp_path / 'mcp_relay.py')])
        patch.setattr(psutil, 'process_iter', lambda attrs=None: [named, unrelated, relay, extra, other])
        both = measure_process_memory(1, tmp_path)
        assert both['connections']['processes'] == 2 and both['total']['private_bytes'] == 14 << 20
        with monkeypatch.context() as mixed:
            mixed.setattr(psutil, 'process_iter', lambda attrs=None: [loaded, named, relay, extra, other])
            total = measure_process_memory(1, tmp_path)
            assert total['connections']['processes'] == 3 and total['total']['private_bytes'] == 23 << 20

        def denied():
            raise psutil.AccessDenied()

        patch.setattr(named, 'cmdline', denied)
        partial = measure_process_memory(1, tmp_path)
        assert partial['total']['private_bytes'] is None and not partial['total']['enumerated']
        assert partial['total']['measured_bytes'] == 7 << 20
    with monkeypatch.context() as patch:
        from daecore.daemon import runtime

        native = runtime.native_relay_command()
        binary = Path(native[0])
        physical = binary.parent.parent / ('a' * 64) / binary.name
        candidates = []
        for pid, image, args in (
            (7, binary, native), (8, physical, native), (9, tmp_path / binary.name, native),
            (10, physical, [*native, 'extra']), (11, physical, [*native[:-1], str(tmp_path)]),
            (12, binary.parent.parent / 'fake' / binary.name, native),
        ):
            candidate = Fake(pid, processes.RELAY_IMAGE, cmdline=args)
            candidate.exe = lambda path=image: str(path)
            candidates.append(candidate)
        patch.setattr(psutil, 'process_iter', lambda attrs=None: candidates)
        assert measure_process_memory(1, tmp_path)['connections']['private_bytes'] == 15 << 20
        candidates[0].exe = denied
        assert not measure_process_memory(1, tmp_path)['total']['enumerated']
    # A relay can be seen by both enumerators. A denied process cannot be counted as zero.
    with monkeypatch.context() as patch:
        patch.setattr(service, 'children', lambda recursive: [worker, worker, relay, console])
        patch.setattr(budget, 'private_resident_bytes', lambda pid: None if pid == 2 else pid << 20)
        partial = measure_process_memory(1, tmp_path)
        assert partial['total'] == {'private_bytes': None, 'processes': 3, 'measured_processes': 2,
                                    'measured_bytes': 5 << 20, 'enumerated': True}
        assert partial['connections'] == memory['connections']
        assert partial['workers']['processes'] == 1 and partial['workers']['private_bytes'] is None
    with monkeypatch.context() as patch:
        def refused(recursive):
            raise psutil.AccessDenied()

        patch.setattr(service, 'children', refused)
        total = measure_process_memory(1, tmp_path)['total']
        assert total['private_bytes'] is None and total['measured_bytes'] == 5 << 20 and not total['enumerated']
    with monkeypatch.context() as patch:
        starts = iter(['a start', 'another process'])
        patch.setattr(processes, 'process_start_token', lambda pid: next(starts))
        changed = measure_process_memory(1, tmp_path)
        assert changed['total']['private_bytes'] is None and not changed['total']['enumerated']
        assert changed['service']['processes'] == changed['workers']['processes'] == 0
        assert changed['connections'] == memory['connections']
    # A damaged journal makes GPU memory unknown; the rest of status still reads.
    monkeypatch.setattr(budget, 'recorded_gpu_use', recorded)
    journal = lifecycle_control_dir() / 'model-memory.state'
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_bytes(bytes(100))
    memory = measure_process_memory(1, tmp_path)
    assert memory['gpu'] == {'used_bytes': None, 'total_bytes': None}
    assert memory['service']['processes'] == 1
    # A service that published no start proves nothing, even where no start can be read.
    monkeypatch.setattr(trust, 'published_start_token', lambda pid: None)
    monkeypatch.setattr(processes, 'process_start_token', lambda pid: None)
    assert measure_process_memory(1, tmp_path)['service']['processes'] == 0
