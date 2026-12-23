"""Exercise the Windows job and AppContainer using scratch program files and real pipes."""
from __future__ import annotations

import io
import json
import os
import shutil
import socket
import subprocess
import sys
import sysconfig
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from daecore.document_extraction import frames, limits, session
from tests._helpers import decoder_program, extracted_documents

pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='Windows AppContainer and Job Object')


@pytest.fixture(scope='module')
def pool(tmp_path_factory):
    from tests._helpers.windows_decoder_profile import ProfilePool

    return ProfilePool(tmp_path_factory.getbasetemp())


@pytest.fixture(scope='module')
def documents(tmp_path_factory):
    folder = tmp_path_factory.mktemp('samples')
    return {'.' + fmt: getattr(extracted_documents, fmt)(folder / ('guide.' + fmt)).read_bytes()
            for fmt in ('pdf', 'html', 'docx', 'pptx')}


def loaded_packages(documents):
    # Record the actual plain entry's site imports after serving all four formats.
    cmd = decoder_program.command()
    script = cmd.index('-u') + 1
    inventory = '''
import atexit, json, runpy, sys
from pathlib import Path
sys.argv = sys.argv[1:]
site = Path(sys.argv[-1]).resolve()
def report():
    paths = (Path(p).resolve() for m in tuple(sys.modules.values()) if (p := getattr(m, '__file__', None)))
    print(json.dumps(sorted({p.relative_to(site).parts[0] for p in paths if site in p.parents})), file=sys.stderr)
atexit.register(report)
runpy.run_path(sys.argv[0], run_name='__main__')
'''
    requests = io.BytesIO()
    for number, (suffix, data) in enumerate(documents.items(), 1):
        frames.send(requests, suffix.encode(), number, data)
    result = subprocess.run([*cmd[:script], '-c', inventory, *cmd[script:]], input=requests.getvalue(),
                            capture_output=True, timeout=60, check=True)
    wire = io.BytesIO(result.stdout)
    frames.receive(wire, frames.READY, 0)
    for number in range(1, len(documents) + 1):
        assert json.loads(frames.receive(wire, frames.RESULT, number))['disposition'] == 'parsed'
    return json.loads(result.stderr.splitlines()[-1])


def copy_runtime(folder, documents):
    from tests._helpers.windows_decoder_profile import GRANTS

    base, site, program = (folder / key for key in GRANTS)
    original = Path(sys.base_prefix)
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', 'site-packages')
    base.mkdir()
    for item in original.iterdir():
        if item.is_file() and item.suffix.lower() in {'.exe', '.dll', '.zip', '._pth'}:
            shutil.copy2(item, base)
    for part in ('Lib', 'DLLs'):
        shutil.copytree(original / part, base / part, ignore=ignore)
    packages = Path(sysconfig.get_path('purelib'))
    site.mkdir()
    # Only the test entry imports win32job to inspect the running job.
    for top in set(loaded_packages(documents)) | {'win32', 'pywin32_system32'}:
        item = packages / top
        if item.is_dir():
            shutil.copytree(item, site / top, ignore=ignore)
        else:
            shutil.copy2(item, site / top)
    shutil.copytree(Path(session.__file__).resolve().parents[1], program / 'daecore', ignore=ignore)
    entry = program / 'daecore' / 'document_extraction' / 'entry.py'
    shutil.copy2(Path(extracted_documents.__file__).with_name('windows_decoder_probe.py'),
                 entry.with_name('probe.py'))
    return base / 'python.exe', entry, site


@pytest.fixture(scope='module')
def runtime(pool, documents):
    from daecore.windows_processes import prepare_images
    from tests._helpers.windows_decoder_profile import GRANTS, grant

    with pool.profile() as name:
        layout = copy_runtime(pool.base / name, documents)
        prepare_images(layout[0])
        for part in GRANTS:
            grant(pool, name, part)
        yield (name, *layout)


@contextmanager
def running(runtime, *, confined, probe=False, extra_handles=()):
    from daecore.document_extraction.windows_launcher import spawn_decoder

    name, base, entry, site = runtime
    if probe:
        entry = entry.with_name('probe.py')
    if confined:
        child = spawn_decoder(base, entry, (site,), name)
    else:
        startup = subprocess.STARTUPINFO()
        if extra_handles:
            startup.lpAttributeList = {'handle_list': list(extra_handles)}
        args = ([entry, '--probe-control'] if probe or entry.name != 'entry.py' else
                [Path(decoder_program.__file__).with_name('plain_entry.py'), entry])
        child = subprocess.Popen([base, '-I', '-B', '-S', '-u', *args, site], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, startupinfo=startup)
    with watched_child(child, confined=confined):
        yield child


@contextmanager
def watched_child(child, *, confined):
    with child:
        watchdog = threading.Timer(limits.WORKER_SECONDS, child.terminate)
        watchdog.start()
        try:
            yield child
        finally:
            watchdog.cancel()
            watchdog.join()
            if not confined and child.poll() is None:
                child.kill()


def test_real_entry_produces_the_same_four_wire_results_and_reports_start_times(runtime, documents, record_property):
    replies = {}
    for confined in (False, True):
        samples = []
        for repeat in range(5):
            start = time.perf_counter()
            with running(runtime, confined=confined) as child:
                frames.receive(child.stdout, frames.READY, 0)
                if confined and repeat == 0:
                    import psutil

                    assert psutil.Process(child.pid).name() == 'Daecore.exe'
                samples.append(round((time.perf_counter() - start) * 1000, 1))
                if repeat == 0:
                    for number, (suffix, data) in enumerate(documents.items(), 1):
                        frames.send(child.stdin, suffix.encode(), number, data)
                        body = frames.receive(child.stdout, frames.RESULT, number)
                        assert json.loads(body)['disposition'] == 'parsed'
                        if confined:
                            assert body == replies[suffix], suffix
                        else:
                            replies[suffix] = body
                child.stdin.close()
                assert child.wait(limits.WORKER_SECONDS) == 0
        label = 'contained' if confined else 'plain'
        record_property(label + '_ready_ms', samples)
        print(f'{label} start to ready (ms): {samples}')


def test_denied_operations_and_inherited_handles_have_working_plain_controls(runtime, tmp_path, monkeypatch):
    import win32event
    import win32job

    _, _, entry, _ = runtime
    monkeypatch.setenv('DECODER_ENV_CANARY', 'parent only')
    secret = tmp_path / 'secret'
    secret.write_bytes(b'scratch file')
    home = Path.home()
    home.mkdir(parents=True, exist_ok=True)
    event = win32event.CreateEvent(None, True, False, None)
    try:
        os.set_handle_inheritable(int(event), True)
        for confined in (False, True):
            with socket.socket() as listener:
                listener.bind(('127.0.0.1', 0))
                listener.listen()
                plan = dict(secret=str(secret), home=str(home), port=listener.getsockname()[1], event=int(event),
                            scratch_write=str(tmp_path / str(confined)), program_write=str(entry.parent / str(confined)),
                            cmd=str(Path(os.environ['SystemRoot']) / 'System32/cmd.exe'))
                with running(runtime, confined=confined, probe=True, extra_handles=(int(event),)) as child:
                    frames.receive(child.stdout, frames.READY, 0)
                    frames.send(child.stdin, b'.html', 1, json.dumps(plan).encode())
                    reply = json.loads(frames.receive(child.stdout, frames.RESULT, 1))
                    assert reply['disposition'] == 'parsed', reply
                    outcome = json.loads(reply['document']['text'])
                    environment = outcome.pop('environment')
                    job = outcome.pop('job')
                    protections = outcome.pop('protections')
                listener.settimeout(.5)
                if confined:
                    required = (win32job.JOB_OBJECT_LIMIT_ACTIVE_PROCESS | win32job.JOB_OBJECT_LIMIT_JOB_MEMORY
                                | win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                                | win32job.JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION)
                    assert job is not None, 'the confined decoder must run in its launcher job'
                    count, memory, flags = job
                    assert (count, memory, flags & required) == (1, limits.WORKER_BYTES, required)
                    # The library bits refuse another computer and untrusted writers, and prefer System32.
                    assert protections == {'handles': 3, 'extensions': 1, 'fonts': 1, 'libraries': 7}
                    assert 'DECODER_ENV_CANARY' not in environment
                    assert outcome['outside'] == 10013
                    assert outcome['loopback'] in (10013, 'timeout')
                    with pytest.raises(TimeoutError):
                        listener.accept()
                    for operation in ('read', 'home', 'write', 'program_write'):
                        assert outcome[operation] in (5, 13), (operation, outcome)
                    assert outcome['child'] == 1816  # ERROR_NOT_ENOUGH_QUOTA from the one-process job.
                    assert outcome['event'] != 'allowed'
                    assert win32event.WaitForSingleObject(event, 0) == win32event.WAIT_TIMEOUT
                else:
                    assert set(outcome.values()) == {'allowed'}, outcome
                    assert protections == dict.fromkeys(protections, 0)
                    connection, _ = listener.accept()
                    connection.close()
                    assert win32event.WaitForSingleObject(event, 0) == win32event.WAIT_OBJECT_0
                    win32event.ResetEvent(event)
    finally:
        event.Close()


def test_job_memory_exhaustion_returns_the_workers_memory_reply(runtime):
    with running(runtime, confined=True, probe=True) as child:
        frames.receive(child.stdout, frames.READY, 0)
        frames.send(child.stdin, b'.html', 1, b'"memory"')
        reply = json.loads(frames.receive(child.stdout, frames.RESULT, 1))
        assert (reply['disposition'], reply['cause'], reply['document']) == ('limit', 'memory', None)


def test_job_accounts_for_an_aborted_allocation_without_a_reader_reply(runtime, tmp_path):
    from daecore.document_extraction.windows_launcher import spawn_decoder
    from daecore.file_hash import sha256_file
    from daecore.input_budget import MemoryLimitExceeded

    name, base, entry, site = runtime
    path = tmp_path / 'document.html'
    path.write_bytes(b'"memory-abort"')
    with decoder_program.open_session(tmp_path, lambda: spawn_decoder(base, entry.with_name('probe.py'), (site,), name)) as decoder:
        with pytest.raises(MemoryLimitExceeded):
            decoder.extract(path, suffix='.html', sha256=sha256_file(path))


def test_explicit_native_out_of_memory_exit_is_a_memory_limit():
    from daecore.document_extraction.windows_launcher import DecoderProcess
    from daecore.input_budget import MemoryLimitExceeded

    command = [sys.executable, '-I', '-S', '-B', '-c', 'import ctypes; ctypes.windll.kernel32.ExitProcess(0xe0000008)']
    with subprocess.Popen(command) as child, pytest.raises(MemoryLimitExceeded):
        DecoderProcess.classify_exit(child, Path('test.pdf'), 'a'*64, time.monotonic() + limits.WORKER_SECONDS)


def owner_command(runtime, marker, mode):
    name, base, entry, site = runtime
    return [sys.executable, '-B', '-m', 'tests._helpers.windows_decoder_owner', mode, name, base,
            entry.with_name('probe.py'), site, marker]


def test_decoder_nests_inside_a_host_job_that_forbids_breakaway(runtime, documents, tmp_path):
    requests = [(suffix, data.hex()) for suffix, data in documents.items()]
    result = subprocess.run(owner_command(runtime, tmp_path, 'nested'), input=json.dumps(requests),
                            capture_output=True, text=True, timeout=limits.WORKER_SECONDS * 3, check=True)
    *results, finished = result.stdout.splitlines()
    assert finished == 'reaped'
    *nested_results, job, memory = [bytes.fromhex(line) for line in results]
    with running(runtime, confined=True) as child:
        frames.receive(child.stdout, frames.READY, 0)
        for number, ((suffix, data), nested_body) in enumerate(zip(documents.items(), nested_results, strict=True), 1):
            frames.send(child.stdin, suffix.encode(), number, data)
            assert json.loads(nested_body)['disposition'] == 'parsed'
            assert frames.receive(child.stdout, frames.RESULT, number) == nested_body
    assert json.loads(job)['document']['text'].strip() == f'1816 {limits.WORKER_BYTES}'
    limited = json.loads(memory)
    assert (limited['disposition'], limited.get('cause'), limited['document']) == ('limit', 'memory', None)


@pytest.mark.parametrize('stage', ['suspended', 'assigned', 'resumed', 'decoding'])
def test_parent_death_ends_the_decoder_at_creation_and_inside_a_reader(runtime, tmp_path, stage):
    import win32api
    import win32con
    import win32event

    marker = tmp_path / 'child-pid'
    with subprocess.Popen(owner_command(runtime, marker, stage), stderr=subprocess.PIPE) as owner:
        try:
            deadline = time.monotonic() + limits.STARTUP_SECONDS
            while not marker.exists() or not marker.stat().st_size:
                assert owner.poll() is None, owner.stderr.read()
                assert time.monotonic() < deadline, stage
                time.sleep(.02)
            child = win32api.OpenProcess(win32con.SYNCHRONIZE | win32con.PROCESS_TERMINATE, False,
                                         int(marker.read_text(encoding='ascii')))
            try:
                assert win32event.WaitForSingleObject(child, 0) == win32event.WAIT_TIMEOUT
                owner.kill()
                owner.wait(10)
                assert win32event.WaitForSingleObject(child, 10000) == win32event.WAIT_OBJECT_0
            finally:
                try:
                    # Even a broken kill-on-close policy must not strand a suspended test process.
                    if win32event.WaitForSingleObject(child, 0) == win32event.WAIT_TIMEOUT:
                        win32api.TerminateProcess(child, 1)
                        assert win32event.WaitForSingleObject(child, 10000) == win32event.WAIT_OBJECT_0
                finally:
                    child.Close()
        finally:
            if owner.poll() is None:
                owner.kill()


def test_each_partial_launch_releases_its_handles_and_process(runtime, pool, tmp_path):
    before = pool.profiles()
    result = subprocess.run(owner_command(runtime, tmp_path / 'unused', 'failures'), capture_output=True,
                            timeout=90, text=True)
    assert result.returncode == 0, result.stderr
    assert 'resumed' in json.loads(result.stdout)
    assert pool.profiles() == before


def test_crash_sweep_removes_the_planted_profile_and_entry_and_preserves_a_live_owner(pool):
    from daecore.document_extraction.windows_launcher import decoder_profile_sid
    from tests._helpers.windows_decoder_profile import grant, has_entry

    with pool.profile() as live:
        live_dir = pool.base / live / 'program'
        live_dir.mkdir()
        grant(pool, live, 'program')
        planted = subprocess.run([sys.executable, '-B', '-m', 'tests._helpers.windows_decoder_profile', str(pool.base)],
                                 capture_output=True, text=True, timeout=60)
        assert planted.returncode == 0, planted.stderr
        dead = planted.stdout.strip()
        assert pool.owns(dead)
        orphan_dir = pool.base / dead / 'program'
        dead_sid, live_sid = map(decoder_profile_sid, (dead, live))
        assert dead.lower() in pool.profiles() and has_entry(orphan_dir, dead_sid)
        pool.sweep()
        assert dead.lower() not in pool.profiles() and not has_entry(orphan_dir, dead_sid)
        assert live.lower() in pool.profiles() and has_entry(live_dir, live_sid)
    assert live.lower() not in pool.profiles() and not has_entry(live_dir, live_sid)
