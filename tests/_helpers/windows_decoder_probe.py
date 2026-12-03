"""Exercise OS controls from inside an HTML reader. Only scratch tests launch this entry."""
import ctypes
import json
import os
import runpy
import socket
import subprocess
import sys
import time
from pathlib import Path


def attempt(operation):
    try:
        operation()
        return 'allowed'
    except TimeoutError:
        return 'timeout'
    except OSError as error:
        return error.winerror or error.errno


def probe_reader(original, request):
    from daecore.document_extraction import frames, limits

    plan = json.loads(request)
    if plan == 'memory-abort':
        try:
            bytearray(limits.WORKER_BYTES)
        except MemoryError:
            os._exit(17)  # A native allocator may terminate without returning a memory reply.
        return original(b'<p>Allocation succeeded.</p>')
    if plan == 'memory':
        # Allocate inside the real worker's MemoryError boundary, with the job already accounting for Python.
        bytearray(limits.WORKER_BYTES)
        return original(b'<p>Allocation succeeded.</p>')
    if plan == 'decoding':
        frames.send(sys.__stdout__.buffer, b'entered', 1)
        time.sleep(120)
        raise AssertionError('the parent-death test left a reader running')

    def connect(address):
        with socket.create_connection(address, timeout=3):
            pass

    def signal_event():
        if not ctypes.windll.kernel32.SetEvent(ctypes.c_void_p(plan['event'])):
            raise ctypes.WinError()

    # Inspect the calling process's immediate job, without inheriting a job handle.
    site = Path(sys.argv[-1])
    sys.path.extend([str(site / 'win32'), str(site / 'win32/lib')])
    import pywin32_bootstrap  # noqa: F401
    import win32api
    import win32job

    # The confined decoder runs in its launcher's job. A plain control may be in no job at all.
    in_job = win32job.IsProcessInJob(win32api.GetCurrentProcess(), None)
    job = win32job.QueryInformationJobObject(None, win32job.JobObjectExtendedLimitInformation) if in_job else None
    if plan == 'job':
        child = attempt(lambda: subprocess.run([sys.executable, '-I', '-S', '-c', 'pass'], check=True, timeout=10))
        return original(f'<p>{child} {job["JobMemoryLimit"]}</p>'.encode())
    observed = {
        'outside': attempt(lambda: connect(('1.1.1.1', 443))),
        'loopback': attempt(lambda: connect(('127.0.0.1', plan['port']))),
        'read': attempt(lambda: Path(plan['secret']).read_bytes()),
        'home': attempt(lambda: os.listdir(plan['home'])),
        'write': attempt(lambda: Path(plan['scratch_write']).write_bytes(b'x')),
        'program_write': attempt(lambda: Path(plan['program_write']).write_bytes(b'x')),
        'child': attempt(lambda: subprocess.run([plan['cmd'], '/d', '/c', 'exit', '0'], check=True, timeout=10)),
        'event': attempt(signal_event),
        'environment': sorted(os.environ),
        'job': [job['BasicLimitInformation']['ActiveProcessLimit'], job['JobMemoryLimit'],
                job['BasicLimitInformation']['LimitFlags']] if job else None,
    }
    return original(('<p>' + json.dumps(observed) + '</p>').encode())


def install(frame, event, _arg):
    if (event == 'call' and frame.f_code.co_name == 'main'
            and frame.f_globals.get('__name__') == 'daecore.document_extraction.worker'):
        sys.setprofile(None)
        from daecore.document_extraction import providers

        original = providers.html
        providers.html = lambda data: probe_reader(original, data)


if __name__ == '__main__':
    sys.setprofile(install)
    entry = Path(__file__).with_name('entry.py')
    if sys.argv[1:2] == ['--probe-control']:
        def serve(**kwargs):
            from daecore.document_extraction.worker import main
            main(**kwargs)
        runpy.run_path(str(entry))['main'](serve)
    else:
        runpy.run_path(str(entry), run_name='__main__')
