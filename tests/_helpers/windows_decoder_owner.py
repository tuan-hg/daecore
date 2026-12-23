"""Disposable parent for testing abrupt death and partial Windows launches."""
import json
import sys
import time
from pathlib import Path

import psutil
import win32api
import win32con
import win32event
import win32job

from daecore.document_extraction import frames
from daecore.document_extraction.windows_launcher import spawn_decoder

STAGES = ('sid', 'job', 'limits', 'stdin', 'stdout', 'stderr', 'attributes', 'handle_list',
          'capabilities', 'job_list', 'protections', 'suspended', 'assigned', 'resumed')


def wait_for_parent(pid, marker):
    marker.write_text(str(pid), encoding='ascii')
    time.sleep(120)
    raise AssertionError('test did not kill the decoder owner')


def nested(name, base, entry, site):
    # Keep the only handle open until the result has reached the outer test.
    host = win32job.CreateJobObject(None, '')
    kind = win32job.JobObjectExtendedLimitInformation
    settings = win32job.QueryInformationJobObject(host, kind)
    settings['BasicLimitInformation']['LimitFlags'] = win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(host, kind, settings)
    win32job.AssignProcessToJobObject(host, win32api.GetCurrentProcess())
    for program, requests in [(entry.with_name('entry.py'), json.load(sys.stdin)),
                              (entry, [('.html', b'"job"'.hex()), ('.html', b'"memory"'.hex())])]:
        with spawn_decoder(base, program, (site,), name) as child:
            handle = win32api.OpenProcess(win32con.PROCESS_QUERY_LIMITED_INFORMATION, False, child.pid)
            try:
                assert win32job.IsProcessInJob(handle, host)
            finally:
                handle.Close()
            frames.receive(child.stdout, frames.READY, 0)
            for number, (suffix, data) in enumerate(requests, 1):
                frames.send(child.stdin, suffix.encode(), number, bytes.fromhex(data))
                body = frames.receive(child.stdout, frames.RESULT, number)
                print(body.hex(), flush=True)
    print('reaped', flush=True)


def main():
    mode, name, base, entry, site, marker = sys.argv[1:]
    marker = Path(marker)
    if mode == 'nested':
        nested(name, Path(base), Path(entry), Path(site))
        return
    stage = None
    children = []

    def observe(event, args):
        if event != 'daecore.decoder.spawn':
            return
        step, pid = args
        if step == mode:
            wait_for_parent(pid, marker)
        if step == stage:
            if pid:
                children.append(win32api.OpenProcess(win32con.SYNCHRONIZE, False, pid))
            raise RuntimeError('injected launch failure at ' + step)

    sys.addaudithook(observe)

    def launch():
        return spawn_decoder(Path(base), Path(entry), (Path(site),), name)

    if mode == 'failures':
        # Warm the imported modules and system calls before counting open handles.
        with launch() as decoder:
            frames.receive(decoder.stdout, frames.READY, 0)
        current = psutil.Process()
        for stage in STAGES:
            before = current.num_handles()
            try:
                with launch():
                    raise AssertionError(f'launch passed the refused stage {stage}')
            except RuntimeError as error:
                assert str(error) == 'injected launch failure at ' + stage
            for child in children:
                assert win32event.WaitForSingleObject(child, 0) == win32event.WAIT_OBJECT_0, stage
                child.Close()
            children.clear()
            assert current.num_handles() == before, stage
        print(json.dumps(STAGES))
        return

    with launch() as child:
        frames.receive(child.stdout, frames.READY, 0)
        frames.send(child.stdin, b'.html', 1, b'"decoding"')
        frames.receive(child.stdout, b'entered', 1)
        wait_for_parent(child.pid, marker)


if __name__ == '__main__':
    main()
