"""Fake native work through real CPU and worker dispatch boundaries."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path

from test_locked_session import LockedSession

from daecore.inference.execution import inference_request
from daecore.inference.sessions import model_worker as worker
from daecore.inference.sessions import worker_process


def publish(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value))
    pending.replace(path)


class NativeWork:
    def __init__(self, provider):
        self.provider = provider

    def get_providers(self):
        return [self.provider]

    def run(self, _outputs, feeds, **_kwargs):
        entered, release, finished = (Path(feeds[key]) for key in ('entered', 'release', 'finished'))
        publish(entered, {'pid': os.getpid(), 'at': time.perf_counter_ns()})
        deadline = time.monotonic() + 20
        while not release.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError('test did not release its native work')
            time.sleep(.002)
        finished.write_text(str(time.perf_counter_ns()))
        return []


def native_worker(connection):
    session = LockedSession(NativeWork('WebGpuExecutionProvider'))

    def handle(message, *, sessions):
        return session.run(None, message['feeds'])

    worker_process.handle_request = handle
    worker_process.serve(connection)


def multiplex(client, root, label):
    errors = []

    def call(suffix, interactive):
        try:
            context = inference_request(deadline=None) if interactive else nullcontext()
            with context as budget:
                if budget is not None:
                    budget.wait_remaining = 15.
                feeds = {key: str(root / f'{label}-{suffix}.{key}') for key in ('entered', 'release', 'finished')}
                client.request('run_session', {'feeds': feeds}, timeout_sec=15., start=True)
        except BaseException as exc:  # noqa: BLE001 - propagate the thread failure to the test process
            errors.append(exc)

    background = threading.Thread(target=call, args=('background', False))
    background.start()
    until = time.monotonic() + 15
    while not (root / f'{label}.interactive').exists():
        if time.monotonic() >= until:
            raise TimeoutError('foreground test call was never requested')
        time.sleep(.002)
    call('interactive', True)
    background.join(15)
    assert not background.is_alive()
    if errors:
        raise errors[0]


def main():
    mode, label, root_text, priority = sys.argv[1:5]
    root = Path(root_text)
    publish(root / f'{label}.owner', {'pid': os.getpid()})
    feeds = {key: str(root / f'{label}.{key}') for key in ('entered', 'release', 'finished')}
    client = worker._WorkerClient(worker_main=native_worker, start_timeout_sec=10.)
    try:
        if mode == 'timeout':
            # Exercise a caller expiring during native work, independently of
            # how long Windows takes to start the interpreter under load.
            client._start_locked(deadline=time.perf_counter() + 10.)
        deadline = time.perf_counter() + 1.2 if mode == 'timeout' else None
        context = inference_request(deadline=deadline) if priority == 'interactive' else nullcontext()
        if mode == 'multiplex':
            multiplex(client, root, label)
            return
        with context as budget:
            if budget is not None and mode != 'timeout':
                budget.wait_remaining = 15.
            if mode == 'cpu':
                LockedSession(NativeWork('CPUExecutionProvider')).run(None, feeds)
            else:
                try:
                    client.request('run_session', {'feeds': feeds}, timeout_sec=15., start=True)
                except worker.AcceleratorError as exc:
                    if mode != 'timeout':
                        raise
                    (root / f'{label}.expired').write_text(exc.code)
                    # Keep the parent alive while its detached native owner finishes.
                    until = time.monotonic() + 15
                    while not Path(feeds['finished']).exists():
                        if time.monotonic() >= until:
                            raise TimeoutError('detached test work never finished') from exc
                        time.sleep(.002)
    finally:
        client.shutdown()


if __name__ == '__main__':
    from daecore.daemon import operation_hooks

    operation_hooks.install()
    main()
