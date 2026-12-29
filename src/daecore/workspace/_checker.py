"""Keep blocking pipe reads and writes off the folder monitor thread."""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path

from daecore import runtime_use
from daecore.subprocesses import kill_child, no_window_kwargs
from daecore.workspace import _checker_wire


def command():
    from daecore import relay_payload

    package = Path(__file__).absolute().parent.parent
    program = relay_payload.file_checker(package)
    if program is not None:
        return [str(program)]
    root = package.parent.parent
    if package.parent.name != 'src' or not (root / 'pyproject.toml').is_file():
        raise RuntimeError('missing bundled file checker')
    crate = root / 'filesystem'
    program = crate / 'target' / 'release' / relay_payload.CHECKER
    if not (crate / 'Cargo.toml').is_file() or not program.is_file() or program.is_symlink():
        raise FileNotFoundError(
            'Build the Rust file checker in filesystem/ with cargo build --release --locked --target-dir target'
        )
    return [str(program)]


class Native:
    """Own one Rust worker and its private pipes."""

    def __init__(self, argv, *, folder):
        self.folder = folder
        env = {'SYSTEMROOT': os.environ['SYSTEMROOT']} if os.name == 'nt' else {}
        # The worker lives under site-packages, outside the launcher's bin directory.
        runtime = Path(sys.prefix)
        roots = (runtime,) if runtime_use.is_managed_runtime_location(runtime) else ()
        self.child = runtime_use.runtime_popen(
            argv, runtime_roots=roots, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            close_fds=True, env=env, **no_window_kwargs(),
        )
        self.pid = self.child.pid

    def is_alive(self):
        return self.child.poll() is None

    def terminate(self):
        kill_child(self.child)

    kill = terminate

    def join(self, timeout):
        try:
            self.child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass

    def close(self):
        # The thread owns the streams. Closing them here could wait on a blocked write.
        self.child.poll()

    def ready(self):
        _checker_wire.ready(self.child.stdout)

    def check(self, root, identity):
        return _checker_wire.check(self.child, root, identity, folder=self.folder)

    def disconnect(self):
        with suppress(OSError):
            self.child.stdin.close()
        self.child.stdout.close()


class Mailbox:
    """One outstanding exchange per worker. The scheduler alone sets deadlines."""

    def __init__(self, transport):
        self.requests = queue.SimpleQueue()
        self.replies = queue.SimpleQueue()
        self.thread = threading.Thread(target=self._run, args=(transport,), name='file-check-pipe', daemon=True)
        self.thread.start()

    def _run(self, transport):
        try:
            transport.ready()
            self.replies.put((time.monotonic(), None))
            while (request := self.requests.get()) is not None:
                response = transport.check(*request)
                self.replies.put((time.monotonic(), response))
        except Exception as exc:  # noqa: BLE001 - transport failures must retire the worker
            self.replies.put((time.monotonic(), OSError(str(exc)[:512] or 'filesystem helper closed its pipe')))
        finally:
            transport.disconnect()

    def send(self, request):
        self.requests.put(request)

    def poll(self):
        return not self.replies.empty()

    def recv(self, deadline):
        received, message = self.replies.get_nowait()
        if received > deadline:
            raise TimeoutError('filesystem probe timed out')
        if isinstance(message, OSError):
            raise message
        return message

    def close(self):
        self.requests.put(None)

    def stopped(self, deadline):
        # Even a reaped child can leave its pipe thread holding the process handle.
        self.thread.join(timeout=max(0.0, deadline - time.monotonic()))
        return not self.thread.is_alive()
