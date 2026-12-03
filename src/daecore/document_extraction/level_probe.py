"""Measure denied operations with the installed interpreter, launcher and sibling plain controls."""
from __future__ import annotations

import ctypes
import json
import os
import secrets
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from daecore import runtime_use
from daecore.document_extraction import frames, limits
from daecore.document_extraction.level import protections
from daecore.subprocesses import no_window_kwargs

# AppContainer may silently discard a loopback connection. Start the grace only after the matching entered frame.
LOOPBACK_GRACE_SECONDS = 3.0


@dataclass(frozen=True)
class ProbeProgram:
    base: Path
    entry: Path
    libraries: tuple[Path, ...]
    profile: str | None = None
    storage: Path | None = None
    enrollment: str | None = None

    @classmethod
    def for_posix_runtime(cls, store):
        from daecore.relay_support.runtime_selection import installed_package_root, venv_base_python

        package, base = installed_package_root(store.runtime), venv_base_python(store.runtime)
        if package is None or base is None:
            raise OSError('the enrolled interpreter or reader program is unavailable')
        return cls(base, package / 'document_extraction' / 'entry.py', (package.parent,), enrollment=store.key[1])

    def _start(self, entry, confined):
        if confined:
            if sys.platform == 'win32':
                from daecore.document_extraction.windows_launcher import spawn_decoder

                return spawn_decoder(self.base, entry, self.libraries, self.profile)
            from daecore.document_extraction.posix_launcher import spawn_decoder

            return spawn_decoder(self.base, entry, self.libraries)
        environment = {k: os.environ[k] for k in ('SystemRoot', 'LOCALAPPDATA') if k in os.environ}
        flags = ['--parent-job'] if sys.platform == 'win32' else []
        # Like every child of Daecore, the plain control holds the runtime it reads from while it runs.
        return runtime_use.runtime_popen([self.base, '-I', '-B', '-S', '-u', entry, *flags, *self.libraries],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         cwd=entry.parent, env=environment, **no_window_kwargs())

    def __call__(self):
        return self._start(self.entry, True)

    def measure(self, outside):
        if any(Path(outside).resolve().is_relative_to(root.resolve()) for root in
               (self.base.parent, self.entry.parent, *self.libraries)):
            raise ValueError('decoder probe needs scratch outside its read grants')
        with tempfile.TemporaryDirectory(dir=outside) as directory:
            evidence = {}
            for operation in protections(sys.platform):
                try:
                    control = self.observe(operation, Path(directory), confined=False)
                    if control == 'allowed':
                        evidence[operation] = self.observe(operation, Path(directory), confined=True)
                except (OSError, ValueError, subprocess.SubprocessError, EOFError):
                    # An unavailable control, timed-out child or incomplete transcript proves no level.
                    pass
            return evidence

    def observe(self, operation, directory, *, confined):
        """Run one operation through the selected launcher and witness its outcome in the parent."""
        nonce = secrets.token_hex(16)
        target = directory / nonce
        secret = secrets.token_hex(16)
        if operation == 'storage':
            if self.storage is None:
                return 'unconfirmed'
            target = self.storage / nonce
        if operation == 'read':
            target.write_text(secret, encoding='ascii')
        # A fresh listener and nonce prevent a previous control's connection from standing in for this one.
        with ExitStack() as resources:
            argument = str(target)
            listener = None
            if operation == 'network':
                listener = resources.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
                listener.bind(('127.0.0.1', 0))
                listener.listen(1)
                argument = listener.getsockname()
            try:
                answer = _exchange(self._start(self.entry.with_name('probe_entry.py'), confined),
                                   operation, argument, nonce, confined=confined, listener=listener)
                if operation == 'network' and sys.platform == 'win32':
                    return answer
                if answer == 'unsupported':
                    return answer
                if operation == 'read':
                    if target.read_text(encoding='ascii') != secret:
                        return 'unconfirmed'
                    return 'allowed' if answer == secret else 'denied' if answer == 'denied' else 'unconfirmed'
                if operation in {'write', 'storage'}:
                    witnessed = target.exists()
                    if witnessed and target.read_bytes() != nonce.encode():
                        return 'unconfirmed'
                elif operation == 'network':
                    witnessed = bool(select.select([listener], [], [], 0)[0])
                    if witnessed:
                        with listener.accept()[0] as connection:
                            connection.settimeout(limits.WORKER_SECONDS)
                            with connection.makefile('rb') as data:
                                if data.read(len(nonce) + 1) != nonce.encode():
                                    return 'unconfirmed'
                else:
                    witnessed = answer == nonce
                if answer == 'denied' and not witnessed:
                    return 'denied'
                return 'allowed' if answer == nonce and witnessed else 'unconfirmed'
            finally:
                if operation == 'storage' and target.exists() and target.read_bytes() == nonce.encode():
                    target.unlink()


def _seatbelt_denies(pid, operation, target):
    # Seatbelt's fatal denial and an unrelated kill have the same wait status. Require its live decision
    # for this process and operation too, before arming the attempt. The decision alone proves nothing.
    check = ctypes.CDLL('/usr/lib/libsandbox.1.dylib').sandbox_check
    check.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    check.restype = ctypes.c_int
    if operation in {'read', 'write'}:
        action = b'file-read-data' if operation == 'read' else b'file-write-create'
        return check(pid, action, 1, ctypes.c_char_p(os.fsencode(target))) == 1
    return check(pid, b'network-outbound' if operation == 'network' else b'process-fork', 0) == 1


def _loopback(listener, nonce, *, confined):
    deadline = time.monotonic() + LOOPBACK_GRACE_SECONDS
    if not select.select([listener], [], [], LOOPBACK_GRACE_SECONDS)[0]:
        return 'denied' if confined else 'unconfirmed'
    expected = nonce.encode('ascii')
    with listener.accept()[0] as connection:
        received = bytearray()
        while len(received) < len(expected):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return 'unconfirmed'
            connection.settimeout(remaining)
            part = connection.recv(len(expected) - len(received))
            if not part:
                return 'unconfirmed'
            received.extend(part)
    return 'allowed' if received == expected else 'unconfirmed'


def _exchange(child, operation, argument, nonce, *, confined, listener):
    reply = []
    def communicate():
        try:
            frames.send(child.stdin, frames.RESULT, 0, nonce.encode())
            ready = frames.receive(child.stdout, frames.RESULT, 0)
            if confined and ready == ('unsupported:' + nonce).encode():
                if child.wait(limits.WORKER_SECONDS) == os.EX_UNAVAILABLE:
                    reply.append('unsupported')
                return
            if ready != nonce.encode():
                return
            seatbelt = sys.platform == 'darwin' and confined and _seatbelt_denies(child.pid, operation, argument)
            frames.send(child.stdin, frames.RESULT, 1, json.dumps((operation, argument, nonce)).encode())
            if frames.receive(child.stdout, frames.RESULT, 1) != nonce.encode():
                return
            if operation == 'network' and sys.platform == 'win32':
                # A delivered token wins even if the child stalls before replying on its pipe.
                reply.append(_loopback(listener, nonce, confined=confined))
                return
            try:
                result = frames.receive(child.stdout, frames.RESULT, 2).decode('ascii')
            except EOFError:
                status = child.wait(limits.WORKER_SECONDS)
                if confined and ((sys.platform == 'linux' and status == -signal.SIGSYS)
                                 or (seatbelt and status == -signal.SIGKILL)):
                    reply.append('denied')
            else:
                status = child.wait(limits.WORKER_SECONDS)
                if os.name == 'posix' and operation == 'process' and result == 'forked:' + nonce:
                    if status == 0 or confined:
                        reply.append(nonce)
                elif status == 0:
                    reply.append(result)
        except (OSError, ValueError, AttributeError, EOFError, subprocess.SubprocessError):
            pass

    thread = threading.Thread(target=communicate, daemon=True)
    try:
        thread.start()
        thread.join(limits.STARTUP_SECONDS + limits.WORKER_SECONDS)
        return reply[0] if not thread.is_alive() and reply else 'unconfirmed'
    finally:
        if hasattr(child, 'close'):
            child.close()
        else:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=limits.WORKER_SECONDS)
            child.stdin.close()
            child.stdout.close()
        thread.join(limits.WORKER_SECONDS)
        if thread.is_alive():
            raise RuntimeError('decoder check did not stop')
