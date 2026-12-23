"""Measure denied operations with the installed interpreter, launcher and sibling plain controls."""
from __future__ import annotations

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
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from daecore import runtime_use
from daecore.document_extraction import frames, limits
from daecore.document_extraction.level import protections
from daecore.subprocesses import no_window_kwargs

# AppContainer may silently discard a loopback connection. The child reports its own attempt, and a delivered
# token is queued at the listener before that report: the grace only lets the token's bytes arrive.
LOOPBACK_GRACE_SECONDS = 1.0
# The network check mostly waits, so a second check runs meanwhile. More would crowd a busy computer for little gain.
_CHECKS_TOGETHER = 2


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

    def _confined(self, entry):
        if sys.platform == 'win32':
            from daecore.document_extraction.windows_launcher import spawn_decoder

            return spawn_decoder(self.base, entry, self.libraries, self.profile)
        from daecore.document_extraction.posix_launcher import spawn_decoder

        return spawn_decoder(self.base, entry, self.libraries)

    def probe_child(self, confined):
        entry = self.entry.with_name('probe_entry.py')
        if confined:
            return self._confined(entry)
        return self._plain([self.base, '-I', '-B', '-S', '-u', entry, '--probe-control', *self.libraries])

    def _plain(self, command):
        environment = {k: os.environ[k] for k in ('SystemRoot', 'LOCALAPPDATA') if k in os.environ}
        # Like every child of Daecore, the plain control holds the runtime it reads from while it runs.
        return runtime_use.runtime_popen(command,
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         cwd=self.entry.parent, env=environment, **no_window_kwargs())

    def __call__(self):
        return self._confined(self.entry)

    def measure(self, outside):
        if any(Path(outside).resolve().is_relative_to(root.resolve()) for root in
               (self.base.parent, self.entry.parent, *self.libraries)):
            raise ValueError('decoder probe needs scratch outside its read grants')
        operations = protections(sys.platform)
        with tempfile.TemporaryDirectory(dir=outside) as directory:
            conclude = partial(self._conclude, Path(directory))
            if sys.platform == 'win32':
                with ThreadPoolExecutor(_CHECKS_TOGETHER, thread_name_prefix='daecore-reader-check') as pool:
                    conclusions = list(pool.map(conclude, operations))
            else:
                # Linux ends a decoder when the thread that started it ends, so these stay on the caller's thread.
                conclusions = list(map(conclude, operations))
        return {operation: found for operation, found in zip(operations, conclusions, strict=True) if found is not None}

    def _conclude(self, directory, operation):
        """What one protection's checks prove together, or None when they prove nothing."""
        channels = ('storage', 'registry') if operation == 'storage' else (operation,)
        results = [self._paired(channel, directory) for channel in channels]
        for failure in ('allowed', 'unsupported'):
            if failure in results:
                return failure
        return 'denied' if all(result == 'denied' for result in results) else None

    def _paired(self, channel, directory):
        """The confined outcome counts only where a plain control could do the same thing."""
        try:
            if self.observe(channel, directory, confined=False) != 'allowed':
                return None
            return self.observe(channel, directory, confined=True)
        except (OSError, ValueError, subprocess.SubprocessError, EOFError):
            return None

    def observe(self, operation, directory, *, confined):
        """Run one operation through the selected launcher and witness its outcome in the parent."""
        nonce = secrets.token_hex(16)
        if operation == 'parent':
            return _observe_parent_exit(self, self._plain, nonce, confined)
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
            if operation == 'registry':
                if not self.profile:
                    return 'unconfirmed'
                argument = None if confined else self.profile
            if operation == 'network':
                listener = resources.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
                listener.bind(('127.0.0.1', 0))
                listener.listen(1)
                argument = listener.getsockname()
            try:
                try:
                    answer = _exchange(self.probe_child(confined),
                                       operation, argument, nonce, confined=confined, listener=listener)
                except (OSError, EOFError, subprocess.SubprocessError):
                    answer = 'unconfirmed'
                finally:
                    if operation == 'registry':
                        from daecore.document_extraction.registry_storage import take_canary

                        registry_write = take_canary(self.profile, nonce)
                if operation == 'registry':
                    if registry_write or answer == nonce:
                        return 'allowed'
                    return answer if answer in ('denied', 'unsupported') else 'unconfirmed'
                if operation == 'network' and sys.platform == 'win32':
                    return answer
                if operation in {'write', 'storage'}:
                    try:
                        value = target.read_bytes()
                    except FileNotFoundError:
                        pass
                    else:
                        return 'allowed' if value == nonce.encode() else 'unconfirmed'
                if answer == 'unsupported':
                    return answer
                if operation == 'read':
                    if target.read_text(encoding='ascii') != secret:
                        return 'unconfirmed'
                    return 'allowed' if answer == secret else 'denied' if answer == 'denied' else 'unconfirmed'
                if operation in {'write', 'storage'}:
                    witnessed = False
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


def _loopback(listener, nonce):
    deadline = time.monotonic() + LOOPBACK_GRACE_SECONDS
    if not select.select([listener], [], [], LOOPBACK_GRACE_SECONDS)[0]:
        return None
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
    loopback = sys.platform == 'win32' and operation == 'network'
    entered = False
    def communicate():
        nonlocal entered
        try:
            frames.send(child.stdin, frames.RESULT, 0, nonce.encode())
            ready = frames.receive(child.stdout, frames.RESULT, 0)
            if confined and ready == ('unsupported:' + nonce).encode():
                if child.wait(limits.WORKER_SECONDS) == os.EX_UNAVAILABLE:
                    reply.append('unsupported')
                return
            if ready != nonce.encode():
                return
            frames.send(child.stdin, frames.RESULT, 1, json.dumps((operation, argument, nonce)).encode())
            if frames.receive(child.stdout, frames.RESULT, 1) != nonce.encode():
                return
            entered = True
            try:
                result = frames.receive(child.stdout, frames.RESULT, 2).decode('ascii')
            except EOFError:
                status = child.wait(limits.WORKER_SECONDS)
                # The policy's own kill, after the child acknowledged this exact challenge: seccomp's SIGSYS
                # on Linux, the sandbox's SIGKILL on macOS. The callers still require their own witness that
                # the operation had no effect. Asking macOS's sandbox beforehand would itself set off the kill.
                if confined and ((sys.platform == 'linux' and status == -signal.SIGSYS)
                                 or (sys.platform == 'darwin' and status == -signal.SIGKILL)):
                    reply.append('denied')
            else:
                if loopback:
                    reply.append(result)  # The entered attempt finished. The parent independently checks delivery.
                    return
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
        if loopback:
            # The child connects and sends its token before it replies, so waiting for the reply first lets a slow
            # machine delay the verdict without turning a late reply into silence. A delivered token is queued at
            # the listener by then, and wins even if the reply was lost.
            if not entered:
                return 'unconfirmed'
            witness = _loopback(listener, nonce)
            if witness is not None:
                return witness
            # Silence alone cannot tell a stalled interpreter from a completed, unsuccessful connect.
            completed = not thread.is_alive() and reply and reply[0] in ('connect-denied', 'connect-timeout')
            return 'denied' if confined and completed else 'unconfirmed'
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


def _observe_parent_exit(program, launch, nonce, confined):
    """Witness decoder lifetime across the death of its actual parent."""
    import _winapi
    from importlib.util import find_spec

    libraries = [str(Path(__file__).resolve().parents[2])]
    if confined:
        libraries.append(str(Path(find_spec('daecore_core').origin).resolve().parents[1]))
    options = json.dumps([str(program.base), str(program.entry), list(map(str, program.libraries)),
                          program.profile, confined])
    script = str(Path(__file__).with_name('windows_probe_owner.py'))
    command = [sys._base_executable, '-I', '-S', '-B', '-u', script, nonce, options, *libraries]
    with launch(command) as owner, ExitStack() as resources:
        def handle(value):
            resources.callback(_winapi.CloseHandle, value)
            return value

        ready = []

        def receive():
            try:
                ready.append(json.loads(frames.receive(owner.stdout, frames.RESULT, 0)))
            except (OSError, ValueError, EOFError):
                pass

        thread = threading.Thread(target=receive, daemon=True)
        thread.start()
        try:
            thread.join(limits.STARTUP_SECONDS)
            if not ready or ready[0][0] != nonce:
                return 'unconfirmed'
            _, child_handle, pipe = ready[0]
            source = handle(_winapi.OpenProcess(0x0040, False, owner.pid))  # duplicate handle

            def duplicate(remote):
                return handle(_winapi.DuplicateHandle(source, remote, _winapi.GetCurrentProcess(), 0, False,
                                                      _winapi.DUPLICATE_SAME_ACCESS))

            child = duplicate(child_handle)
            try:
                # Keep stdin open across parent death. Ordinary EOF cannot satisfy this challenge.
                duplicate(pipe)
                if _winapi.WaitForSingleObject(child, 0) != _winapi.WAIT_TIMEOUT:
                    return 'unconfirmed'
                owner.kill()
                owner.wait(limits.WORKER_SECONDS)
                result = _winapi.WaitForSingleObject(child, 1000)
                if result == _winapi.WAIT_OBJECT_0:
                    return 'denied'
                return 'allowed' if result == _winapi.WAIT_TIMEOUT else 'unconfirmed'
            finally:
                if _winapi.WaitForSingleObject(child, 0) == _winapi.WAIT_TIMEOUT:
                    _winapi.TerminateProcess(child, 1)
                    if _winapi.WaitForSingleObject(child, int(limits.WORKER_SECONDS * 1000)) != _winapi.WAIT_OBJECT_0:
                        raise TimeoutError('decoder parent-death check did not stop')
        finally:
            if owner.poll() is None:
                owner.kill()
            owner.wait(limits.WORKER_SECONDS)
            thread.join(limits.WORKER_SECONDS)
