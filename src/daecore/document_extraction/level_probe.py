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
        if operation == 'read':
            return self._observe_read(target, nonce, confined)
        if operation == 'write':
            return self._observe_write(operation, target, nonce, confined)
        if operation == 'storage':
            return self._observe_storage(nonce, confined)
        if operation == 'registry':
            return self._observe_registry(nonce, confined)
        if operation == 'network':
            return self._observe_network(nonce, confined)
        return _verdict(self._ask(operation, str(target), nonce, confined), nonce, witnessed=True)

    def _ask(self, operation, argument, nonce, confined, listener=None):
        """What the child reports about its own attempt."""
        try:
            return _exchange(self.probe_child(confined), _Challenge(operation, argument, nonce, confined), listener)
        except (OSError, EOFError, subprocess.SubprocessError):
            return 'unconfirmed'

    def _observe_read(self, target, nonce, confined):
        secret = secrets.token_hex(16)
        target.write_text(secret, encoding='ascii')
        answer = self._ask('read', str(target), nonce, confined)
        if answer == 'unsupported':
            return answer
        if target.read_text(encoding='ascii') != secret:
            return 'unconfirmed'
        return _verdict(answer, secret, witnessed=True)

    def _observe_write(self, operation, target, nonce, confined):
        answer = self._ask(operation, str(target), nonce, confined)
        try:
            value = target.read_bytes()
        except FileNotFoundError:
            return _verdict(answer, nonce, witnessed=False)
        # The file's bytes alone prove the write, whatever the child reported.
        return 'allowed' if value == nonce.encode() else 'unconfirmed'

    def _observe_storage(self, nonce, confined):
        if self.storage is None:
            return 'unconfirmed'
        target = self.storage / nonce
        try:
            return self._observe_write('storage', target, nonce, confined)
        finally:
            if target.exists() and target.read_bytes() == nonce.encode():
                target.unlink()

    def _observe_registry(self, nonce, confined):
        if not self.profile:
            return 'unconfirmed'
        from daecore.document_extraction.registry_storage import take_canary

        try:
            answer = self._ask('registry', None if confined else self.profile, nonce, confined)
        finally:
            written = take_canary(self.profile, nonce)
        return 'allowed' if written else _verdict(answer, nonce, witnessed=True)

    def _observe_network(self, nonce, confined):
        # A fresh listener and nonce prevent a previous control's connection from standing in for this one.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(('127.0.0.1', 0))
            listener.listen(1)
            answer = self._ask('network', listener.getsockname(), nonce, confined, listener)
            if sys.platform == 'win32' or answer == 'unsupported':
                return answer
            delivered = bool(select.select([listener], [], [], 0)[0])
            if delivered and not _received(listener, nonce):
                return 'unconfirmed'
            if delivered and answer == 'denied':
                return 'unconfirmed'
            return _verdict(answer, nonce, witnessed=delivered)


def _verdict(answer, proof, *, witnessed):
    """What a report proves. ``proof`` is what only a completed attempt can report, and it needs its witness."""
    if answer in ('denied', 'unsupported'):
        return answer
    return 'allowed' if answer == proof and witnessed else 'unconfirmed'


def _received(listener, nonce):
    with listener.accept()[0] as connection:
        connection.settimeout(limits.WORKER_SECONDS)
        with connection.makefile('rb') as data:
            return data.read(len(nonce) + 1) == nonce.encode()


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


@dataclass(frozen=True)
class _Challenge:
    operation: str
    argument: object
    nonce: str
    confined: bool

    @property
    def loopback(self):
        return sys.platform == 'win32' and self.operation == 'network'


class _Conversation:
    """One challenge put to one child. It runs on its own thread, so a stalled child cannot hold the parent."""

    def __init__(self, child, challenge):
        self.child = child
        self.challenge = challenge
        self.entered = False
        self.reply = None

    def run(self):
        try:
            self._converse()
        except (OSError, ValueError, AttributeError, EOFError, subprocess.SubprocessError):
            pass

    def _converse(self):
        challenge = self.challenge
        if not self._greeted():
            return
        request = json.dumps((challenge.operation, challenge.argument, challenge.nonce)).encode()
        frames.send(self.child.stdin, frames.RESULT, 1, request)
        if frames.receive(self.child.stdout, frames.RESULT, 1) != challenge.nonce.encode():
            return
        self.entered = True
        try:
            result = frames.receive(self.child.stdout, frames.RESULT, 2).decode('ascii')
        except EOFError:
            if self._killed_by_policy(self.child.wait(limits.WORKER_SECONDS)):
                self.reply = 'denied'
        else:
            self._take(result)

    def _greeted(self):
        nonce = self.challenge.nonce
        frames.send(self.child.stdin, frames.RESULT, 0, nonce.encode())
        ready = frames.receive(self.child.stdout, frames.RESULT, 0)
        if self.challenge.confined and ready == ('unsupported:' + nonce).encode():
            if self.child.wait(limits.WORKER_SECONDS) == os.EX_UNAVAILABLE:
                self.reply = 'unsupported'
            return False
        return ready == nonce.encode()

    def _killed_by_policy(self, status):
        """Whether the policy itself killed the child, after the child acknowledged this exact challenge.

        That is seccomp's SIGSYS on Linux and the sandbox's SIGKILL on macOS. The callers still require their own
        witness that the operation had no effect. Asking macOS's sandbox beforehand would itself set off the kill.
        """
        if not self.challenge.confined or sys.platform not in ('linux', 'darwin'):
            return False
        return status == -(signal.SIGSYS if sys.platform == 'linux' else signal.SIGKILL)

    def _take(self, result):
        challenge = self.challenge
        if challenge.loopback:
            self.reply = result  # The entered attempt finished. The parent independently checks delivery.
            return
        status = self.child.wait(limits.WORKER_SECONDS)
        if os.name == 'posix' and challenge.operation == 'process' and result == 'forked:' + challenge.nonce:
            if status == 0 or challenge.confined:
                self.reply = challenge.nonce
        elif status == 0:
            self.reply = result


def _loopback_verdict(conversation, finished, listener):
    """Judge a loopback attempt, whose connection Windows may discard in silence.

    The child connects and sends its token before it replies, so waiting for the reply first lets a slow machine
    delay the verdict without turning a late reply into silence. A delivered token is queued at the listener by
    then, and wins even if the reply was lost.
    """
    if not conversation.entered:
        return 'unconfirmed'
    witness = _loopback(listener, conversation.challenge.nonce)
    if witness is not None:
        return witness
    # Silence alone cannot tell a stalled interpreter from a completed, unsuccessful connect.
    completed = finished() and conversation.reply in ('connect-denied', 'connect-timeout')
    return 'denied' if conversation.challenge.confined and completed else 'unconfirmed'


def _end(child):
    if hasattr(child, 'close'):
        child.close()
        return
    if child.poll() is None:
        child.kill()
    child.wait(timeout=limits.WORKER_SECONDS)
    child.stdin.close()
    child.stdout.close()


def _exchange(child, challenge, listener):
    conversation = _Conversation(child, challenge)
    thread = threading.Thread(target=conversation.run, daemon=True)

    def finished():
        return not thread.is_alive()

    try:
        thread.start()
        thread.join(limits.STARTUP_SECONDS + limits.WORKER_SECONDS)
        if challenge.loopback:
            return _loopback_verdict(conversation, finished, listener)
        return conversation.reply if finished() and conversation.reply is not None else 'unconfirmed'
    finally:
        _end(child)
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
