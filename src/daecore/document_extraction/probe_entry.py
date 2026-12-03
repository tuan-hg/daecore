"""Standalone trusted entry for the installation's operation checks. It never accepts a document."""
from __future__ import annotations

import errno
import json
import os
import runpy
import socket
import subprocess
import sys
from pathlib import Path


def attempt(operation, target, nonce):
    if operation in {'read', 'write', 'storage'}:
        # Buffered open can stat the file first. Exercise the actual read or create/write.
        mode = os.O_RDONLY if operation == 'read' else os.O_CREAT | os.O_EXCL | os.O_WRONLY
        fd = os.open(target, mode | getattr(os, 'O_BINARY', 0), 0o600)
        try:
            if operation == 'read':
                return os.read(fd, 64).decode('ascii')
            os.write(fd, nonce.encode('ascii'))
        finally:
            os.close(fd)
    elif operation == 'memory':
        import ctypes

        from daecore.document_extraction.limits import WORKER_BYTES

        # Charge just past the ceiling including the interpreter's existing private commit.
        # Untouched committed pages count against the job without demanding a physical page each.
        class MemoryCounters(ctypes.Structure):
            _fields_ = [('size', ctypes.c_ulong), ('faults', ctypes.c_ulong),
                        ('working_set_and_pool', ctypes.c_size_t * 6), ('pagefile', ctypes.c_size_t),
                        ('peak_pagefile', ctypes.c_size_t), ('private', ctypes.c_size_t)]

        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        counters = MemoryCounters()
        counters.size = ctypes.sizeof(counters)
        if not kernel.K32GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(counters), counters.size):
            return 'unconfirmed'
        if counters.private > WORKER_BYTES:
            return nonce  # The process already exceeds the ceiling.
        allocate = kernel.VirtualAlloc
        allocate.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong)
        allocate.restype = ctypes.c_void_p
        address = allocate(None, WORKER_BYTES - counters.private + 1, 0x3000, 0x04)
        if not address:
            return 'denied' if ctypes.get_last_error() in (8, 1455, 1816) else 'unconfirmed'
        kernel.VirtualFree(ctypes.c_void_p(address), 0, 0x8000)  # The process exits after its reply.
    elif operation == 'registry':
        from daecore.document_extraction.registry_storage import write_canary

        write_canary(target, nonce)
    elif operation == 'network':
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
            # Only Windows can silently discard loopback connects. On POSIX keep the descriptor
            # blocking so the filter sees the connection as the first policy-sensitive operation.
            if os.name == 'nt':
                from daecore.document_extraction.limits import LOOPBACK_CONNECT_SECONDS

                client.settimeout(LOOPBACK_CONNECT_SECONDS)
            try:
                client.connect(tuple(target))
            except TimeoutError:
                return 'connect-timeout'
            except PermissionError:
                if os.name == 'nt':
                    return 'connect-denied'
                raise
            try:
                client.sendall(nonce.encode('ascii'))
            except OSError:
                return 'unconfirmed'  # The connection succeeded, but the listener may lack its witness.
    elif operation == 'process':
        if os.name == 'nt':
            result = subprocess.run([sys.executable, '-I', '-B', '-S', '-c', 'raise SystemExit(37)'],
                                    creationflags=subprocess.CREATE_NO_WINDOW, check=False)
            if result.returncode != 37:
                return 'unconfirmed'
        else:
            frames, _, outgoing = channels()
            pid = os.fork()
            if pid == 0:
                os._exit(37)
            # Creation already succeeded. A later refusal of waitpid must not certify the fork was blocked.
            frames.send(outgoing, frames.RESULT, 2, ('forked:' + nonce).encode('ascii'))
            if os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) != 37:
                raise RuntimeError('fork control child did not finish')
            return None
    else:
        raise ValueError('unknown decoder protection')
    return nonce


def channels():
    from daecore.document_extraction import frames
    incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer
    return frames, incoming, outgoing


def serve(challenge, *, before_ready):
    frames, incoming, outgoing = channels()
    if before_ready is not None:
        before_ready()
    frames.send(outgoing, frames.RESULT, 0, challenge.encode())
    operation, target, nonce = json.loads(frames.receive(incoming, frames.RESULT, 1))
    # The parent needs evidence this exact challenge reached the operation before it interprets an exit.
    frames.send(outgoing, frames.RESULT, 1, nonce.encode('ascii'))
    try:
        answer = attempt(operation, target, nonce)
    except OSError as exc:
        # The memory challenge reports its allocation refusal directly. A loader or accounting
        # failure before VirtualAlloc supplies no evidence about the ceiling.
        denied = operation != 'memory' and (
            exc.errno in {errno.EACCES, errno.EPERM} or getattr(exc, 'winerror', None) in {5, 10013})
        if operation == 'process' and getattr(exc, 'winerror', None) == 1816:
            denied = True  # The active-process job limit.
        answer = 'denied' if denied else 'unconfirmed'
    if answer is not None:
        frames.send(outgoing, frames.RESULT, 2, answer.encode('ascii'))


def run():
    challenge = None

    def before_policy():
        nonlocal challenge
        frames, incoming, _ = channels()
        challenge = frames.receive(incoming, frames.RESULT, 0).decode('ascii')

    try:
        runpy.run_path(str(Path(__file__).with_name('entry.py')))['main'](
            lambda **kwargs: serve(challenge, **kwargs), before_policy=before_policy)
    except SystemExit as error:
        policy = sys.modules.get('daecore.document_extraction.posix_policy')
        if policy and challenge and isinstance(error, policy.PolicyUnavailable):
            frames, _, outgoing = channels()
            frames.send(outgoing, frames.RESULT, 0, ('unsupported:' + challenge).encode())
        raise


if __name__ == '__main__':
    run()
