"""Keep an installed relay connected for the lifetime of a host session.

A host keeps its relay for as long as its session lasts, so an update meets a relay running the older
release's code from memory. Nothing relies on the host restarting it, so that relay has to reach the newer
daemon, and start one when none is running.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
from contextlib import closing, contextmanager

from installation_verifier import runner

_INITIALIZE = {
    'protocolVersion': '2025-06-18', 'capabilities': {},
    'clientInfo': {'name': 'installation-verifier', 'version': '1'},
}


class RelaySession:
    """One relay process, spoken to over stdio as a host does."""

    def __init__(self, process: subprocess.Popen):
        self._process = process
        self._lines: queue.SimpleQueue = queue.SimpleQueue()
        self._next_id = 0
        threading.Thread(target=self._read, name='relay-session-reader', daemon=True).start()

    @property
    def pid(self) -> int:
        return self._process.pid

    def _read(self) -> None:
        for line in self._process.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _send(self, frame: dict) -> None:
        self._process.stdin.write(json.dumps(frame) + '\n')
        self._process.stdin.flush()

    def _request(self, method: str, params: dict, *, timeout: float) -> dict | None:
        self._next_id += 1
        self._send({'jsonrpc': '2.0', 'id': self._next_id, 'method': method, 'params': params})
        while True:
            try:
                line = self._lines.get(timeout=timeout)
            except queue.Empty:
                return None
            if line is None:
                return None
            try:
                reply = json.loads(line)
            except ValueError:
                continue
            if isinstance(reply, dict) and reply.get('id') == self._next_id:
                return reply

    def initialize(self, *, timeout: float) -> bool:
        reply = self._request('initialize', _INITIALIZE, timeout=timeout)
        if reply is None or 'result' not in reply:
            return False
        self._send({'jsonrpc': '2.0', 'method': 'notifications/initialized'})
        return True

    def answers(self, *, timeout: float) -> bool:
        """Whether one tool call comes back as a result, with no retry a host would not make."""
        reply = self._request('tools/call', {'name': 'health', 'arguments': {}}, timeout=timeout)
        return bool(reply and isinstance(reply.get('result'), dict) and not reply['result'].get('isError'))

    def close(self) -> None:
        self._process.stdin.close()
        try:
            self._process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=15)


def open_relay(server: tuple[str, ...], environment: dict[str, str], *, cwd, timeout: float) -> RelaySession | None:
    """Start the command a host is configured with and finish its handshake."""
    process = subprocess.Popen(
        list(server), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        encoding='utf-8', cwd=cwd, env=environment,
        **({'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}),
    )
    session = RelaySession(process)
    if session.initialize(timeout=timeout):
        return session
    session.close()
    return None


@contextmanager
def connected_host(drive: runner.Runner):
    """Hold demand through the installed host command, yielding a reason if it cannot answer."""
    from installation_verifier import host_wiring

    host = host_wiring.host_mcp_command(drive)
    if host is None:
        yield 'the installed host registration is missing or invalid'
        return
    server, environment = host
    relay = open_relay(
        server, drive.child_environment(environment=environment),
        cwd=drive.box.workspace, timeout=runner.PROBE_TIMEOUT_SEC,
    )
    if relay is None:
        yield 'the host connection did not initialize'
        return
    with closing(relay):
        yield None if relay.answers(timeout=runner.PROBE_TIMEOUT_SEC) else 'the daemon did not answer the host'


__all__ = ['RelaySession', 'connected_host', 'open_relay']
