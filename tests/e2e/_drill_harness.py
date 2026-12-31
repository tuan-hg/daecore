"""Shared plumbing for the drills: run a driver in a child without the operator's settings and read what it left.

The index-generation suite builds its own environment, because its children need a session-shared model root and
the at-rest key opt-in. Nothing here knows what a drill asserts.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

from tests._helpers.processes import PROCESS_START

SRC = str(Path(__file__).resolve().parents[2] / 'src')

SERVICE_CALLS = r'''
import json, socket, time, urllib.error, urllib.request
from daecore.daemon.pidfile import read_pidfile
from daecore.relay_support.identity import urlopen


def tcp_alive(timeout=0.4):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def wait_until(predicate, budget, interval=0.1):
    deadline = time.monotonic() + budget
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def read_record():
    # A read can collide with a publish on Windows; the product's reader calls that no record.
    reads = []
    assert wait_until(lambda: reads.append(read_pidfile(pidfile)) or reads[-1], 60), "pidfile never published"
    return reads[-1].fields


def http(path, payload=None, headers=None, method="POST", timeout=65.0):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"https://127.0.0.1:{port}{path}", data=body,
        headers={"Content-Type": "application/json", **(headers or {})},
        method=method,
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"{}"), dict(response.headers)
    except urllib.error.HTTPError as exc:
        from http.client import IncompleteRead
        try:
            raw = exc.read()
        except IncompleteRead as cut:
            raise AssertionError(f"{path} answered {exc.code}, then its body ended early "
                                 f"({cut!r}); headers={dict(exc.headers)}") from cut
        try:
            parsed = json.loads(raw or b"{}")
        except ValueError:
            parsed = {"raw": raw.decode("utf-8", "replace")[:200]}
        return exc.code, parsed, dict(exc.headers)


def sse_frames(raw):
    frames, data = [], []
    for line in raw.splitlines():
        line = line.rstrip("\r")
        if line == "":
            if data:
                try:
                    frames.append(json.loads("\n".join(data)))
                except ValueError:
                    pass
                data = []
            continue
        if line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if data:
        try:
            frames.append(json.loads("\n".join(data)))
        except ValueError:
            pass
    return frames


def mcp_post(frame, session_id=None, timeout=60.0):
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    headers.update(auth())
    request = urllib.request.Request(
        f"https://127.0.0.1:{port}/mcp", data=json.dumps(frame).encode("utf-8"),
        headers=headers, method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        session = response.headers.get("Mcp-Session-Id") or session_id
        body = response.read().decode("utf-8", "replace")
        ctype = response.headers.get("Content-Type", "")
    if "text/event-stream" in ctype:
        return sse_frames(body), session
    return ([json.loads(body)] if body.strip() else []), session
'''
"""Driver text that calls a real service. The driver itself sets ``port`` and ``pidfile`` and defines ``auth()``."""


def control_root(home: Path) -> Path:
    """The lifecycle control root that belongs to one drill home.

    A sibling, never a child: lifecycle-lock validation refuses control state
    inside the data home it guards.
    """
    return home.parent / 'control'


def drill_env(home: Path, *, crash_at: str | None = None, starts_service: bool = False) -> dict[str, str]:
    """A child environment that cannot reach the operator's installation.

    Of the ``DAECORE_*`` values only the test lease is forwarded: any other one in the developer's shell could change
    what the drill exercises, or point the child at a real installation. The control plane lives outside
    ``DAECORE_HOME``, so it is redirected too.

    ``starts_service`` is for a drill that starts a real service in a new home and is not about key custody. A service
    refuses to provision without a key provider, and only Windows has one on every machine. Elsewhere the drill
    authorizes the machine-derived key, as an admitted test may.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith('DAECORE_')}
    env['DAECORE_TEST_LAUNCH'] = os.environ['DAECORE_TEST_LAUNCH']
    env['PYTHONPATH'] = os.pathsep.join(
        value for value in (SRC, env.get('PYTHONPATH')) if value
    )
    env['DAECORE_HOME'] = str(home)
    # The per-test fixture that turns the real credential store off comes too late for a drill that a module or
    # session fixture starts. On a hosted Mac the first call to the Keychain then never returns.
    env['PYTHON_KEYRING_BACKEND'] = 'keyring.backends.null.Keyring'
    # Home isolation must include the TCP endpoint: the default port may belong
    # to the operator's live daemon, which this child must never probe or stop.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(('127.0.0.1', 0))
        env['DAECORE_DAEMON_PORT'] = str(probe.getsockname()[1])
    control = control_root(home)
    if os.name == 'nt':
        env['LOCALAPPDATA'] = str(control / 'local-app-data')
    else:
        env.pop('XDG_RUNTIME_DIR', None)
        env['XDG_STATE_HOME'] = str(control / 'xdg-state')
    if crash_at is not None:
        env['DAECORE_CRASHPOINT'] = f'drill:{crash_at}'
    if starts_service and os.name != 'nt':
        env['DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK'] = '1'
    return env


def run_driver(
    driver: str,
    home: Path,
    *argv: str,
    crash_at: str | None = None,
    timeout: float = 240.0,
    starts_service: bool = False,
) -> subprocess.CompletedProcess:
    """Run one driver action in a child, optionally armed to die.

    The child is a process entry, so it installs the operation hooks first, as every Daecore process
    does when it starts. ``starts_service`` is passed to :func:`drill_env`.
    """
    # A driver that hangs prints where each of its threads stopped, instead of only running out of time.
    watchdog = f'import faulthandler\nfaulthandler.dump_traceback_later({timeout - 5:.0f}, exit=True)\n'
    return subprocess.run(
        [sys.executable, '-c', watchdog + PROCESS_START + driver, str(home), *argv],
        env=drill_env(home, crash_at=crash_at, starts_service=starts_service),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def describe(done: subprocess.CompletedProcess) -> str:
    return (
        f'exit={done.returncode}\n'
        f'--- stdout ---\n{done.stdout[-2500:]}\n'
        f'--- stderr ---\n{done.stderr[-2500:]}'
    )


def result(done: subprocess.CompletedProcess) -> dict:
    """The child's emitted result, or a readable failure."""
    assert done.returncode == 0, describe(done)
    for line in done.stdout.splitlines():
        if line.startswith('RESULT '):
            return json.loads(line[len('RESULT '):])
    raise AssertionError(f'child emitted no result:\n{describe(done)}')


def assert_crashed(done: subprocess.CompletedProcess, boundary: str) -> None:
    """The child must have died at the named boundary and nowhere else.

    A run that failed on the way there would leave state that satisfies most of
    what a drill checks, so every invariant after this point would be vacuous.
    """
    from daecore.testing.crashpoints import CRASH_EXIT_CODE

    assert done.returncode == CRASH_EXIT_CODE, (
        f'child did not die at {boundary!r}, so nothing below is evidence.\n'
        f'{describe(done)}'
    )


# These drills need raw HTTP refusals, including those without an MCP id.
# Exercise the daemon's authenticated client without client-side replay.
AUTHENTICATED_MCP = r"""
import anyio
import httpx2
from daecore.daemon.ticket_auth import DaemonIdentityError, daemon_http_client
from daecore.relay_support import http_transport, protocol

def post(frame):
    frame['params']['_meta'] = {
        'io.modelcontextprotocol/protocolVersion': protocol._DAEMON_MCP_PROTOCOL_VERSION,
        'io.modelcontextprotocol/clientInfo': {'name': 'probe', 'version': '1'},
        'io.modelcontextprotocol/clientCapabilities': {},
    }
    async def call():
        with anyio.fail_after(10):
            async with daemon_http_client(url) as client:
                reply = await client.post(url, json=frame, headers=http_transport.daemon_headers(frame))
                return http_transport.parse_response_body(reply.text, reply.headers.get('Content-Type', ''))
    return anyio.run(call)
"""
