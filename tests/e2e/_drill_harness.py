"""Shared plumbing for the crash and fault drills.

Every drill suite works the same way: build a DAECORE-free environment, run a
driver script in a child interpreter, and read the wreckage back from a fresh
process. Three suites had three copies of the reporting helpers, and two of
them expressed the control-root redirect differently — a difference with no
meaning that a reader had to check anyway.

`describe` and `assert_crashed` are shared by all three. `drill_env` and
`run_driver` are used by the two suites whose children are configured alike;
the index-generation suite keeps its own builder because its children need a
session-shared model root and the at-rest key opt-in, which these do not.

Nothing here knows what any drill asserts. It only launches children and turns
their exits into readable failures.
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


def control_root(home: Path) -> Path:
    """The lifecycle control root that belongs to one drill home.

    A sibling, never a child: lifecycle-lock validation refuses control state
    inside the data home it guards.
    """
    return home.parent / 'control'


def drill_env(home: Path, *, crash_at: str | None = None, starts_service: bool = False) -> dict[str, str]:
    """A child environment that cannot reach the operator's installation.

    Only the explicit test lease is forwarded. Other `DAECORE_*` values
    are dropped rather than overridden: one inherited
    from the developer's shell would silently change what the drill exercises,
    and could point a child at a real installation. The control plane lives
    outside `DAECORE_HOME` by design, so it needs its own redirect or a drill
    would write user-wide state.

    ``starts_service`` is for a drill that starts a real service in a new home and is not
    about key custody. A service refuses to provision without a key provider. Windows has
    its user key store on every machine, but a Linux or macOS machine with no desktop
    session has none, so there the drill authorizes the machine-derived key, as an admitted
    test may.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith('DAECORE_')}
    env['DAECORE_TEST_LAUNCH'] = os.environ['DAECORE_TEST_LAUNCH']
    env['PYTHONPATH'] = os.pathsep.join(
        value for value in (SRC, env.get('PYTHONPATH')) if value
    )
    env['DAECORE_HOME'] = str(home)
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
    return subprocess.run(
        [sys.executable, '-c', PROCESS_START + driver, str(home), *argv],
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
