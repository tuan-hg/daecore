"""The official MCP client gives up while the service starts, and connects again at once."""
from __future__ import annotations

import os
import time
from pathlib import Path

import anyio
import psutil
import pytest
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

from daecore.daemon.pidfile import read_pidfile
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
from tests.e2e._drill_harness import drill_env
from tests.relay._support import ROOT
from tests.relay.contract._process import service_command

# It reports its start, then goes on only once the test lets it.
_HELD_SERVICE = '''
import os, runpy, sys, time
from pathlib import Path
held = Path(__file__).parent
(held / f'started-{os.getpid()}').touch()
deadline = time.monotonic() + 120
while not (held / 'go').exists():
    if time.monotonic() >= deadline:
        sys.exit('the test never let this service go on')
    time.sleep(.05)
sys.argv[0] = os.environ['HELD_SERVICE']
runpy.run_path(sys.argv[0], run_name='__main__')
'''


class HeldService:
    """A service that records each of its starts and holds it."""

    program = _HELD_SERVICE

    def __init__(self, folder: Path):
        self.folder = folder
        script = folder / 'held.py'
        self.command = service_command(folder, script)
        script.write_text(self.program, encoding='utf-8')

    def starts(self) -> list[int]:
        return [int(path.name.removeprefix('started-')) for path in self.folder.glob('started-*')]

    def go_on(self):
        (self.folder / 'go').touch()

    def stop(self):
        for pid in self.starts():
            try:
                process = psutil.Process(pid)
                if str(self.folder) in ' '.join(process.cmdline()):
                    process.kill()
                    process.wait(timeout=10)
            except psutil.NoSuchProcess:
                pass


def _installation(relay, service, *, site=None):
    """A home with no running service, and the environment an agent app gives the relay."""
    env = drill_env(relay.home, starts_service=True)
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + (str(site) if site else env['PYTHONPATH'])
    # Hide the developer's own Daecore. Inside a Windows job the start still needs PowerShell.
    env['PATH'] = (str(Path(os.environ['SystemRoot']) / 'System32' / 'WindowsPowerShell' / 'v1.0')
                   if os.name == 'nt' else str(relay.home))
    env.update(DAECORE_CLI=str(service.command), HELD_SERVICE=str(Path(__file__).with_name('_service.py')))
    (relay.home / 'memory').mkdir()
    (relay.home / 'daecore.toml').write_text('schema_version = 2\n', encoding='utf-8')
    return env


async def _tools(server, log):
    async with Client(stdio_client(server, errlog=log)) as client:
        return sorted(tool.name for tool in (await client.list_tools()).tools)


async def _give_up_once(reached, server, log):
    """Connect, and close the connection as a client does whose time limit is over."""
    async with anyio.create_task_group() as connection:
        connection.start_soon(_tools, server, log)
        while not reached():
            await anyio.sleep(.05)
        connection.cancel_scope.cancel()


@pytest.mark.e2e
def test_a_client_that_gives_up_and_reconnects_joins_the_running_start(relay, tmp_path, pytestconfig, reference_command):
    site = Path(reference_command[0]).parents[2] if pytestconfig.getoption('--relay-wheel') else None
    service = HeldService(tmp_path / 'bin')
    server = StdioServerParameters(command=relay.command[0], args=relay.command[1:], cwd=relay.workspace,
                                   env=_installation(relay, service, site=site))

    async def scenario(log):
        with anyio.fail_after(60):
            await _give_up_once(service.starts, server, log)
        retry_ends = time.monotonic() + 5
        with anyio.fail_after(60):
            await _give_up_once(lambda: len(service.starts()) > 1 or time.monotonic() >= retry_ends, server, log)
        service.go_on()
        with anyio.fail_after(90):
            return await _tools(server, log)

    try:
        with (relay.home / 'relay.stderr').open('w+', encoding='utf-8') as log:
            assert anyio.run(scenario, log) == sorted(PUBLIC_MCP_TOOL_NAMES)
        [started] = service.starts()
        assert read_pidfile(relay.home / 'daemon.pid').fields['pid'] == started
    except BaseException:
        for name in ('relay.stderr', 'daemon-boot.log'):
            path = relay.home / name
            print(f'--- {name} ---\n' + (path.read_text(encoding='utf-8', errors='replace') if path.exists() else '(missing)'))
        raise
    finally:
        service.go_on()
        service.stop()
