"""Real-MCP proof that health readiness metadata survives the wire."""
from __future__ import annotations

import os
import socket
import subprocess
import sys

import pytest


@pytest.mark.smoke
def test_health_publishes_its_packet_schema_while_carrying_metadata(tmp_path):
    home = tmp_path / 'schema-home'
    home.mkdir()
    (home / 'daecore.toml').write_text(
        'schema_version = 2\n'
        '[index]\n'
        f"path = '{str(tmp_path / 'schema-index.db').replace(os.sep, '/')}'\n",
        encoding='utf-8',
    )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]

    probe = f"""
import anyio
import json
import os
import signal
from pathlib import Path
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from daecore.health_readiness import (
    HEALTH_READINESS_META_KEY, parse_health_readiness,
)
from daecore.setup.install import _ensure_install_daemon

home = Path({str(home)!r})
pidfile = home / 'daemon.pid'
os.environ.update({{
    'DAECORE_HOME': str(home),
    'LOCALAPPDATA': str(home.parent / 'local-app-data'),
    'DAECORE_DAEMON_MODE': 'auto',
    'DAECORE_DAEMON_PORT': {str(port)!r},
    'DAECORE_SPAWN_TIMEOUT': '20',
}})
os.environ.pop('DAECORE_DAEMON_URL', None)

async def main():
    from mcp.shared._httpx_utils import create_mcp_http_client
    from daecore.daemon.pidfile import daemon_attach_secret
    from daecore.daemon.ticket_auth import DaemonTicketAuth
    from daecore.relay import parse_host_port
    url, error = _ensure_install_daemon()
    assert url is not None, error
    secret = daemon_attach_secret(pidfile)
    assert secret, 'the spawned daemon published no attach secret'
    auth = DaemonTicketAuth(secret, *parse_host_port(url))
    async with (
        create_mcp_http_client(auth=auth) as http_client,
        streamable_http_client(url, http_client=http_client) as (read, write),
    ):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            tool = next(item for item in listed.tools if item.name == 'health')
            schema = tool.output_schema
            assert schema['type'] == 'object' and 'result' not in schema['properties'], schema
            assert {{'tool', 'ok', 'outcome', 'code', 'error', 'retryable',
                    'duration_ms', 'readiness', 'components', 'windows'}} <= set(schema['required']), schema
            result = await session.call_tool('health', {{}})
            packet = result.structured_content
            assert packet['tool'] == 'health' and packet['ok'] is True and 'result' not in packet, packet
            readiness = parse_health_readiness(
                (result.meta or {{}}).get(HEALTH_READINESS_META_KEY)
            )
            assert readiness.memory == 'ready', readiness
            assert packet['readiness']['memory'] == readiness.memory, packet['readiness']
            print('OK', readiness.index)

try:
    anyio.run(main)
finally:
    if pidfile.exists():
        try:
            pid = int(json.loads(pidfile.read_text(encoding='utf-8'))['pid'])
        except Exception:
            pid = 0
        if pid > 0:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
"""
    result = subprocess.run(
        [sys.executable, '-c', probe],
        capture_output=True,
        text=True,
        timeout=90,
        env={**os.environ, 'DAECORE_RERANK_MODE': 'off'},
    )

    assert result.returncode == 0, (
        f'health schema/metadata probe failed: rc={result.returncode}\n'
        f'stdout={result.stdout!r}\nstderr={result.stderr!r}'
    )
    assert result.stdout.startswith('OK '), result.stdout
