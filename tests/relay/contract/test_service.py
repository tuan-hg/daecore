"""A real model-free service, with the command as the only route to its tools."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from daecore.daemon.pidfile import read_pidfile
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
from tests._helpers.processes import kill_process_tree
from tests.e2e._drill_harness import drill_env


def _model_free_service(home):
    return _source_service(home, models=None)


@contextmanager
def _source_service(home, *, models):
    env = drill_env(home, starts_service=True)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[3]) + os.pathsep + env['PYTHONPATH']
    port = env['DAECORE_DAEMON_PORT']
    command = [sys.executable, str(Path(__file__).with_name('_service.py'))]
    if models is not None:
        env.update(DAECORE_MODELS_HOME=str(models), DAECORE_MODELS_READ_ONLY='1')
        command = [sys.executable, '-m', 'daecore.cli']
    (home / 'memory').mkdir(exist_ok=True)
    (home / 'daecore.toml').write_text('schema_version = 2\n', encoding='utf-8')
    path = home / 'daemon.pid'
    with (home.parent / 'serve.log').open('w+b') as log:
        service = subprocess.Popen(
            [*command, 'serve', '--host', '127.0.0.1', '--port', port],
            env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
        )
        try:
            deadline = time.monotonic() + 60
            while not (record := read_pidfile(path)):
                if service.poll() is not None or time.monotonic() >= deadline:
                    log.seek(0)
                    pytest.fail(f'Service did not publish its endpoint: {log.read()[-2000:]!r}')
                time.sleep(0.05)
            assert record.fields['port'] == int(port)
            try:
                yield f'https://127.0.0.1:{port}/mcp'
            except BaseException:
                _print_logs(home)
                raise
            assert service.wait(timeout=90) == 0
            assert not path.exists()
        finally:
            if service.poll() is None:
                kill_process_tree(service)


def _print_logs(home):
    """Show the service's and the relay's side of a failure: pytest reports it with the test.

    The request and tool logs record calls that finished. The event log also
    records each operation as it starts, so a call still running at the failure
    shows there without its finish; its frequent outbox polls are left out.
    Plain ASCII keeps a console that cannot print the box drawing from escaping it all.
    """
    for path in (home.parent / 'serve.log', home / 'relay.stderr', home / 'mcp_events.jsonl',
                 home / 'daemon_events.jsonl'):
        text = path.read_bytes().decode('utf-8', errors='replace') if path.exists() else '(missing)'
        if path.name == 'daemon_events.jsonl':
            text = '\n'.join(line for line in text.splitlines() if 'projection_outbox' not in line)
        print(f'--- end of {path.name} ---\n' + text[-8000:].encode('ascii', errors='replace').decode('ascii'))


def _call(host, rid, name, **args):
    answer = host.call('tools/call', rid, name=name, arguments=args)['result']
    block, = answer['content']
    packet = json.loads(block['text'])
    assert not answer.get('isError') and 'error' not in packet, block['text']
    return packet


@pytest.mark.e2e
def test_real_tool_inventory_and_durable_write_across_host_reconnect(relay):
    content = 'The sample label is café β. Preserve its spelling across a reconnect.'
    with _model_free_service(relay.home) as url:
        with relay.connect(url=url) as host:
            init = host.call('initialize', 1, clientInfo={'name': 'fixture', 'version': '1'})
            assert init['result']['instructions']
            host.send('notifications/initialized')
            tools = host.call('tools/list', 2)['result']['tools']
            assert sorted(tool['name'] for tool in tools) == sorted(PUBLIC_MCP_TOOL_NAMES)
            saved = _call(host, 3, 'remember', model='offline-test', content=content)
            assert saved['outcome'] == 'created'
        with relay.connect(url=url) as host:
            assert 'capabilities' in host.call('server/discover', 1)['result']
            inspection = _call(host, 2, 'inspect', id=saved['id'])
            assert inspection['id'] == saved['id']
            assert inspection['content'] == content
            assert inspection['memory_revision'] == saved['memory_revision']
            assert inspection['created_by'] == {'client': 'fixture', 'model': 'offline-test'}
