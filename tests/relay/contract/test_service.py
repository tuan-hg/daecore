"""A real model-free service, with the command as the only route to its tools."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import psutil
import pytest
from mcp.client.stdio import get_default_environment

from daecore.daemon.pidfile import read_pidfile
from daecore.paths import program_connection_path
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
from tests._helpers.processes import kill_process_tree
from tests._helpers.setup import allow_source_checkout_setup, run_host_setup
from tests.e2e._drill_harness import drill_env
from tests.relay.contract._page import saved_memory


def _model_free_service(home, *, site=None):
    return _source_service(home, models=None, site=site)


@contextmanager
def _source_service(home, *, models, site=None):
    env = drill_env(home, starts_service=True)
    # The wheel comparison runs on a clean checkout without a source checker.
    application = str(site) if site else env['PYTHONPATH']
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[3]) + os.pathsep + application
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
                assert service.wait(timeout=90) == 0
            except BaseException:
                _print_logs(home)
                raise
            assert not path.exists()
        finally:
            if service.poll() is None:
                kill_process_tree(service)


def _print_logs(home):
    """Include recent service and relay events on failure, omitting outbox polling."""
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
def test_real_tool_inventory_and_durable_write_across_host_reconnect(relay, pytestconfig, reference_command):
    site = Path(reference_command[0]).parents[2] if pytestconfig.getoption('--relay-wheel') else None
    content = 'The sample label is café β. Preserve its spelling across a reconnect.'
    with _model_free_service(relay.home, site=site) as url:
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


def _service_command(folder):
    """A `daecore` command whose service is this checkout's, without models."""
    service = [sys.executable, str(Path(__file__).with_name('_service.py'))]
    command = folder / ('daecore.cmd' if os.name == 'nt' else 'daecore')
    folder.mkdir()
    if os.name == 'nt':
        command.write_text(f'@{subprocess.list2cmdline(service)} %*\n', encoding='utf-8')
    else:
        command.write_text(f'#!/bin/sh\nexec {shlex.join(service)} "$@"\n', encoding='utf-8')
        command.chmod(0o700)
    return command


@pytest.mark.e2e
def test_the_connection_file_starts_a_stopped_service_on_the_chosen_port(relay, tmp_path, monkeypatch):
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    env = drill_env(relay.home, starts_service=True)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[3]) + os.pathsep + env['PYTHONPATH']
    port = int(env.pop('DAECORE_DAEMON_PORT'))
    command = _service_command(tmp_path / 'bin')
    (relay.home / 'memory').mkdir()
    (relay.home / 'daecore.toml').write_text(f'schema_version = 2\n[setup.daemon]\nport = {port}\n', encoding='utf-8')
    monkeypatch.setenv('DAECORE_HOME', str(relay.home))
    monkeypatch.setenv('PATH', str(command.parent) + os.pathsep + os.environ['PATH'])
    allow_source_checkout_setup(monkeypatch)
    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        assert run_host_setup(['--host', 'detected', '--yes']) == 0
    entry = json.loads(program_connection_path().read_text(encoding='utf-8'))['mcpServers']['daecore']
    assert Path(entry['env']['DAECORE_CLI']) == command
    # An MCP library passes on only basic variables beside the file's own. The rest isolates this test.
    isolation = {name: value for name, value in env.items()
                 if os.environ.get(name) != value or name.startswith(('DAECORE_', 'PYTHON'))}

    service = None
    try:
        with relay.connect(env={**get_default_environment(), **isolation, **entry['env']}) as host:
            host.send('initialize', 1)
            opened = host.read(wait=90)
            service = psutil.Process(read_pidfile(relay.home / 'daemon.pid').fields['pid'])
            assert 'unavailable' not in opened['result']['instructions']
            tools = host.call('tools/list', 2)['result']['tools']
            assert sorted(tool['name'] for tool in tools) == sorted(PUBLIC_MCP_TOOL_NAMES)
            assert read_pidfile(relay.home / 'daemon.pid').fields['port'] == port
            assert _call(host, 3, 'remember', **saved_memory())['outcome'] == 'created'
    except BaseException:
        _print_logs(relay.home)
        raise
    finally:
        if service is not None:
            service.kill()
            service.wait(timeout=30)
