"""The verifier accepts shipped host commands and refuses lookalikes."""
import json
from types import SimpleNamespace

import pytest
from installation_verifier import (
    daemon_readiness,
    host_registrations,
    host_wiring,
    profiles,
    relay_session,
    runner,
)
from installation_verifier.managed_relay import ManagedRelay

from daecore.paths import program_connection_path
from daecore.setup.plan import build_plan
from daecore.setup.render import RenderParams
from tests._helpers.relay_install import ExpectedRelay


def _write(config, box, command, *args):
    config.write_text(
        f'[mcp_servers.daecore]\ncommand = {json.dumps(command)}\nargs = {json.dumps(args)}\n'
        f'[mcp_servers.daecore.env]\nDAECORE_CLI = {json.dumps(str(box.seed_daecore_exe))}\n'
        f'DAECORE_DAEMON_PORT = "{box.port}"\n', encoding='utf-8',
    )


def _shipped(box, target, **enabled_hosts) -> str:
    """The text setup writes to one file for this sandbox."""
    command = ManagedRelay.command(box)
    params = RenderParams('test', box.port, 'approve', command[0], json.dumps(command[1:]), str(box.seed_daecore_exe))
    plans = build_plan(enabled_hosts=enabled_hosts, render_params=params)
    return next(item.merge_plan.payload for plan in plans for item in plan.items if item.target_path == target)


def test_readback_requires_the_exact_command_and_a_verified_program(tmp_path):
    box = SimpleNamespace(profile=tmp_path, seed_daecore_exe=tmp_path / 'cli', port=61234)
    expected = ExpectedRelay()
    drive = SimpleNamespace(box=box, managed_relay=expected, active_runtime_python=lambda: tmp_path / 'python')
    codex = tmp_path / 'codex'
    codex.mkdir()
    (codex / 'AGENTS.md').write_text('Continuity constitution · digest', encoding='utf-8')
    program, flag, folder = expected.command(box)

    def check(*command):
        _write(codex / 'config.toml', box, *command)
        ok, checks = host_wiring._codex_host_readback(drive)
        assert ok == checks['relay_transport_matches']
        parsed = host_wiring._codex_mcp_server(drive)
        assert (parsed['command'], *parsed['args']) == command
        assert bool(host_wiring.host_mcp_command(drive)) == ok
        return ok

    assert check(program, flag, folder)
    assert not check(program) and not check(program, flag) and not check(program, flag, folder, 'extra')
    assert not check(program, flag, str(tmp_path)) and not check(str(tmp_path / 'other'), flag, folder)
    expected.current = False
    assert not check(program, flag, folder)
    expected.current, drive.active_runtime_python = True, lambda: None
    assert not check(program, flag, folder)
    drive.managed_relay = None
    assert not check(program, flag, folder)


def test_grok_registration_requires_the_cursor_ownership_marker(tmp_path, monkeypatch):
    for name in ('HOME', 'USERPROFILE'):
        monkeypatch.setenv(name, str(tmp_path))
    box = SimpleNamespace(profile=tmp_path, seed_daecore_exe=tmp_path / 'cli', port=61234)
    path = tmp_path / '.cursor' / 'mcp.json'
    path.parent.mkdir()
    path.write_text(_shipped(box, path, grok=True), encoding='utf-8')
    assert host_registrations.registration(box, 'grok')[0] == ManagedRelay.command(box)

    config = json.loads(path.read_text(encoding='utf-8'))
    entry = config['mcpServers']['daecore']
    assert entry['_daecore_owned'] == 'cursor.mcp.daecore@1'
    entry['_daecore_owned'] = 'grok.mcp.daecore@1'
    path.write_text(json.dumps(config), encoding='utf-8')
    with pytest.raises(ValueError, match='grok'):
        host_registrations.registration(box, 'grok')


@pytest.mark.parametrize('problem', [None, 'no file', 'an agent app entry', 'already running', 'no tools'])
def test_a_program_must_start_the_stopped_service_through_the_shipped_file(tmp_path, monkeypatch, problem):
    box = SimpleNamespace(profile=tmp_path, seed_daecore_exe=tmp_path / 'cli', port=61234)
    path, = host_registrations.paths(box)[host_registrations.PROGRAMS]
    path.parent.mkdir(parents=True)
    shipped = _shipped(box, program_connection_path())
    if problem != 'no file':
        path.write_text(shipped.replace('DAECORE_PROGRAM', 'DAECORE_OTHER') if problem == 'an agent app entry' else shipped,
                        encoding='utf-8')
    payload = {'initialized': True, 'required_tools_present': problem != 'no tools', 'tools_ms': 14200.0,
               'first_call_started': 1, 'first_call_completed': 1, 'first_call_ok': True, 'health_ok': True,
               'public_health_keys': ['pid']}
    started, steps = [], {}

    def probe_mcp(**kwargs):
        started.append((kwargs['server'], kwargs['server_env']))
        return runner.Outcome(('probe',), 0, '', '', 15000.0), payload

    drive = SimpleNamespace(box=box, probe_mcp=probe_mcp, retain_for_diagnosis=lambda _outcome: None,
                            record=lambda name, **step: steps.update({name: step}))
    monkeypatch.setattr(daemon_readiness, 'port_settles', lambda *_a, **_kw: problem == 'already running')
    daemon_readiness.record_program_connection(drive)
    step = steps[profiles.PROGRAM_SCENARIO]
    assert (step['status'] == 'passed') is (problem is None)
    assert bool(started) is (problem not in {'no file', 'an agent app entry'})
    if started:
        (command, environment), = started
        assert command == ManagedRelay.command(box) and environment['DAECORE_PROGRAM'] == '1'
        assert environment['DAECORE_DAEMON_PORT'] == '61234'
        assert step['data']['tools_ms'] == 14200.0 and 'public_health_keys' not in step['data']


def test_host_demand_uses_the_checked_registration_or_stays_closed(tmp_path, monkeypatch):
    box = SimpleNamespace(profile=tmp_path, workspace=tmp_path, port=61234,
                          seed_daecore_exe=tmp_path / 'cli', mcp_exe=tmp_path / 'wrong')
    drive = SimpleNamespace(box=box, child_environment=lambda *, environment: {'HOME': str(tmp_path), **environment})
    drive.managed_relay, drive.active_runtime_python = ExpectedRelay(), lambda: tmp_path / 'python'
    config = tmp_path / 'codex' / 'config.toml'
    config.parent.mkdir()
    command = ExpectedRelay.command(box)
    opened = []

    def connect(command, environment, **kwargs):
        opened.append((command, environment))
        return SimpleNamespace(answers=lambda **kwargs: True, close=lambda: None)

    monkeypatch.setattr(relay_session, 'open_relay', connect)
    _write(config, box, *command)
    valid = config.read_text(encoding='utf-8')
    for invalid in ('', valid + 'PYTHONPATH = "project"\n', valid.replace('61234', '61235'),
                    valid.replace('"61234"', '61234'), valid.replace('args = [', 'args = ["-c", ')):
        config.write_text(invalid, encoding='utf-8')
        with relay_session.connected_host(drive) as problem:
            assert problem
        assert not opened
    config.write_text(valid, encoding='utf-8')
    with relay_session.connected_host(drive) as problem:
        assert problem is None
    assert opened == [(command, {'HOME': str(tmp_path), 'DAECORE_DAEMON_PORT': '61234',
                                 'DAECORE_CLI': str(box.seed_daecore_exe)})]
