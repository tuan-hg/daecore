"""The connection file for programs: written on every installation, kept current, and removed without a trace."""
from __future__ import annotations

import json

import pytest

from daecore.daemon import runtime
from daecore.paths import home, native_relay_folder, program_connection_path
from daecore.setup.record import read_record, write_record
from daecore.setup.uninstall import apply_uninstall, build_uninstall_plan
from tests._helpers.setup import run_host_setup

NEIGHBOR = {'command': 'notes-server', 'args': ['--stdio']}


@pytest.fixture
def connection(no_detected_hosts):
    return program_connection_path()


def _servers(path):
    return json.loads(path.read_text(encoding='utf-8'))['mcpServers']


def _set_port(port):
    home().mkdir(parents=True, exist_ok=True)
    (home() / 'daecore.toml').write_text(f'schema_version = 2\n[setup.daemon]\nport = {port}\n', encoding='utf-8')


def _add_neighbor(path):
    document = json.loads(path.read_text(encoding='utf-8'))
    document['mcpServers']['notes'] = NEIGHBOR
    path.write_text(json.dumps(document, indent=2), encoding='utf-8')


def _uninstall():
    reports = apply_uninstall(build_uninstall_plan())
    assert not [report.detail for report in reports if report.status == 'error']


def test_setup_writes_the_file_when_no_agent_app_is_selected(connection):
    assert run_host_setup(['--host', 'detected', '--yes']) == 0

    entry = _servers(connection)['daecore']
    command, *arguments = runtime.native_relay_command()
    assert entry['command'] == command.replace('\\', '/')
    assert entry['args'] == arguments
    assert entry['env']['DAECORE_DAEMON_PORT'] == '7424'
    assert entry['env']['DAECORE_PROGRAM'] == '1'
    assert run_host_setup(['--check']) == 0


def test_only_the_files_settings_lead_to_a_port_the_person_chose(connection, monkeypatch, tmp_path):
    from daecore.relay_support.identity import resolve_daemon_url

    _set_port(7431)
    assert run_host_setup(['--host', 'detected', '--yes']) == 0
    for name in ('DAECORE_DAEMON_URL', 'DAECORE_DAEMON_PORT'):
        monkeypatch.delenv(name, raising=False)
    stopped = tmp_path / 'no-service-runs-here'

    assert resolve_daemon_url(stopped)[2] == 7424
    for name, value in _servers(connection)['daecore']['env'].items():
        monkeypatch.setenv(name, value)
    assert resolve_daemon_url(stopped)[2] == 7431


def test_a_moved_home_leaves_the_file_beside_the_relay(connection, monkeypatch, tmp_path):
    assert connection == native_relay_folder().parents[1] / 'mcp.json'
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'moved'))
    assert program_connection_path() == connection


def test_an_update_from_a_version_without_the_file_adds_it(connection):
    assert run_host_setup(['--host', 'detected', '--yes']) == 0
    written, recorded = connection.read_bytes(), read_record()
    connection.unlink()
    older = [target for target in recorded if target.target_path != connection]
    assert len(older) == len(recorded) - 1
    write_record(older)

    assert run_host_setup(['--check']) == 1
    assert run_host_setup(['--refresh-templates', '--yes']) == 0

    assert connection.read_bytes() == written
    assert read_record() == recorded


def test_a_neighbor_survives_a_new_port_an_update_and_the_uninstall(connection):
    assert run_host_setup(['--host', 'detected', '--yes']) == 0
    _add_neighbor(connection)

    _set_port(7431)
    assert run_host_setup(['--check']) == 1
    assert run_host_setup(['--host', 'detected', '--yes']) == 0
    assert _servers(connection)['daecore']['env']['DAECORE_DAEMON_PORT'] == '7431'
    assert run_host_setup(['--refresh-templates', '--yes']) == 0
    assert _servers(connection)['notes'] == NEIGHBOR

    _uninstall()
    assert json.loads(connection.read_text(encoding='utf-8')) == {'mcpServers': {'notes': NEIGHBOR}}


def test_uninstall_deletes_a_file_that_held_only_daecores_entry(connection):
    assert run_host_setup(['--host', 'detected', '--yes']) == 0
    _uninstall()
    assert not connection.exists()


def _write_own_entry(path, entry=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    own = json.dumps({'mcpServers': {'daecore': entry}})
    path.write_text(own, encoding='utf-8')
    return own


def test_an_entry_the_person_wrote_is_shown_kept_and_counts_as_current(connection, capsys):
    own = _write_own_entry(connection, {'command': 'my-relay'})

    assert run_host_setup(['--host', 'detected', '--yes']) == 0
    assert 'Keep your own entry' in capsys.readouterr().out
    assert run_host_setup(['--refresh-templates', '--yes']) == 0
    assert run_host_setup(['--check']) == 0
    _uninstall()

    assert connection.read_text(encoding='utf-8') == own


@pytest.mark.parametrize('entry', [None, 'my-relay', {}, {'command': ''}])
def test_an_entry_that_starts_nothing_is_kept_but_never_counts_as_current(connection, capsys, entry):
    own = _write_own_entry(connection, entry)

    run_host_setup(['--host', 'detected', '--yes'])
    assert 'Keep your own entry' not in capsys.readouterr().out
    assert run_host_setup(['--check']) == 1
    assert connection.read_text(encoding='utf-8') == own


def test_an_entry_the_person_wrote_does_not_fail_a_full_setup(apply_install_plan):
    own = _write_own_entry(program_connection_path(), {'command': 'my-relay'})

    _plan, result = apply_install_plan()

    assert next(step for step in result.steps if step.name == 'setup').status == 'ok'
    assert program_connection_path().read_text(encoding='utf-8') == own


@pytest.mark.parametrize('damaged', [b'{"mcpServers": ', '{}'.encode('utf-16')], ids=['cut short', 'UTF-16'])
def test_a_damaged_file_stops_setup_and_is_named_with_a_way_out(connection, capsys, damaged):
    connection.parent.mkdir(parents=True, exist_ok=True)
    connection.write_bytes(damaged)

    assert run_host_setup(['--host', 'detected', '--yes']) == 1

    refusal = ' '.join(capsys.readouterr().err.split())
    assert 'Files for any agent or program cannot be written' in refusal
    assert f'{connection} must be repaired or deleted' in refusal
    assert connection.read_bytes() == damaged
    connection.unlink()
    assert run_host_setup(['--host', 'detected', '--yes']) == 0
