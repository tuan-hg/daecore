"""A home move changes no host configuration, because nothing a host launches lives in the home."""
import json
import os
from pathlib import Path

import pytest

from daecore.daemon import runtime
from daecore.operation_files.work_area import WorkArea
from daecore.setup.assurance_provider import inspect_host_integrations
from daecore.setup.hosts import HOST_KEYS
from tests._helpers.setup import run_host_setup
from tests._helpers.work_records import held_until_found_busy


@pytest.fixture
def _setup_operation():
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        yield


def _wire(host, tmp_path, monkeypatch) -> None:
    # Setup edits only files Hermes created.
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'hermes'))
    (tmp_path / 'hermes').mkdir()
    (tmp_path / 'hermes' / 'config.yaml').write_text('model:\n  default: example/model\n')
    (tmp_path / 'hermes' / 'SOUL.md').write_text('# Persona\n')
    assert run_host_setup(['--host', host, '--yes']) == 0


@pytest.mark.parametrize('host', HOST_KEYS)
def test_no_host_configuration_launches_from_the_home(wired, tmp_path, host, _setup_operation, monkeypatch):
    _wire(host, tmp_path, monkeypatch)

    home = Path(os.environ['DAECORE_HOME'])
    assert not Path(runtime.native_relay_command()[0]).is_relative_to(home)
    inspection = inspect_host_integrations()
    assert inspection.targets and inspection.entries_inside_home == ()


@pytest.mark.parametrize('host', HOST_KEYS)
def test_a_refresh_keeps_the_same_native_command_for_every_host(
    wired, tmp_path, host, _setup_operation, monkeypatch,
):
    from daecore.setup.record import read_record

    _wire(host, tmp_path, monkeypatch)
    original = {}
    for target in read_record():
        path = target.target_path
        if path.is_file() and b'--managed' in (data := path.read_bytes()):
            original[path] = data
    assert original
    for data in original.values():
        assert b'daecore-relay' in data and b'runpy' not in data and b'mcp_relay.py' not in data
    assert run_host_setup(['--host', host, '--refresh-templates', '--yes']) == 0
    assert run_host_setup(['--host', host, '--check']) == 0
    assert all(path.read_bytes() == data for path, data in original.items())


def test_doctor_names_an_entry_that_still_launches_from_the_home(wired, tmp_path, monkeypatch):
    """Such an entry stops working when the home moves, and only its author can change a hand edit."""
    from daecore.doctor.session import run_doctor
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope, yield_operation_admission

    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        _wire('codex', tmp_path, monkeypatch)
    home = Path(os.environ['DAECORE_HOME'])
    # The path as setup writes it into the file, and the same spelling of one inside the home.
    written = json.dumps(runtime.native_relay_command()[-1]).encode()
    inside = json.dumps(str(home / 'relay' / 'mcp_relay.py')).encode()
    path = wired.codex_config
    path.write_bytes(path.read_bytes().replace(written, inside))
    assert inside in path.read_bytes()

    with yield_operation_admission():
        with operation_scope('daecore.cli.doctor', initiator=Initiator.CLI):
            result = run_doctor()
    check = next(check for area in result.areas for check in area.checks if check.check_id == 'host.integrations.health')
    assert check.reason_code == 'host_entry_inside_home'
    assert check.counts['targets_inside_home'] == 1


@pytest.mark.parametrize('how', ['launch-path', 'own-variable'])
@pytest.mark.parametrize('old_folder_gone', [False, True])
def test_doctor_names_an_entry_that_still_points_at_the_folder_the_last_move_left(
    wired, tmp_path, monkeypatch, how, old_folder_gone,
):
    """The old folder is usually removed within seconds, so Doctor knows it from the move's kept record."""
    from daecore import home_pointer
    from daecore.daemon.relocation import copy as relocation_copy
    from daecore.doctor.session import run_doctor
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope, yield_operation_admission

    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        _wire('codex', tmp_path, monkeypatch)
        before = inspect_host_integrations()
    home, old, journal = Path(os.environ['DAECORE_HOME']), tmp_path / 'old-home', 'c' * 32
    old.mkdir()
    relocation_copy.reserve_source_backup(old, home, journal_id=journal)
    relocation_copy.record_copied_payload(old, journal_id=journal, entries=())
    relocation_copy.record_relocation_phase(old, journal_id=journal, phase='activated')
    home_pointer.record_home(home, journal=journal)
    if old_folder_gone:
        old.rmdir()
    path = wired.codex_config
    if how == 'launch-path':
        written = json.dumps(runtime.native_relay_command()[-1]).encode()
        path.write_bytes(path.read_bytes().replace(written, json.dumps(str(old / 'relay' / 'mcp_relay.py')).encode()))
    else:
        # The entry's own setting for where Daecore lives, added by hand beside what setup wrote.
        header, text = '[mcp_servers.daecore.env]\n', path.read_text(encoding='utf-8')
        setting = f'DAECORE_HOME = {json.dumps(str(old))}\n'
        path.write_text(text.replace(header, header + setting) if header in text else f'{text}\n{header}{setting}',
                        encoding='utf-8')

    with yield_operation_admission():
        with operation_scope('daecore.cli.doctor', initiator=Initiator.CLI):
            result = run_doctor()
    check = next(check for area in result.areas for check in area.checks if check.check_id == 'host.integrations.health')
    assert check.reason_code == 'host_entry_names_old_home'
    assert check.counts['targets_naming_old_home'] == 1
    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        after = inspect_host_integrations()
    # A result cached before the move must not be reused: the remembered folder is part of what was checked.
    assert after.identity_digest != before.identity_digest
    assert after.entries_naming_old_home == (path,), 'the file is named, so a person can find it'
    area = WorkArea(relocation_copy.relocation_work_home())
    with held_until_found_busy(monkeypatch, area, relocation_copy.relocation_record_path(journal)) as busy:
        with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
            during_cleanup = inspect_host_integrations()
    assert busy and during_cleanup.entries_naming_old_home == (path,)


def test_a_folder_list_that_names_the_home_is_not_a_launch_path(wired, tmp_path, _setup_operation, monkeypatch):
    """Hosts keep lists of folders a person worked in; working inside the home launches nothing from it."""
    _wire('codex', tmp_path, monkeypatch)
    home = Path(os.environ['DAECORE_HOME'])
    path = wired.codex_config
    path.write_bytes(path.read_bytes() + f'\n[projects."{home.as_posix()}"]\ntrust_level = "trusted"\n'.encode())

    assert inspect_host_integrations().entries_inside_home == ()


def test_a_home_move_leaves_every_host_file_as_it_was(wired, tmp_path, monkeypatch):
    from daecore import home_pointer
    from daecore.daemon.relocation.coordinator import relocate_home
    from daecore.daemon.relocation.planning import plan_relocate_home
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.relay_support import identity
    from daecore.setup.record import declared_targets, read_record

    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        assert run_host_setup(['--host', 'codex', '--yes']) == 0
    source, target = Path(os.environ['DAECORE_HOME']), tmp_path / 'destination'
    # A move starts from the recorded location, never from a terminal that sets the variable.
    home_pointer.record_home(source)
    monkeypatch.delenv('DAECORE_HOME')
    (source / 'disabled').touch()
    targets = {item.target_path for item in (*declared_targets(), *read_record())}
    before = {path: path.read_bytes() for path in targets if path.is_file()}
    assert wired.codex_config in before

    moved = relocate_home(plan_relocate_home(source, target))

    assert moved.moved and moved.activated, moved.detail
    assert {path: path.read_bytes() for path in before} == before
    assert Path(runtime.native_relay_command()[0]).as_posix().encode() in wired.codex_config.read_bytes()
