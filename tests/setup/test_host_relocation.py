"""Host launch relocation uses real ownership and merge rules, with exact rollback."""
import os
from pathlib import Path

import pytest

from daecore.home_activation import apply_activation, restore_activation
from daecore.setup.merge.types import SetupError
from daecore.setup.relocation import (
    host_changes_from_payload,
    host_changes_payload,
    host_path_dependencies,
    plan_host_path_changes,
    publish_host_path_changes,
)
from tests._helpers.setup import run_host_setup


@pytest.fixture
def _setup_operation():
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        yield


@pytest.mark.parametrize('host', ['codex', 'claude', 'cursor', 'copilot', 'hermes'])
def test_owned_launch_paths_move_and_restore_exactly(wired, tmp_path, host, _setup_operation, monkeypatch):
    # Hermes's entry also names the home itself, and setup edits only files Hermes created.
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'hermes'))
    (tmp_path / 'hermes').mkdir()
    (tmp_path / 'hermes' / 'config.yaml').write_text('model:\n  default: example/model\n')
    (tmp_path / 'hermes' / 'SOUL.md').write_text('# Persona\n')
    assert run_host_setup(['--host', host, '--yes']) == 0
    source, target = Path(os.environ['DAECORE_HOME']), tmp_path / 'moved'
    changes = plan_host_path_changes(source, target)
    assert changes
    assert host_changes_from_payload(host_changes_payload(changes)) == changes
    original = {change.path: change.path.read_bytes() for change in changes}
    publish_host_path_changes(changes, owner_home=tmp_path / 'control')
    assert not host_path_dependencies(source)
    assert host_path_dependencies(target)
    publish_host_path_changes(changes, owner_home=tmp_path / 'control')
    publish_host_path_changes(changes, owner_home=tmp_path / 'control', restore=True)
    assert {path: path.read_bytes() for path in original} == original
    assert host_path_dependencies(source)


def test_customized_host_keeps_its_dependency_visible(wired, tmp_path, _setup_operation):
    assert run_host_setup(['--host', 'codex', '--yes']) == 0
    path = wired.codex_config
    path.write_bytes(path.read_bytes().replace(b'mcp_relay.py', b'custom_relay.py'))
    before = path.read_bytes()
    source = Path(os.environ['DAECORE_HOME'])
    changes = plan_host_path_changes(source, tmp_path / 'target')
    assert all(change.path != path for change in changes)
    publish_host_path_changes(changes, owner_home=tmp_path / 'control')
    assert path.read_bytes() == before
    assert host_path_dependencies(source)


def test_later_host_edits_are_not_overwritten(wired, tmp_path, _setup_operation):
    assert run_host_setup(['--host', 'codex', '--yes']) == 0
    changes = plan_host_path_changes(Path(os.environ['DAECORE_HOME']), tmp_path / 'target')
    path = changes[0].path
    path.write_bytes(path.read_bytes() + b'\n# later user edit\n')
    before = path.read_bytes()
    with pytest.raises(SetupError, match='changed since'):
        publish_host_path_changes(changes, owner_home=tmp_path / 'control')
    assert path.read_bytes() == before


def test_recovery_cannot_write_an_undeclared_host_path(tmp_path):
    with pytest.raises(SetupError, match='outside its declared owner'):
        host_changes_from_payload([{'path': str(tmp_path / 'unowned'), 'before': '', 'after': ''}])


@pytest.mark.parametrize('suffix,dependent', [('', True), ('/relay.py', True), ('-previous', False),
                                            ('2', False), (' sibling', False)])
@pytest.mark.parametrize('folder', ['home', 'h\u00f6me'])
def test_host_dependency_recognizes_whole_path_boundaries(tmp_path, monkeypatch, suffix, dependent, folder):
    import json

    monkeypatch.setenv('CODEX_HOME', str(tmp_path))
    root = tmp_path / folder
    (tmp_path / 'config.toml').write_text(
        '[mcp_servers.daecore.env]\nDAECORE_HOME = ' + json.dumps(str(root) + suffix), encoding='utf-8')
    assert bool(host_path_dependencies(root)) is dependent


@pytest.mark.parametrize('later_edit', [False, True])
def test_relocation_recovery_owns_partial_host_publication(
    wired, tmp_path, monkeypatch, isolated_home_profiles, later_edit,
):
    from daecore import home_activation
    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery
    from daecore.daemon.relocation.coordinator import plan_relocate_home, relocate_home
    from daecore.operation_files import WorkArea
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.relay_support import identity

    monkeypatch.setattr(home_activation, 'apply_activation', apply_activation)
    monkeypatch.setattr(home_activation, 'restore_activation', restore_activation)
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        assert run_host_setup(['--host', 'codex', '--yes']) == 0
    source, target = Path(os.environ['DAECORE_HOME']), tmp_path / 'destination'
    (source / 'accepted').write_bytes(b'preserve accepted data')
    (source / 'disabled').touch()
    plan = plan_relocate_home(source, target)
    assert plan.allowed and plan.host_changes, plan.reason
    originals = {change.path: change.before for change in plan.host_changes}
    publish = WorkArea.publish_bytes
    touched = []

    def interrupted(area, path, body, **kwargs):
        result = publish(area, path, body, **kwargs)
        if path in originals:
            touched.append(path)
            raise OSError('injected interruption after a host postimage was published')
        return result

    with monkeypatch.context() as fault:
        fault.setattr(WorkArea, 'publish_bytes', interrupted)
        moved = relocate_home(plan)
    assert moved.moved and moved.recovery_required and not moved.activated
    assert len(touched) == 1
    if later_edit:
        touched[0].write_bytes(touched[0].read_bytes() + b'\n# later operator change\n')
        changed = touched[0].read_bytes()
    result = attempt_automatic_maintenance_recovery(restart_daemon=False)
    assert result.recovered is not later_edit, result.reason
    assert (source / 'accepted').read_bytes() == b'preserve accepted data'
    if later_edit:
        assert touched[0].read_bytes() == changed
        assert (source / 'daecore.retired.json').exists()
    else:
        assert {path: path.read_bytes() for path in originals} == originals
        assert not (source / 'daecore.retired.json').exists()
