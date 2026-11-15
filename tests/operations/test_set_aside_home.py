"""Nothing is admitted, and no service is started, in a folder a move left behind or one that never
became a home. The refusal itself writes nothing there."""
from __future__ import annotations

import json
import sys

import pytest

from daecore import home_pointer
from daecore.daemon.relocation.state import relocation_marker_bytes, seal_relocation_marker
from daecore.operations import barriers
from daecore.operations.admission import admit_operation
from daecore.operations.contract import Initiator
from daecore.operations.errors import OperationRefusedError
from daecore.operations.registry import OPERATION_REGISTRY
from daecore.operations.runtime import operation_scope
from daecore.relay_support.startup_files import set_aside_marker_path

_JOURNAL_ID = 'a1b2c3d4e5f60718293a4b5c6d7e8f90'


def _listing(root):
    return sorted((path.relative_to(root).as_posix(), path.stat().st_size) for path in root.rglob('*'))


def _old_folder(tmp_path):
    """The folder a finished move to ``tmp_path / 'new'`` left behind, marked as the move marks it."""
    old, new = tmp_path / 'old', tmp_path / 'new'
    old.mkdir()
    (old / 'records.jsonl').write_bytes(b'{}\n')
    marker = seal_relocation_marker(source=old, target=new, journal_id=_JOURNAL_ID, state='decaying',
                                    payload_sha256=None, reason='relocate-moved')
    set_aside_marker_path(old).write_bytes(relocation_marker_bytes(marker))
    return old, new


class _UnreadBarriers:
    """A barrier reader that fails the test when admission asks it anything."""

    def __getattr__(self, name):
        pytest.fail(f'the old folder reached the barriers ({name})')


@pytest.mark.parametrize('operation_type', sorted(OPERATION_REGISTRY))
def test_no_registered_operation_is_admitted_in_the_old_folder(tmp_path, monkeypatch, operation_type):
    """Reads, repairs, recovery and work that is safe during maintenance alike: none starts, and none
    leaves a trace in the folder. The barriers are never read, since reading them can start a recovery."""
    old, new = _old_folder(tmp_path)
    monkeypatch.setenv('DAECORE_HOME', str(old))
    before = _listing(old)
    installed = barriers.installed()
    barriers.install(_UnreadBarriers())
    try:
        for initiator in sorted(OPERATION_REGISTRY[operation_type].initiators, key=lambda item: item.value):
            with pytest.raises(OperationRefusedError) as refused:
                admit_operation(operation_type, initiator=initiator)
            refusal = refused.value.refusal
            assert (refusal.code, refusal.blocked_by, refusal.retryable) == (
                'operation.home_set_aside', str(old), False)
            assert refusal.reason == f'Daecore moved to {new}; this is its old folder, which is being removed'
    finally:
        barriers.install(installed)

    assert _listing(old) == before


def test_a_live_home_is_admitted_as_before(tmp_path, monkeypatch):
    """The control: the same call in a folder without the marker is not refused for its folder."""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))

    with operation_scope('daecore.cli.disable', initiator=Initiator.CLI) as context:
        assert context.active


def test_the_fix_names_the_variable_when_it_is_what_points_at_the_old_folder(tmp_path, monkeypatch):
    old, new = _old_folder(tmp_path)
    monkeypatch.setenv('DAECORE_HOME', str(old))

    marked = home_pointer.set_aside_home()

    assert (marked.home, marked.moved_to) == (old, new)
    assert marked.remedy.startswith('DAECORE_HOME still names this folder. Remove it where it is set')


def test_the_fix_is_to_record_the_real_folder_when_no_variable_is_set(tmp_path, monkeypatch):
    """The old folder can only be reached without the variable when the saved location is missing or wrong."""
    old, new = _old_folder(tmp_path)
    monkeypatch.delenv('DAECORE_HOME', raising=False)
    home_pointer.record_home(old)

    marked = home_pointer.set_aside_home()

    assert marked.home == old
    assert marked.remedy == (f"The record of Daecore's location is missing or wrong. Set DAECORE_HOME to {new} "
                             'for one command and run `daecore setup` to record it.')


def test_a_copy_that_never_became_a_home_is_refused_without_a_new_place_to_name(tmp_path, monkeypatch):
    copy = tmp_path / 'copy'
    copy.mkdir()
    set_aside_marker_path(copy).write_bytes(b'{broken')
    monkeypatch.setenv('DAECORE_HOME', str(copy))

    with pytest.raises(OperationRefusedError) as refused:
        admit_operation('daecore.cli.disable', initiator=Initiator.CLI)

    assert refused.value.refusal.reason == 'This folder is a set-aside copy, not a Daecore home'
    assert home_pointer.set_aside_home().moved_to is None


def test_no_service_is_started_in_the_old_folder(tmp_path, monkeypatch):
    """The start guard answers before its other checks, which read and can repair what is in the folder."""
    from daecore.daemon import spawn_guard

    old, new = _old_folder(tmp_path)
    monkeypatch.setenv('DAECORE_HOME', str(old))
    monkeypatch.setattr(spawn_guard, 'uninstall_spawn_refusal',
                        lambda **_k: pytest.fail('the old folder reached uninstall recovery'))
    before = _listing(old)

    decision = spawn_guard.daemon_spawn_refusal()

    assert (decision.active, decision.retryable) == (True, False)
    assert decision.reason.startswith(f'Daecore moved to {new}; this is its old folder, which is being removed. ')
    assert 'DAECORE_HOME still names this folder' in decision.reason
    assert not spawn_guard.is_peer_startup(decision)
    assert _listing(old) == before


@pytest.mark.parametrize('argv', [['status'], ['search', 'needle'], ['doctor'], ['restart']])
def test_a_command_run_against_the_old_folder_says_where_daecore_went(tmp_path, monkeypatch, capsys, argv):
    import daecore.cli.entry as cli_entry
    from tests.cli.test_status_scope_contract import _isolate_dispatch_control

    _isolate_dispatch_control(tmp_path, monkeypatch)
    old, new = _old_folder(tmp_path)
    monkeypatch.setenv('DAECORE_HOME', str(old))
    monkeypatch.setattr(sys, 'argv', ['daecore', *argv])
    before = _listing(old)

    with pytest.raises(SystemExit) as raised:
        cli_entry.main()

    shown = capsys.readouterr()
    text = shown.out + shown.err
    assert raised.value.code == 1
    assert f'Daecore moved to {new}; this is its old folder, which is being removed' in text
    assert 'DAECORE_HOME still names this folder' in text
    assert 'unexpected error' not in text and 'maintenance' not in text.lower()
    assert _listing(old) == before


def test_machine_output_carries_the_refusal_code(tmp_path, monkeypatch, capsys):
    import daecore.cli.entry as cli_entry
    from tests.cli.test_status_scope_contract import _isolate_dispatch_control

    _isolate_dispatch_control(tmp_path, monkeypatch)
    old, _new = _old_folder(tmp_path)
    monkeypatch.setenv('DAECORE_HOME', str(old))
    monkeypatch.setattr(sys, 'argv', ['daecore', 'search', 'needle', '--json'])
    before = _listing(old)

    with pytest.raises(SystemExit) as raised:
        cli_entry.main()

    payload = json.loads(capsys.readouterr().out)
    assert raised.value.code == 1
    assert (payload['code'], payload['retryable']) == ('operation.home_set_aside', False)
    assert _listing(old) == before
