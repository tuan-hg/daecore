"""Terminal ownership when update composes child Daecore commands."""
from __future__ import annotations

import io
import json
import re
import sys
import time
from unittest import mock

import pytest

from daecore import term
from daecore.cli.commands.update import installed_runtime
from daecore.cli.commands.update import receipt as update_receipt
from daecore.cli.commands.update.screen import UpdateScreen
from daecore.daemon.runtime_switch import ActivationOutcome
from daecore.daemon.update import progress as update_progress
from tests.term.shape import redrawn
from tests.term.streams import Utf8Pipe


class _InteractiveStream(io.StringIO):
    encoding = 'utf-8'

    def isatty(self) -> bool:
        return True


def _ending(monkeypatch, *versions, **receipt) -> list[str]:
    """What an update shows from its version on, as captured output."""
    out = Utf8Pipe()
    monkeypatch.setattr(sys, 'stdout', out)
    with UpdateScreen() as screen:
        flow = screen.begin('Updating from C:/source', numbered=True)
        update_progress.show(update_progress.RESTART)
        update_receipt.render_receipt(update_receipt.UpdateReceipt(*versions, **{'restarted': True, **receipt}), flow)
    title, restarted, *rest = [re.sub(r'· [\d.]+s$', '· <t>', row) for row in out.getvalue().splitlines() if row]
    assert (title, restarted) == ('Updating from C:/source', '    Daecore restarted · <t>')
    return rest


def test_a_source_build_shows_its_version_without_its_hash(monkeypatch) -> None:
    assert _ending(monkeypatch, '0.2.0', '0.2.0+src' + 'a' * 64) == [
        '  v0.2.0', '✓ Updated · <t>', '  Running · open agent sessions reconnect by themselves']


@pytest.mark.parametrize(('left', 'said'), [
    ({'restarted': False, 'remains_disabled': True}, '  Disabled · run `daecore enable` when ready'),
    ({'restarted': False}, '  Stopped · starts on the next tool call'),
])
def test_the_result_says_how_daecore_was_left(monkeypatch, left, said) -> None:
    assert _ending(monkeypatch, '0.1.0', '0.2.0', **left) == ['  v0.1.0 → v0.2.0', '✓ Updated · <t>', said]


def test_final_failure_names_every_unfinished_step() -> None:
    issues = update_receipt.CompletionIssues(
        host_rc=5,
        launcher_error='launcher failed',
        migration_error='migration failed',
        service_error='restart failed',
        intent_error='intent failed',
        state_error='state failed',
    )

    assert issues.detail() == (
        'Still to do: agent connections, the Daecore command, stored data, cleaning up and starting Daecore, '
        'health-check settings, the installed-version record'
    )


def test_only_the_installation_fence_keeps_the_daemon_down() -> None:
    with mock.patch(
        'daecore.enablement.sentinel_state', return_value='disabled',
    ) as state:
        assert installed_runtime.kept_stopped() is True
    state.assert_called_once_with(scope='user')

    with mock.patch(
        'daecore.enablement.sentinel_state', return_value='enabled',
    ):
        assert installed_runtime.kept_stopped() is False


def test_unreadable_installation_fence_keeps_the_daemon_down() -> None:
    with mock.patch(
        'daecore.enablement.sentinel_state', return_value='indeterminate',
    ):
        assert installed_runtime.kept_stopped() is True


def test_currency_checks_have_a_loader_before_the_update_header(monkeypatch):
    from daecore.term import live_region
    from daecore.term.live_region import _active_lifecycle_flow

    output = _InteractiveStream()
    monkeypatch.setattr(sys, 'stdout', output)
    monkeypatch.setenv('NO_COLOR', '')
    with UpdateScreen() as screen:
        checking = _active_lifecycle_flow(output)
        assert any('Checking for updates' in row for row in redrawn(output))
        flow = screen.begin('Updating from the published package', numbered=False)
        assert checking.finished and not any('Checking for updates' in row for row in redrawn(output))
        flow.stage('apply', 'Installing the updated runtime')
        assert any('Installing the updated runtime...' in row for row in redrawn(output))
        flow.finish('complete')
    assert _active_lifecycle_flow(output) is None
    assert not live_region._LIVE_STREAMS


def test_beneath_the_installed_row_the_first_step_goes_on_with_its_own_clock(monkeypatch):
    out = _InteractiveStream()
    for name, value in (('NO_COLOR', ''), ('FORCE_COLOR', '1'), ('COLUMNS', '100')):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, 'stdout', out)
    term.continue_screen(json.dumps({'started': time.time() - 30}))
    with UpdateScreen() as screen:
        # The update was found before it was installed, so nothing checks for one again.
        assert redrawn(out)[-1].endswith('Checking the installation... · 0s')
        screen.began -= 4
        flow = screen.begin('Updating from C:/source', numbered=True)
        update_progress.show(update_progress.CHECK, began=screen.began)
        assert redrawn(out)[-1].endswith('Checking the installation... · 4s · step 1 of 6')
        assert 'Updating from' not in out.getvalue()
        flow.finish('complete')
    assert '· 30s' in redrawn(out)[-1]


@pytest.mark.parametrize('code, closing', [
    (0, 'Update finished without a final check'), (1, 'Update stopped before it finished; see the error above'),
])
def test_a_step_that_left_the_screen_open_is_closed_with_what_its_exit_code_says(monkeypatch, code, closing):
    out = Utf8Pipe()
    monkeypatch.setattr(sys, 'stdout', out)
    with UpdateScreen() as screen:
        screen.begin('Updating from the published package', numbered=True)
        update_progress.warn('Cleanup', 'an old folder stayed')
        screen.settle(code)
    assert '▲ Cleanup — an old folder stayed' in out.getvalue()
    assert closing in ' '.join(out.getvalue().split())


def test_large_failed_build_keeps_full_log_and_bounds_terminal_output(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    # Unbuffered, as a compiler streams: Python 3.14's larger default buffer
    # would otherwise hold the whole stdout burst until exit and place the
    # stderr line first in the merged transcript.
    command = [sys.executable, '-u', '-c', "import sys; print('warning\\n' * 10000); print('compiler failed', file=sys.stderr); sys.exit(1)"]
    assert installed_runtime.run_quietly(command) == 1
    rendered = capsys.readouterr().err
    assert 'compiler failed' in rendered and 'update-errors' in rendered
    assert len(rendered) < 4500
    [log] = (tmp_path / 'update-errors').glob('*.log')
    complete = log.read_text(encoding='utf-8')
    assert complete.count('warning') == 10000 and 'compiler failed' in complete

    assert installed_runtime.run_quietly([sys.executable, '-c', "print('next step passed')"]) == 0
    assert log.read_text(encoding='utf-8') == complete
    assert capsys.readouterr().err == ''


def test_a_rebuild_the_new_version_needs_is_handed_to_the_background(monkeypatch) -> None:
    # Settings wait, and no work is observed yet, so the result says who does it and where to follow it.
    assert _ending(monkeypatch, '0.1.0', '0.2.0', index_rebuild=('background', None))[-2:] == [
        '  Workspace files  Daecore updates them in the background',
        '                   follow it with `daecore status --watch`']


def test_a_paused_rebuild_names_its_action_instead_of_promising_one(monkeypatch) -> None:
    pause = {'detail': 'did not publish after 3 attempts', 'required_action': 'run `daecore sync` to retry'}
    assert _ending(monkeypatch, '0.1.0', '0.2.0', index_rebuild=('paused', pause)) == [
        '  v0.1.0 → v0.2.0',
        '  ▲ Index rebuild paused — did not publish after 3 attempts', '    fix: run `daecore sync` to retry',
        '✓ Updated · <t>', '  Running · open agent sessions reconnect by themselves']


_DUE = {'corpus_pending': True, 'hard_refresh_required': False}


@pytest.mark.parametrize('snapshot, expected', [
    ({'live_updates': {'corpus': {'enabled': True}, 'configuration': _DUE}}, ('background', None)),
    ({'live_updates': {'corpus': {'enabled': True, 'pause': {'required_action': 'run `daecore sync`'}},
                       'configuration': _DUE}}, ('paused', {'required_action': 'run `daecore sync`'})),
    # The worker defers every rebuild while the store is locked.
    ({'live_updates': {'corpus': {'enabled': True}, 'configuration': _DUE}, 'locked': {'active': True}}, None),
    ({'live_updates': {'corpus': {'enabled': False}, 'configuration': _DUE}}, None),
    ({'live_updates': {'corpus': {'enabled': True},
                       'configuration': {'corpus_pending': True, 'hard_refresh_required': True}}}, None),
    ({'live_updates': {'corpus': {'enabled': True}, 'configuration': {'corpus_pending': False}}}, None),
    ({'live_updates': None}, None),
])
def test_only_a_rebuild_automatic_sync_will_run_is_handed_off(snapshot, expected) -> None:
    from daecore.daemon.status import rebuild_outlook

    assert rebuild_outlook(snapshot) == expected


@pytest.mark.parametrize(('restarted', 'disabled', 'note'), [
    (True, False, 'Everything is as it was before, and Daecore is running'),
    (False, True, 'Everything is as it was before; Daecore stays disabled until `daecore enable`'),
    (False, False, 'Everything is as it was before, but Daecore did not restart; `daecore restart` starts it'),
])
def test_a_restored_update_says_how_daecore_was_left_without_a_second_fix(restarted, disabled, note) -> None:
    # The failing step already closed with the one fix; resuming Daecore is not part of it.
    out = Utf8Pipe()
    with mock.patch.object(sys, 'stdout', out), mock.patch.object(sys, 'stderr', out), \
            term.lifecycle('Updating from C:/source', stream=out) as flow:
        update_receipt.render_activation_problem(
            ActivationOutcome('failed-restored', 'the search failed', daemon_restarted=restarted),
            flow=flow, remains_disabled=disabled)
    shown = ' '.join(out.getvalue().split())
    assert 'fix:' not in shown
    assert ' '.join(note.split()) in shown
