"""Terminal ownership when update composes child Daecore commands."""
from __future__ import annotations

import contextlib
import io
import sys
from unittest import mock

import pytest

from daecore import term
from daecore.cli.commands.update import installed_runtime
from daecore.cli.commands.update import receipt as update_receipt
from tests.term.shape import redrawn


class _InteractiveStream(io.StringIO):
    encoding = 'utf-8'

    def isatty(self) -> bool:
        return True


def test_source_build_hash_is_hidden_from_the_human_receipt() -> None:
    output = _InteractiveStream()
    source_build = '0.2.0+src' + ('a' * 64)

    with mock.patch.object(sys, 'stdout', output):
        update_receipt.render_receipt(update_receipt.UpdateReceipt(
            '0.2.0',
            source_build,
            '1m 10s',
            host_rc=0,
            restarted=True,
            ok=True,
        ))

    rendered = output.getvalue()
    assert '+src' not in rendered
    assert 'a' * 16 not in rendered
    assert '0.2.0' in rendered
    assert 'D A E C' not in rendered
    assert rendered.count('Updated') == 1
    assert 'open agent sessions reconnect' in rendered and 'recall ready' not in rendered


def test_model_preparation_names_the_work_after_download(monkeypatch):
    import threading
    from types import SimpleNamespace

    from daecore.inference.model import assets, stage_lock, staging
    from daecore.inference.model_preparation import RolePrepareOutcome
    from daecore.inference.model_progress import model_preparation_observer

    notes = []
    ready = threading.Event()

    def note(text):
        notes.append(text)
        ready.set()

    @contextlib.contextmanager
    def task(*_args, **_kwargs):
        yield SimpleNamespace(set_note=note, stop=lambda *_a, **_k: None)

    bundle = SimpleNamespace(artifacts=(), dir=lambda: 'unused')
    monkeypatch.setattr(term, 'task', task)
    monkeypatch.setattr('daecore.inference.model.registry.embed_bundle', lambda _id: bundle)
    monkeypatch.setattr(assets, 'expected_download_bytes', lambda _: 100)
    monkeypatch.setattr(stage_lock, 'bundle_staging_dir', lambda _: 'unused')
    monkeypatch.setattr(staging, 'bundle_staging_bytes', lambda _: 100)
    observe = model_preparation_observer(SimpleNamespace(embedder_model='test'), rerun='daecore update')
    with observe('embedder', 'ready') as report:
        assert ready.wait(3), 'model preparation did not report staging progress'
        report(RolePrepareOutcome('embedder', 'ready', 'ready'))
    assert notes and set(notes) == {'Checking files and running a model test'}


def test_disabled_update_receipt_names_the_enable_boundary() -> None:
    with mock.patch.object(term, 'brand_panel') as panel, mock.patch.object(
        term, 'summary',
    ):
        update_receipt.render_receipt(update_receipt.UpdateReceipt(
            '0.1.0',
            '0.2.0',
            '1.0s',
            host_rc=0,
            restarted=False,
            ok=True,
            remains_disabled=True,
        ))

    assert ('Disabled', 'run `daecore enable` when ready') in panel.call_args.args[1]


def test_final_failure_names_every_unfinished_step() -> None:
    issues = update_receipt.CompletionIssues(
        host_rc=5,
        launcher_error='launcher failed',
        migration_error='migration failed',
        intent_error='intent failed',
        state_error='state failed',
    )

    assert issues.detail() == (
        'Daecore was installed, but setup did not finish: agent connections, '
        'the Daecore command, stored data, health-check settings, '
        'the installed-version record'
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
    from daecore.cli.commands.update.screen import UpdateScreen
    from daecore.term import live_region
    from daecore.term.live_region import _active_lifecycle_flow

    output = _InteractiveStream()
    monkeypatch.setattr(sys, 'stdout', output)
    monkeypatch.setenv('NO_COLOR', '')
    with UpdateScreen() as screen:
        checking = _active_lifecycle_flow(output)
        assert any('Checking the installed version' in row for row in redrawn(output))
        flow = screen.begin('Updating from the published package')
        assert checking.finished and not any('Checking the installed version' in row for row in redrawn(output))
        flow.stage('apply', 'Installing the updated runtime')
        assert any('Installing the updated runtime...' in row for row in redrawn(output))
        flow.finish('complete')
    assert _active_lifecycle_flow(output) is None
    assert not live_region._LIVE_STREAMS


@pytest.mark.parametrize('code, closing', [
    (0, 'Update finished without a final check'), (1, 'Update stopped before it finished; see the error above'),
])
def test_a_step_that_left_the_screen_open_is_closed_with_what_its_exit_code_says(monkeypatch, code, closing):
    from daecore.cli.commands.update.screen import UpdateScreen
    from tests.term.streams import Utf8Pipe

    out = Utf8Pipe()
    monkeypatch.setattr(sys, 'stdout', out)
    with UpdateScreen() as screen:
        screen.begin('Updating from the published package')
        screen.settle(code)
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


def test_a_rebuild_the_new_version_needs_is_handed_to_the_background() -> None:
    with mock.patch.object(term, 'brand_panel') as panel, mock.patch.object(term, 'summary'):
        update_receipt.render_receipt(update_receipt.UpdateReceipt(
            '0.1.0',
            '0.2.0',
            '1.0s',
            host_rc=0,
            restarted=True,
            ok=True,
            index_rebuild=('background', None),
        ))

    # Settings are queued, not observed work, so the receipt says queued and where to follow it.
    (label, text), (hint_label, hint) = panel.call_args.args[1][-2:]
    assert label == 'Workspace files'
    assert text.startswith('update queued') and text.endswith('Daecore applies it in the background')
    assert 'rebuilding' not in text
    assert (hint_label, hint) == ('', 'follow it with `daecore status --watch`')


def test_a_paused_rebuild_names_its_action_instead_of_promising_one() -> None:
    pause = {'detail': 'did not publish after 3 attempts', 'required_action': 'run `daecore sync` to retry'}
    with (mock.patch.object(term, 'brand_panel') as panel, mock.patch.object(term, 'summary'),
          mock.patch.object(term, 'step') as step):
        update_receipt.render_receipt(update_receipt.UpdateReceipt(
            '0.1.0',
            '0.2.0',
            '1.0s',
            host_rc=0,
            restarted=True,
            ok=True,
            index_rebuild=('paused', pause),
        ))

    assert all(row[0] != 'Workspace files' for row in panel.call_args.args[1])
    step.assert_called_once_with('warn', 'Index rebuild paused', detail='did not publish after 3 attempts',
                                 fix='run `daecore sync` to retry', stream=sys.stdout)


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
    (True, False, 'Previous installation restored · Daecore is running it again'),
    (False, True, 'Previous installation restored · Daecore stays disabled until `daecore enable`'),
    (False, False, 'Previous installation restored · Daecore did not restart; `daecore restart` starts it'),
])
def test_a_restored_update_says_how_daecore_was_left_without_a_second_fix(restarted, disabled, note) -> None:
    # The failing step already closed with the one fix; resuming Daecore is not part of it.
    from types import SimpleNamespace

    from tests.term.streams import Utf8Pipe

    out = Utf8Pipe()
    with mock.patch.object(sys, 'stdout', out), mock.patch.object(sys, 'stderr', out), \
            term.lifecycle('Updating from C:/source', stream=out) as flow:
        update_receipt.render_activation_problem(
            SimpleNamespace(status='failed-restored', notes=(), daemon_restarted=restarted),
            flow=flow, remains_disabled=disabled)
    shown = ' '.join(out.getvalue().split())
    assert 'fix:' not in shown
    assert ' '.join(note.split()) in shown
