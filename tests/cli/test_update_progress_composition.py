"""Terminal ownership when update composes child Daecore commands."""
from __future__ import annotations

import contextlib
import io
import subprocess
import sys
from unittest import mock

from daecore.cli import update_commands as update


class _InteractiveStream(io.StringIO):
    encoding = 'utf-8'

    def isatty(self) -> bool:
        return True


def test_source_build_hash_is_hidden_from_the_human_receipt() -> None:
    output = _InteractiveStream()
    source_build = '0.2.0+src' + ('a' * 64)

    with mock.patch.object(update.sys, 'stdout', output):
        update._update_receipt(
            '0.2.0',
            source_build,
            '1m 10s',
            host_rc=0,
            restarted=True,
            ok=True,
        )

    rendered = output.getvalue()
    assert '+src' not in rendered
    assert 'a' * 16 not in rendered
    assert '0.2.0' in rendered
    assert 'D A E C' not in rendered
    assert rendered.count('Daecore is updated') == 1


def test_model_preparation_names_the_work_after_download(monkeypatch):
    import threading
    from types import SimpleNamespace

    from daecore.cli.models_commands import _staging_note
    from daecore.inference.model import assets

    class OneTick:
        def __init__(self):
            self.calls = 0

        def wait(self, _seconds):
            self.calls += 1
            return self.calls > 1

        def is_set(self):
            return False

    notes = []
    bundle = SimpleNamespace(artifacts=(), dir=lambda: 'unused')
    monkeypatch.setattr(assets, 'expected_download_bytes', lambda _: 100)
    monkeypatch.setattr(assets, 'bundle_staging_dir', lambda _: 'unused')
    monkeypatch.setattr(assets, 'bundle_staging_bytes', lambda _: 100)
    _staging_note(SimpleNamespace(set_note=notes.append), bundle, OneTick(), threading.Lock())
    assert notes == ['Checking files and running a model test']


def test_disabled_update_receipt_names_the_enable_boundary() -> None:
    with mock.patch.object(update.term, 'panel') as panel, mock.patch.object(
        update.term, 'summary',
    ):
        update._update_receipt(
            '0.1.0', '0.2.0', '1.0s',
            host_rc=0, restarted=False, ok=True, remains_disabled=True,
        )

    assert ('daemon', 'remains stopped until `daecore enable`') in (
        panel.call_args.args[1]
    )


def test_final_failure_names_every_unfinished_step() -> None:
    detail = update._unfinished_update_detail(
        host_rc=5,
        launcher_error='launcher failed',
        migration_error='migration failed',
        intent_error='intent failed',
        state_error='state failed',
    )

    assert detail == (
        'Daecore was installed, but setup did not finish: agent connections, '
        'the Daecore command, stored data, health-check settings, '
        'the installed-version record'
    )


def test_only_the_installation_fence_keeps_the_daemon_down() -> None:
    with mock.patch(
        'daecore.sentinel.lifecycle.sentinel_state', return_value='disabled',
    ) as state:
        assert update._installation_fenced_for_update() is True
    state.assert_called_once_with(scope='user')

    with mock.patch(
        'daecore.sentinel.lifecycle.sentinel_state', return_value='enabled',
    ):
        assert update._installation_fenced_for_update() is False


def test_unreadable_installation_fence_keeps_the_daemon_down() -> None:
    with mock.patch(
        'daecore.sentinel.lifecycle.sentinel_state', return_value='indeterminate',
    ):
        assert update._installation_fenced_for_update() is True


def test_streaming_child_suspends_the_outer_update_row() -> None:
    # Interactive migration prompts cannot be captured. They may stream, but
    # only after the outer lifecycle row has released the console.
    entered = []

    @contextlib.contextmanager
    def _suspended(*, stream=None):
        entered.append(stream)
        yield

    completed = subprocess.CompletedProcess(['child'], 0)
    with mock.patch.object(
        update.term, 'suspend_live_output', side_effect=_suspended,
    ), mock.patch.object(update.subprocess, 'run', return_value=completed):
        rc = update._run(['child'], check=False, quiet=False)

    assert rc == 0
    assert entered == [sys.stdout]
