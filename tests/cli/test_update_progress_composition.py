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
    assert rendered.count('runtime updated') == 1


def test_data_migration_child_does_not_render_a_second_lifecycle() -> None:
    # `update` already owns the terminal's one live row. A child refresh that
    # inherits the terminal would open its own "Index refresh" rail and both
    # processes would repaint the same console.
    output = io.StringIO()
    calls = []

    def _child(command, **kwargs):
        calls.append((command, kwargs))
        if not kwargs.get('quiet', False):
            print('lifecycle: Index refresh')
        return 0

    with contextlib.redirect_stdout(output), mock.patch.object(
        update, '_run', side_effect=_child,
    ), mock.patch.object(update, '_remaining_reconcile_rules', return_value=[]):
        ok, error = update._converge_data_migrations(
            'C:/runtime/daecore.exe',
            'C:/workspace',
            [update._ReconcileAction('schema', ('refresh', '--all'))],
            expected_version=None,
        )

    assert ok is True
    assert error is None
    assert output.getvalue() == ''
    assert calls
    assert all(kwargs['quiet'] for _, kwargs in calls)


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
