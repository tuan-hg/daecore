"""Tests for `daecore runtime` -- rollback rendering + version inventory.

The rollback verb is a thin adapter over the activation owner: it renders the
lifecycle rail, forwards a notifier, and turns one typed `ActivationOutcome`
into operator output and an exit code. These cases pin that translation for
every outcome shape the owner can return -- especially the three failure
classes, which must stay visibly distinct (a refused precondition, a failure
the owner already restored, and a failure whose restoration did not complete).
The transaction itself is covered against the owner in
tests/daemon/test_runtime_profile_restore.py. The versions verb's directory
listing, annotation, and history rendering are covered here too, plus a
semconv round-trip for the `update.rollback` daemon event.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.usefixtures('runtime_replacement_authority')

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.cli import exit_codes  # noqa: E402
from daecore.cli import runtime_commands as rtc  # noqa: E402
from daecore.daemon import activation  # noqa: E402


def _pin_pointers(monkeypatch, *, current=None, rollback_target=None):
    """Fix what the verb reads before and around the owner call."""
    monkeypatch.setattr(rtc.runtime, 'current_target', lambda: current)
    monkeypatch.setattr(
        rtc.runtime, 'health',
        lambda: SimpleNamespace(
            has_rollback=rollback_target is not None,
            rollback_target=rollback_target,
        ),
    )


def _pin_outcome(monkeypatch, outcome, *, notify_calls=None):
    """Answer the owner call with one typed outcome, capturing the notifier."""
    def _rollback(*, notify=None, **_kwargs):
        if notify_calls is not None:
            notify_calls.append(notify)
            notify('stage', 'Stopping daemon', 'proving shutdown before the flip')
            notify('warn', 'activation rollback', 'verification failed')
        return outcome

    monkeypatch.setattr(activation, 'rollback_to_recorded_predecessor', _rollback)


def test_rollback_renders_both_sides_of_a_committed_flip(monkeypatch, capsys):
    old = Path('/runtime/daecore-1.1.0')       # active before the call
    restored = Path('/runtime/daecore-1.0.0')  # the owner's committed target
    notifiers: list = []

    _pin_pointers(monkeypatch, current=old, rollback_target=restored)
    _pin_outcome(
        monkeypatch,
        activation.ActivationOutcome(
            status='committed',
            detail='active pointer restored to daecore-1.0.0',
            target_dir=restored,
            daemon_restarted=True,
        ),
        notify_calls=notifiers,
    )
    monkeypatch.setattr(rtc.update_commands, '_installed_version', lambda p: '1.0.0')

    result = rtc.cmd_runtime_rollback(SimpleNamespace())

    assert result == exit_codes.OK
    # The owner receives a notifier. Stage kinds advance the lifecycle rail
    # (silent off a TTY); every other kind renders as a visible step.
    assert len(notifiers) == 1
    out = capsys.readouterr().out
    assert 'activation rollback' in out
    assert 'verification failed' in out
    assert 'Stopping daemon' not in out
    # The two path sides describe DIFFERENT states: what was restored, and
    # what was active immediately before the flip.
    assert 'daecore-1.0.0 (1.0.0)' in out
    assert 'daecore-1.1.0' in out
    assert 'restarted on restored runtime' in out
    assert out.count('lifecycle: Runtime rollback') == 1
    assert out.count('  Success! —') == 1


def test_rollback_reports_a_deferred_daemon_when_none_was_restarted(
    monkeypatch, capsys,
):
    restored = Path('/runtime/daecore-1.0.0')

    _pin_pointers(monkeypatch, current=None, rollback_target=restored)
    _pin_outcome(
        monkeypatch,
        activation.ActivationOutcome(
            status='committed',
            detail='active pointer restored to daecore-1.0.0',
            target_dir=restored,
            daemon_restarted=False,
        ),
    )
    # The version probe is best-effort; a broken install must not swallow the
    # committed result.
    monkeypatch.setattr(rtc.update_commands, '_installed_version', lambda p: None)

    result = rtc.cmd_runtime_rollback(SimpleNamespace())

    assert result == exit_codes.OK
    out = capsys.readouterr().out
    # Both a failed version probe and an unreadable current pointer render as
    # 'unknown' rather than dropping their row.
    assert 'daecore-1.0.0 (unknown)' in out
    assert out.count('unknown') == 2
    assert 'relaunches on next tool call' in out
    assert 'restart deferred' in out
    assert 'restarted on restored runtime' not in out


def test_rollback_refusal_fails_and_points_at_update(monkeypatch, capsys):
    _pin_pointers(monkeypatch, current=None, rollback_target=None)
    _pin_outcome(
        monkeypatch,
        activation.ActivationOutcome(
            status='refused-state',
            detail='no rollback target is recorded; run `daecore update`',
        ),
    )

    result = rtc.cmd_runtime_rollback(SimpleNamespace())

    assert result == exit_codes.FAILED
    err = capsys.readouterr().err
    assert 'runtime rollback did not complete' in err
    assert 'no rollback target' in err
    assert 'fix: daecore update' in err
    assert 'automatic restoration is incomplete' not in err


def test_rollback_restored_failure_reports_notes_without_a_repair_hint(
    monkeypatch, capsys,
):
    # The owner already put the previous pair back, so there is nothing for
    # the operator to repair -- offering a fix command here would invent work.
    _pin_pointers(monkeypatch, current=Path('/runtime/daecore-1.1.0'))
    _pin_outcome(
        monkeypatch,
        activation.ActivationOutcome(
            status='failed-restored',
            detail=(
                'verified startup did not succeed; the exact previous runtime '
                'and profile record are active again'
            ),
            notes=('the restored daemon did not verify its profile state',),
        ),
    )

    result = rtc.cmd_runtime_rollback(SimpleNamespace())

    assert result == exit_codes.FAILED
    err = capsys.readouterr().err
    assert 'runtime rollback did not complete' in err
    assert 'the restored daemon did not verify its profile state' in err
    assert 'automatic restoration is incomplete' not in err
    assert 'fix:' not in err


def test_rollback_incomplete_restoration_renders_a_distinct_failure(
    monkeypatch, capsys,
):
    # An unfinished restoration is not an ordinary failure: state is neither
    # the old pair nor the new one, so it gets its own headline and both
    # recovery commands.
    _pin_pointers(monkeypatch, current=Path('/runtime/daecore-1.1.0'))
    _pin_outcome(
        monkeypatch,
        activation.ActivationOutcome(
            status='restoration-failed',
            detail=(
                'automatic restoration could not complete; the transition '
                'journal was preserved'
            ),
            notes=('the candidate daemon could not be stopped',),
        ),
    )

    result = rtc.cmd_runtime_rollback(SimpleNamespace())

    assert result == exit_codes.FAILED
    err = capsys.readouterr().err
    assert 'rollback failed and automatic restoration is incomplete' in err
    assert 'the candidate daemon could not be stopped' in err
    assert 'fix: daecore update' in err
    assert 'fix: daecore doctor' in err
    assert 'runtime rollback did not complete' not in err


# --- cmd_runtime_versions -------------------------------------------------------

def test_versions_lists_dirs_annotates_current_and_rollback_excludes_gc_tmp_and_shows_history(
    tmp_path, monkeypatch, capsys,
):
    root = tmp_path / 'runtime'
    root.mkdir()
    current_dir = root / 'daecore-1.2.0'
    current_dir.mkdir()
    rollback_dir = root / 'daecore-1.1.0'
    rollback_dir.mkdir()
    older_dir = root / 'daecore-1.0.0'
    older_dir.mkdir()
    gc_tmp_dir = root / 'daecore-0.9.0.gc-tmp'
    gc_tmp_dir.mkdir()

    now = time.time()
    os.utime(older_dir, (now - 30, now - 30))
    os.utime(rollback_dir, (now - 20, now - 20))
    os.utime(current_dir, (now - 10, now - 10))
    os.utime(gc_tmp_dir, (now, now))

    history = [
        {
            'kind': 'update.installed',
            'timestamp': '2026-01-01T00:00:00+00:00',
            'target_version': '1.2.0',
        },
    ]

    monkeypatch.setattr(rtc, 'default_runtime_root', lambda: root)
    monkeypatch.setattr(rtc.runtime, 'current_target', lambda: current_dir)
    monkeypatch.setattr(
        rtc.runtime, 'health', lambda: SimpleNamespace(rollback_target=rollback_dir),
    )
    monkeypatch.setattr(
        rtc.update_commands, '_installed_version',
        lambda p: p.name.removeprefix('daecore-'),
    )
    monkeypatch.setattr(rtc, 'read_update_history', lambda **kw: history)

    result = rtc.cmd_runtime_versions(SimpleNamespace())

    assert result == exit_codes.OK
    out = capsys.readouterr().out
    assert 'daecore-1.2.0' in out
    assert 'current' in out
    assert 'daecore-1.1.0' in out
    assert 'rollback' in out
    assert 'daecore-1.0.0' in out
    assert 'gc-tmp' not in out
    assert 'update.installed' in out
    assert '1.2.0' in out
    # Newest-first by mtime.
    assert out.index('daecore-1.2.0') < out.index('daecore-1.1.0') < out.index('daecore-1.0.0')


def test_versions_handles_missing_runtime_root(tmp_path, monkeypatch, capsys):
    missing_root = tmp_path / 'no-such-runtime-dir'
    monkeypatch.setattr(rtc, 'default_runtime_root', lambda: missing_root)
    monkeypatch.setattr(rtc.runtime, 'current_target', lambda: None)
    monkeypatch.setattr(rtc.runtime, 'health', lambda: SimpleNamespace(rollback_target=None))
    monkeypatch.setattr(rtc, 'read_update_history', lambda **kw: [])

    result = rtc.cmd_runtime_versions(SimpleNamespace())

    assert result == exit_codes.OK
    out = capsys.readouterr().out
    assert 'no installed runtime targets found' in out


def test_versions_deduplicates_equal_target_and_current_versions(
    tmp_path, monkeypatch, capsys,
):
    root = tmp_path / 'runtime'
    root.mkdir()
    monkeypatch.setattr(rtc, 'default_runtime_root', lambda: root)
    monkeypatch.setattr(rtc.runtime, 'current_target', lambda: None)
    monkeypatch.setattr(rtc.runtime, 'health', lambda: SimpleNamespace(rollback_target=None))
    monkeypatch.setattr(
        rtc,
        'read_update_history',
        lambda **kw: [{
            'kind': 'update.installed',
            'target_version': '1.2.0',
            'current_version': '1.2.0',
        }],
    )

    result = rtc.cmd_runtime_versions(SimpleNamespace())

    assert result == exit_codes.OK
    assert capsys.readouterr().out.count('1.2.0') == 1


# --- semconv round-trip for update.rollback -------------------------------------

def test_update_rollback_event_is_registered_and_round_trips(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.observability.event_log import append_daemon_event

    ok = append_daemon_event(
        'update.rollback', 'info',
        target_version='x', target_dir='y', prior_dir='z',
    )

    assert ok is True
    events_path = tmp_path / 'daemon_events.jsonl'
    assert events_path.exists()
    assert 'update.rollback' in events_path.read_text(encoding='utf-8')


def test_update_rollback_event_allows_null_target_version(tmp_path, monkeypatch):
    # target_version is registered NULLABLE_STR, and the owner emits this
    # event with target_version=None on every rollback -- the null case is
    # the only case. A required non-nullable STR would silently drop the
    # event outright (the semconv trap append_daemon_event's docs warn about).
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.observability.event_log import append_daemon_event

    ok = append_daemon_event(
        'update.rollback', 'info',
        target_version=None, target_dir='y', prior_dir='z',
    )

    assert ok is True
