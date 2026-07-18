"""Tests for `daecore runtime` -- rollback + version inventory.

Covers the router dispatch, the rollback verb's precondition/failure/success
paths (including the semantic distinction between the version rolled back TO
and the version rolled back FROM -- `daemon.runtime.rollback`'s return value
equals the post-rollback current target, so the FROM side must be captured
separately or the event's two path fields collapse to the same value), the
versions verb's directory listing + annotation + history rendering, and a
semconv round-trip for the `update.rollback` daemon event this module
registers.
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

# --- cmd_runtime (router) -----------------------------------------------------

def test_router_dispatches_to_runtime_func():
    calls = []

    def _fake(args):
        calls.append(args)
        return 42

    ns = SimpleNamespace(runtime_func=_fake)
    assert rtc.cmd_runtime(ns) == 42
    assert calls == [ns]


# --- cmd_runtime_rollback ------------------------------------------------------

def test_rollback_precondition_fails_with_no_rollback_target(monkeypatch, capsys):
    monkeypatch.setattr(rtc.runtime, 'health', lambda: SimpleNamespace(has_rollback=False))
    stop_calls = []
    monkeypatch.setattr(rtc.update_commands, '_stop_daemon', lambda: stop_calls.append(1))

    result = rtc.cmd_runtime_rollback(SimpleNamespace())

    assert result == exit_codes.FAILED
    assert stop_calls == []
    err = capsys.readouterr().err
    assert 'no rollback target' in err
    assert 'daecore update' in err


def test_rollback_returning_none_fails_even_when_health_reports_rollback(monkeypatch):
    # A TOCTOU edge case: health() saw a valid rollback marker, but
    # runtime.rollback() itself came back empty-handed (marker vanished,
    # sandbox check failed, or the target disappeared between the two reads).
    monkeypatch.setattr(rtc.runtime, 'health', lambda: SimpleNamespace(has_rollback=True))
    monkeypatch.setattr(rtc.update_commands, '_stop_daemon', lambda: True)
    monkeypatch.setattr(rtc.runtime, 'current_target', lambda: Path('/runtime/daecore-1.0.0'))
    monkeypatch.setattr(rtc.runtime, 'rollback', lambda: None)

    result = rtc.cmd_runtime_rollback(SimpleNamespace())

    assert result == exit_codes.FAILED


def test_successful_rollback_stops_daemon_emits_distinct_event_and_restarts(
    monkeypatch, capsys,
):
    old = Path('/runtime/daecore-1.1.0')       # active before this call: rolled back FROM
    restored = Path('/runtime/daecore-1.0.0')  # runtime.rollback()'s return: rolled back TO

    stop_calls = []
    run_calls = []
    emitted = {}

    monkeypatch.setattr(rtc.runtime, 'health', lambda: SimpleNamespace(has_rollback=True))
    monkeypatch.setattr(
        rtc.update_commands, '_stop_daemon',
        lambda: (stop_calls.append(1), True)[1],
    )
    monkeypatch.setattr(rtc.runtime, 'current_target', lambda: old)
    monkeypatch.setattr(rtc.runtime, 'rollback', lambda: restored)
    monkeypatch.setattr(rtc.update_commands, '_installed_version', lambda p: '1.0.0')

    def _fake_emit(kind, level, **fields):
        emitted['kind'] = kind
        emitted['level'] = level
        emitted.update(fields)
        return True

    monkeypatch.setattr('daecore.observability.event_log.append_daemon_event', _fake_emit)
    monkeypatch.setattr(
        rtc.update_commands, '_run',
        lambda cmd, **kw: (run_calls.append((cmd, kw)), 0)[1],
    )

    result = rtc.cmd_runtime_rollback(SimpleNamespace())

    assert result == exit_codes.OK
    assert stop_calls == [1]
    # The two path fields must describe DIFFERENT states: target_dir is what
    # we rolled back TO (runtime.rollback()'s return), prior_dir is what was
    # active immediately before this call (captured ahead of the flip).
    # Naively reusing runtime.rollback()'s return for both -- easy to do,
    # since it equals the post-rollback current_target() too -- would
    # collapse them to the same value.
    assert emitted['kind'] == 'update.rollback'
    assert emitted['level'] == 'info'
    assert emitted['target_version'] == '1.0.0'
    assert emitted['target_dir'] == str(restored)
    assert emitted['prior_dir'] == str(old)
    assert emitted['target_dir'] != emitted['prior_dir']
    assert len(run_calls) == 1
    restart_cmd, restart_kwargs = run_calls[0]
    assert restart_cmd[-1] == 'restart'
    assert restart_kwargs.get('check') is False
    rendered = capsys.readouterr().out
    assert rendered.count('lifecycle: daecore runtime rollback') == 1
    assert rendered.count('  Success! —') == 1


def test_rollback_version_probe_failure_still_emits_event(monkeypatch):
    # _installed_version is best-effort and can return None (a broken/partial
    # install in the restored dir); the event must still land, not be skipped.
    old = Path('/runtime/daecore-1.1.0')
    restored = Path('/runtime/daecore-1.0.0')
    emitted = {}

    monkeypatch.setattr(rtc.runtime, 'health', lambda: SimpleNamespace(has_rollback=True))
    monkeypatch.setattr(rtc.update_commands, '_stop_daemon', lambda: True)
    monkeypatch.setattr(rtc.runtime, 'current_target', lambda: old)
    monkeypatch.setattr(rtc.runtime, 'rollback', lambda: restored)
    monkeypatch.setattr(rtc.update_commands, '_installed_version', lambda p: None)
    monkeypatch.setattr(
        'daecore.observability.event_log.append_daemon_event',
        lambda kind, level, **f: (emitted.update({'kind': kind, **f}), True)[1],
    )
    monkeypatch.setattr(rtc.update_commands, '_run', lambda cmd, **kw: 0)

    result = rtc.cmd_runtime_rollback(SimpleNamespace())

    assert result == exit_codes.OK
    assert emitted['kind'] == 'update.rollback'
    assert emitted['target_version'] is None


def test_rollback_restart_failure_is_reported_as_deferred(monkeypatch, capsys):
    old = Path('/runtime/daecore-1.1.0')
    restored = Path('/runtime/daecore-1.0.0')

    monkeypatch.setattr(rtc.runtime, 'health', lambda: SimpleNamespace(has_rollback=True))
    monkeypatch.setattr(rtc.update_commands, '_stop_daemon', lambda: True)
    monkeypatch.setattr(rtc.runtime, 'current_target', lambda: old)
    monkeypatch.setattr(rtc.runtime, 'rollback', lambda: restored)
    monkeypatch.setattr(rtc.update_commands, '_installed_version', lambda p: '1.0.0')
    monkeypatch.setattr(
        'daecore.observability.event_log.append_daemon_event',
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(rtc.update_commands, '_run', lambda cmd, **kw: 1)

    result = rtc.cmd_runtime_rollback(SimpleNamespace())

    assert result == exit_codes.OK
    out = capsys.readouterr().out
    assert 'daemon restart deferred' in out
    assert 'relaunches on next tool call' in out
    assert 'daecore restart' in out
    assert 'restarted on restored runtime' not in out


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
    # target_version is registered NULLABLE_STR because the version probe is
    # best-effort and can legitimately fail; a required non-nullable STR
    # would silently drop the event on exactly that path (the semconv trap
    # append_daemon_event's docs warn about).
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.observability.event_log import append_daemon_event

    ok = append_daemon_event(
        'update.rollback', 'info',
        target_version=None, target_dir='y', prior_dir='z',
    )

    assert ok is True
