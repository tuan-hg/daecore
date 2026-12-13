"""Update timings describe phase intervals; receipts alone decide outcomes."""
from __future__ import annotations

import json

import pytest

from daecore.daemon import runtime_install
from daecore.daemon.update import transaction as update_transaction
from daecore.observability.semconv import validate_event_record
from tests.daemon.test_update_transaction import installation as installation


def _durations(home):
    return [row for line in (home / 'daemon_events.jsonl').read_text(encoding='utf-8').splitlines()
            if (row := json.loads(line))['kind'] == 'update.phase_duration']


def test_update_records_the_fenced_checkpoint_cutover_and_reopen_intervals(request, monkeypatch):
    item = request.getfixturevalue("installation")
    update_transaction._execute(item.payload, item.directory)
    rows = _durations(item.home)
    assert [row['phase'] for row in rows] == [
        'fence_entry', 'fence_to_checkpoint_manifest', 'manifest_to_cutover', 'cutover_to_reopen',
    ]
    for row in rows:
        assert row['duration_ms'] >= 0
        assert row['update_id'] == item.payload['id']
        assert set(row) == {'timestamp', 'kind', 'level', 'phase', 'duration_ms', 'update_id'}
        assert validate_event_record('daemon_events', row, file='daemon_events.jsonl') == []
    result = json.loads((item.directory / 'result.json').read_bytes())
    assert result['status'] == 'committed'
    # The committed receipt keeps the same phases for the next update's read window.
    assert result['phase_durations_ms'] == {row['phase']: row['duration_ms'] for row in rows}
    steps = [row for line in (item.home / 'daemon_events.jsonl').read_text(encoding='utf-8').splitlines()
             if (row := json.loads(line))['kind'] == 'update.step_duration']
    # Cutover stops the paused old daemon and the reader is enrolled before data work: both are timed.
    assert {'checkpoint', 'preimage', 'preimage_digest', 'cutover', 'hardware', 'reader', 'data', 'activation',
            'verification'} <= {row['step'] for row in steps}
    details = {row['step']: row['duration_ms'] for row in steps if row['step'].startswith('checkpoint_')}
    assert set(details) == {'checkpoint_copy', 'checkpoint_pages', 'checkpoint_database',
                            'checkpoint_digests', 'checkpoint_ledger', 'checkpoint_other'}
    total, = [row['duration_ms'] for row in steps if row['step'] == 'checkpoint']
    assert sum(details.values()) == pytest.approx(total)
    for row in steps:
        assert row['update_id'] == item.payload['id'] and row['duration_ms'] >= 0
        assert validate_event_record('daemon_events', row, file='daemon_events.jsonl') == []


def test_failed_checkpoint_reports_only_work_so_far_and_restores_outer_timings(monkeypatch):
    from types import SimpleNamespace

    from daecore import stage_timings
    from daecore.daemon.maintenance import events

    recorded = []
    monkeypatch.setattr(events, 'emit_maintenance_event', lambda kind, **row: recorded.append(row))
    clock = iter([0., 1., 2., 4., 6., 7.])
    timer = SimpleNamespace(perf_counter=lambda: next(clock))
    monkeypatch.setattr(events, 'time', timer)
    monkeypatch.setattr(stage_timings, 'time', timer)
    outer = stage_timings.CallTimings(0.)
    with stage_timings.bind_timings(outer):
        with pytest.raises(OSError, match='copy failed'), events.measure_update_step('checkpoint', update_id='one'):
            with stage_timings.stage('copy'), stage_timings.stage('digests'):
                raise OSError('copy failed')
        assert stage_timings.current_timings() is outer
    assert {row['step']: row['duration_ms'] for row in recorded} == {
        'checkpoint': 7000., 'checkpoint_copy': 3000., 'checkpoint_digests': 2000., 'checkpoint_other': 2000.,
        'checkpoint_ledger': 0., 'checkpoint_pages': 0., 'checkpoint_database': 0.,
    }


@pytest.mark.parametrize('failed', [False, True])
def test_candidate_construction_records_duration_without_claiming_success(tmp_path, monkeypatch, failed):
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))

    def install(_path, _requirement):
        if failed:
            raise OSError('unavailable package source')

    result = runtime_install.install_side_by_side(
        target_version='0.2.0-test', runtime_root=home / 'runtime',
        create_venv=lambda path: path.mkdir(parents=True),
        pip_install=install, validate=lambda _path: None,
    )
    assert result.status == ('error' if failed else 'staged')
    rows = _durations(home)
    # Construction is timed as a whole and by its parts; a failed install is never validated.
    parts = ['candidate_venv', 'candidate_install', *([] if failed else ['candidate_validation'])]
    assert [row['phase'] for row in rows] == [*parts, 'candidate_build']
    assert all(row['duration_ms'] >= 0 and 'outcome' not in row for row in rows)


def test_interrupted_candidate_is_timed_and_the_original_error_survives(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    error = KeyboardInterrupt()

    def interrupted(_path):
        raise error

    with pytest.raises(KeyboardInterrupt) as caught:
        runtime_install.install_side_by_side(
            target_version='0.2.0-test', runtime_root=tmp_path / 'runtime',
            create_venv=interrupted, pip_install=lambda *_: None, validate=lambda _: None,
        )
    assert caught.value is error
    assert [row['phase'] for row in _durations(tmp_path)] == ['candidate_venv', 'candidate_build']


@pytest.mark.parametrize('error', [OSError('closed log'), ValueError('bad stream')])
def test_missing_timing_does_not_refuse_update_work(tmp_path, monkeypatch, error):
    from daecore.observability import event_log

    def unavailable(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(event_log, 'append_daemon_event', unavailable)
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    result = runtime_install.install_side_by_side(
        target_version='0.2.0-test', runtime_root=tmp_path / 'runtime',
        create_venv=lambda path: path.mkdir(parents=True),
        pip_install=lambda *_: None, validate=lambda _: None,
    )
    assert result.status == 'staged'


def test_manifest_boundary_precedes_verification_and_pruning(request, monkeypatch):
    from daecore.backup.checkpoint import verify as checkpoint_verify

    item = request.getfixturevalue('installation')
    original = checkpoint_verify.sha256_file
    seen = []

    def verify(*args, **kwargs):
        # The first interval ends at the sealed manifest, before the
        # independent read-back starts, not at the checkpoint call's return.
        rows = _durations(item.home)
        assert rows[-1]['phase'] == 'fence_to_checkpoint_manifest'
        seen.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(checkpoint_verify, 'sha256_file', verify)
    update_transaction._execute(item.payload, item.directory)
    assert seen
    assert json.loads((item.directory / 'result.json').read_bytes())['status'] == 'committed'
