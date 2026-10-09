"""Retry estimates consume measured local intervals, not a default duration."""
from __future__ import annotations

import json

import pytest

from daecore.daemon.maintenance import events


@pytest.fixture
def measured(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    # Exercise the existing producer and its actual content-free event format.
    with monkeypatch.context() as clock:
        ticks = iter((0.0, 7.0, 76.0, 136.0, 166.0, 180.0, 189.1))
        clock.setattr(events.time, 'perf_counter', lambda: next(ticks))
        with events.measure_update_phases('fence_entry', update_id='measured-update') as advance:
            advance('fence_to_checkpoint_manifest')
            advance('manifest_to_cutover')
            advance('cutover_to_reopen')
        # Production's restart has its own timer after verification and cleanup.
        # The estimate sums measured work without inventing time for that gap.
        with events.measure_update_phases('restart', update_id='measured-update'):
            pass
    rows = [json.loads(line) for line in (tmp_path / 'daemon_events.jsonl').read_text().splitlines()]
    return rows, {'id': 'measured-update', 'status': 'committed', 'daemon_restarted': True}


def test_retry_hint_uses_the_complete_matching_measurement_and_elapsed_time(measured):
    rows, result = measured
    assert events.measured_update_retry_seconds(rows, result) == 176
    assert events.measured_update_retry_seconds(rows, result, elapsed_sec=70) == 106
    assert events.measured_update_retry_seconds(rows, result, elapsed_sec=200) == 1
    unrelated = [dict(row, update_id='another-update', duration_ms=900000) for row in rows]
    assert events.measured_update_retry_seconds([*rows, *unrelated], result) == 176


@pytest.mark.parametrize('missing', range(5))
def test_no_measurement_is_invented_for_a_missing_phase(measured, missing):
    rows, result = measured
    assert events.measured_update_retry_seconds(rows[:missing] + rows[missing + 1:], result) is None


@pytest.mark.parametrize('phase', ['recovery_convergence', 'future_phase', None, [], True])
def test_other_phase_sequences_cannot_supply_an_ordinary_update_estimate(measured, phase):
    rows, result = measured
    extra = dict(rows[0], phase=phase, duration_ms=900000)
    assert events.measured_update_retry_seconds([*rows, extra], result) is None


@pytest.mark.parametrize('status', ['committed-incomplete', 'failed-restored', 'restoration-failed', None])
def test_failed_intervals_are_not_successful_update_samples(measured, status):
    rows, result = measured
    assert events.measured_update_retry_seconds(rows, dict(result, status=status)) is None


@pytest.mark.parametrize('value', [None, True, -1, '100', float('nan'), float('inf'), 10 ** 400])
def test_damaged_duration_disables_the_estimate(measured, value):
    rows, result = measured
    rows[0]['duration_ms'] = value
    assert events.measured_update_retry_seconds(rows, result) is None


def test_duplicate_or_zero_only_evidence_is_not_a_complete_sample(measured):
    rows, result = measured
    assert events.measured_update_retry_seconds([*rows, rows[0]], result) is None
    assert events.measured_update_retry_seconds([dict(row, duration_ms=0) for row in rows], result) is None
    assert events.measured_update_retry_seconds(rows, dict(result, daemon_restarted=False)) is None
    assert events.measured_update_retry_seconds(rows, dict(result, id='missing-update')) is None


@pytest.mark.parametrize('elapsed', [True, -1, '1', float('nan'), float('inf'), 10 ** 400])
def test_bad_elapsed_time_cannot_invent_a_retry_estimate(measured, elapsed):
    rows, result = measured
    assert events.measured_update_retry_seconds(rows, result, elapsed_sec=elapsed) is None


def test_empty_or_malformed_receipts_cannot_enable_the_window(measured):
    rows, _ = measured
    for result in (None, {}, [], {'id': True, 'status': 'committed', 'daemon_restarted': True}):
        assert events.measured_update_retry_seconds(rows, result) is None
