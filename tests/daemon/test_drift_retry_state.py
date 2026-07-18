"""Durable per-rule retry/backoff state helpers."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from daecore.daemon import drift_state as ds

pytestmark = pytest.mark.usefixtures("control_plane_authority")


def test_backoff_is_exponential_and_capped():
    assert ds.next_backoff_seconds(0) == 0.0
    assert ds.next_backoff_seconds(1) == 60.0
    assert ds.next_backoff_seconds(2) == 120.0
    assert ds.next_backoff_seconds(3) == 240.0
    assert ds.next_backoff_seconds(100) == ds._BACKOFF_CAP_SEC  # capped at 24h


def test_record_rule_failure_is_pure_and_increments():
    rf: dict = {}
    now = datetime(2026, 7, 12, tzinfo=UTC).isoformat()
    rf1 = ds.record_rule_failure(rf, 'schema', 'boom', now_iso=now)
    assert rf == {}  # input not mutated
    assert rf1['schema']['attempts'] == 1
    assert rf1['schema']['last_error'] == 'boom'
    assert 'next_eligible_at' in rf1['schema']
    rf2 = ds.record_rule_failure(rf1, 'schema', 'boom2', now_iso=now)
    assert rf2['schema']['attempts'] == 2
    assert rf2['schema']['last_error'] == 'boom2'


def test_clear_rule_failure():
    rf = {'schema': {'attempts': 1, 'last_error': 'x', 'next_eligible_at': 'y'}}
    assert ds.clear_rule_failure(rf, 'schema') == {}
    assert ds.clear_rule_failure({}, 'schema') == {}  # absent → no-op


def test_eligibility_gates_on_backoff_and_cap():
    assert ds.rule_is_eligible({}, 'schema') is True  # no record → eligible
    future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    assert ds.rule_is_eligible(
        {'schema': {'attempts': 1, 'next_eligible_at': future}}, 'schema',
    ) is False  # still backing off
    past = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    assert ds.rule_is_eligible(
        {'schema': {'attempts': 1, 'next_eligible_at': past}}, 'schema',
    ) is True  # backoff elapsed
    assert ds.rule_is_eligible(
        {'schema': {'attempts': ds.RULE_FAILURE_ATTEMPTS_CAP, 'next_eligible_at': past}},
        'schema',
    ) is False  # retry cap reached — needs an operator reconcile to clear


def test_eligibility_accepts_legacy_naive_utc_deadlines():
    future = (datetime.now(UTC) + timedelta(hours=1)).replace(tzinfo=None).isoformat()
    past = (datetime.now(UTC) - timedelta(hours=1)).replace(tzinfo=None).isoformat()

    assert ds.rule_is_eligible(
        {'schema': {'attempts': 1, 'next_eligible_at': future}}, 'schema',
    ) is False
    assert ds.rule_is_eligible(
        {'schema': {'attempts': 1, 'next_eligible_at': past}}, 'schema',
    ) is True


# --- Retry-state persistence: its OWN single-writer file, not the snapshot ---


def test_rule_failures_round_trip(tmp_path):
    p = tmp_path / 'reconcile-failures.json'
    failures = {'schema': {'attempts': 2, 'last_error': 'boom', 'next_eligible_at': 'z'}}
    assert ds.write_rule_failures(failures, p) is True
    assert ds.read_rule_failures(p) == failures


def test_read_rule_failures_tolerant_of_absence_and_corruption(tmp_path):
    assert ds.read_rule_failures(tmp_path / 'nope.json') == {}  # absent → empty
    bad = tmp_path / 'bad.json'
    bad.write_text('{not json', encoding='utf-8')
    assert ds.read_rule_failures(bad) == {}                      # unparseable → empty
    mixed = tmp_path / 'mixed.json'
    mixed.write_text('{"schema": {"attempts": 1}, "junk": 7}', encoding='utf-8')
    assert ds.read_rule_failures(mixed) == {'schema': {'attempts': 1}}  # drop non-dict rows


def test_drift_state_readers_tolerate_invalid_utf8(tmp_path):
    snapshot = tmp_path / 'drift-state.json'
    failures = tmp_path / 'reconcile-failures.json'
    snapshot.write_bytes(b'\xff\xfe')
    failures.write_bytes(b'\xff\xfe')

    assert ds.read_snapshot(snapshot) is None
    assert ds.read_rule_failures(failures) == {}


def test_write_rule_failures_empty_map_durably_clears(tmp_path):
    p = tmp_path / 'reconcile-failures.json'
    ds.write_rule_failures({'schema': {'attempts': 1}}, p)
    assert ds.write_rule_failures({}, p) is True   # clearing the last failure persists {}
    assert ds.read_rule_failures(p) == {}


def test_write_rule_failures_refuses_missing_home(tmp_path):
    missing = tmp_path / 'no-such-home' / 'reconcile-failures.json'
    assert ds.write_rule_failures({'schema': {'attempts': 1}}, missing) is False
    assert not missing.exists()                    # never provisions the home


def test_snapshot_no_longer_carries_rule_failures():
    # Retry state moved to its own file; the detection snapshot must not
    # round-trip it (a detection write would clobber a pending failure).
    snap = ds.DriftSnapshot(captured_at='2026-07-12T00:00:00+00:00', source='daemon')
    assert 'rule_failures' not in snap.to_dict()
    assert not hasattr(snap, 'rule_failures')
