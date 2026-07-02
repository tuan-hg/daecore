"""Monotonic observed_at + bi_temporal_skew_detected doctor signal."""
from __future__ import annotations

import types
from datetime import UTC, datetime
from pathlib import Path

from daecore.memory.schema import MemoryTier
from daecore.memory.store import MemoryStore

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )


def _store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(types.SimpleNamespace(memory_root=tmp_path))


def test_observed_at_never_regresses(tmp_path: Path) -> None:
    """Backdated observed_at clamps forward to the most-recent observed_at in the store."""
    store = _store(tmp_path)
    early = datetime(2026, 1, 1, tzinfo=UTC)
    late = datetime(2026, 5, 1, tzinfo=UTC)
    # First write at the late timestamp
    rec1 = _remember_typed(store, 'first', ['observation'], tier=MemoryTier.LONG, observed_at=late)
    # Second write with an earlier observed_at — must clamp forward
    rec2 = _remember_typed(store, 'second', ['observation'], tier=MemoryTier.LONG, observed_at=early)
    assert rec2.observed_at >= rec1.observed_at


def test_observed_at_monotonic_across_default_writes(tmp_path: Path) -> None:
    """When observed_at is not explicitly set, the default (now) is itself monotonic."""
    store = _store(tmp_path)
    rec1 = _remember_typed(store, 'first', ['observation'], tier=MemoryTier.LONG)
    rec2 = _remember_typed(store, 'second', ['observation'], tier=MemoryTier.LONG)
    assert rec2.observed_at >= rec1.observed_at


def test_skew_detected_when_valid_at_predates_observed_at(tmp_path: Path) -> None:
    """Source valid_at earlier than local observed_at flags the skew doctor signal."""
    store = _store(tmp_path)
    far_past = datetime(2020, 1, 1, tzinfo=UTC)
    rec = _remember_typed(
        store, 'restored', ['observation'],
        tier=MemoryTier.LONG, valid_at=far_past,
    )
    assert rec.valid_at < rec.observed_at
    # The skew signal must be raised; verify via the public doctor surface
    from daecore.doctor.remediation import has_bi_temporal_skew_detected
    assert has_bi_temporal_skew_detected(store) is True


def test_no_skew_when_valid_at_after_observed_at(tmp_path: Path) -> None:
    """Source valid_at AFTER local observed_at is fine (forward-time fact)."""
    store = _store(tmp_path)
    future = datetime(2099, 1, 1, tzinfo=UTC)
    rec = _remember_typed(
        store, 'forward', ['observation'],
        tier=MemoryTier.LONG, valid_at=future,
    )
    assert rec.valid_at > rec.observed_at
    from daecore.doctor.remediation import has_bi_temporal_skew_detected
    assert has_bi_temporal_skew_detected(store) is False


def test_no_skew_when_valid_at_not_set(tmp_path: Path) -> None:
    """Records without valid_at don't trigger the skew signal."""
    store = _store(tmp_path)
    rec = _remember_typed(store, 'no-valid-at', ['observation'], tier=MemoryTier.LONG)
    assert rec.valid_at is None
    from daecore.doctor.remediation import has_bi_temporal_skew_detected
    assert has_bi_temporal_skew_detected(store) is False


def test_skew_signal_persists_across_store_reopen(tmp_path: Path) -> None:
    """Skew signal survives a store close + reopen (durable across daemon restart)."""
    store1 = _store(tmp_path)
    _remember_typed(
        store1, 'restored', ['observation'],
        tier=MemoryTier.LONG, valid_at=datetime(2020, 1, 1, tzinfo=UTC),
    )
    # Simulate daemon restart by opening a fresh MemoryStore against the same root
    store2 = _store(tmp_path)
    from daecore.doctor.remediation import has_bi_temporal_skew_detected
    assert has_bi_temporal_skew_detected(store2) is True


# === Doctor CHECK side — pairs with the existing REMEDIATION_REGISTRY entry ===
#
# These tests pin the CHECK side of the bi_temporal_skew_detected signal so a
# doctor sweep surfaces the condition (without these, only the REMEDIATION
# entry exists and the sweep silently passes when skew is present).


def test_doctor_check_reports_skew_finding(tmp_path: Path) -> None:
    """``_check_bi_temporal_skew`` returns WARN when the store has a skewed record."""
    store = _store(tmp_path)
    _remember_typed(
        store, 'x', ['observation'],
        tier=MemoryTier.LONG, valid_at=datetime(2020, 1, 1, tzinfo=UTC),
    )
    cfg = types.SimpleNamespace(memory_root=tmp_path)

    from daecore.doctor.checks import _check_bi_temporal_skew
    _finding_1 = _check_bi_temporal_skew(cfg)
    name, status, msg = _finding_1.name, _finding_1.status, _finding_1.message
    assert name == 'bi_temporal_skew_detected'
    assert status == 'WARN'
    assert 'valid_at' in msg.lower() or 'observed_at' in msg.lower()


def test_doctor_check_no_finding_when_no_skew(tmp_path: Path) -> None:
    """``_check_bi_temporal_skew`` returns OK when no record carries the signal."""
    store = _store(tmp_path)
    _remember_typed(store, 'ok', ['observation'], tier=MemoryTier.LONG)
    cfg = types.SimpleNamespace(memory_root=tmp_path)

    from daecore.doctor.checks import _check_bi_temporal_skew
    _finding_2 = _check_bi_temporal_skew(cfg)
    name, status, _msg = _finding_2.name, _finding_2.status, _finding_2.message
    assert name == 'bi_temporal_skew_detected'
    assert status == 'OK'


def test_doctor_sweep_surfaces_bi_temporal_skew(tmp_path: Path) -> None:
    """End-to-end: ``run_all_checks`` returns the bi-temporal-skew finding.

    Without registry wiring this would silently pass; the row must appear
    with WARN status when the store has a skewed record.
    """
    store = _store(tmp_path)
    _remember_typed(
        store, 'restored', ['observation'],
        tier=MemoryTier.LONG, valid_at=datetime(2020, 1, 1, tzinfo=UTC),
    )
    cfg = types.SimpleNamespace(memory_root=tmp_path)

    from daecore.doctor.checks import CHECK_REGISTRY, find_check
    registered = [name for name, _fn, _arg_kind in CHECK_REGISTRY]
    assert 'bi_temporal_skew_detected' in registered

    fn = find_check('bi_temporal_skew_detected')
    assert fn is not None
    finding = fn(cfg)
    assert finding.name == 'bi_temporal_skew_detected'
    assert finding.status == 'WARN'
