"""Monotonic observation time and durable bi-temporal skew metadata."""
from __future__ import annotations

import types
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from threading import Event

import pytest

from daecore.memory.schema import memory_id
from daecore.memory.store import MemoryStore, MemoryStoreLockTimeout

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')


@pytest.fixture(autouse=True)
def _pinned_store_key(tmp_path, monkeypatch):
    """Pin the home and master key so every open decrypts deterministically."""
    from daecore.security.key_material import MasterKey, ProviderId

    monkeypatch.delenv('DAECORE_MEMORY_HOME', raising=False)
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(
        'daecore.security.key_material.resolve_master',
        lambda **_kwargs: MasterKey(b'm' * 32, ProviderId.OS_KEYCHAIN),
    )
    monkeypatch.setattr(
        'daecore.security.key_material.bootstrap_master',
        lambda **_kwargs: MasterKey(b'm' * 32, ProviderId.OS_KEYCHAIN),
    )

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, content_types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    ).record


def _config(tmp_path: Path) -> types.SimpleNamespace:
    # home derives from memory_root.parent — nest one level so the store
    # lands under THIS test's tmp dir, not the shared pytest basetemp root.
    return types.SimpleNamespace(memory_root=tmp_path / 'home' / 'memory')


def _store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(_config(tmp_path))


def _has_skew_event(store: MemoryStore) -> bool:
    return any(
        (event.metadata or {}).get("bi_temporal_skew_detected") is True
        for event in store.list_events()
    )


def test_observed_at_never_regresses(tmp_path: Path) -> None:
    """Backdated observed_at clamps forward to the most-recent observed_at in the store."""
    store = _store(tmp_path)
    early = datetime(2026, 1, 1, tzinfo=UTC)
    late = datetime(2026, 5, 1, tzinfo=UTC)
    # First write at the late timestamp
    rec1 = _remember_typed(store, 'first', ['observation'], observed_at=late)
    # Second write with an earlier observed_at — must clamp forward
    rec2 = _remember_typed(store, 'second', ['observation'], observed_at=early)
    assert rec2.observed_at >= rec1.observed_at


def test_observed_at_monotonic_across_default_writes(tmp_path: Path) -> None:
    """When observed_at is not explicitly set, the default (now) is itself monotonic."""
    store = _store(tmp_path)
    rec1 = _remember_typed(store, 'first', ['observation'])
    rec2 = _remember_typed(store, 'second', ['observation'])
    assert rec2.observed_at >= rec1.observed_at


def test_latest_observation_is_exact_and_read_before_the_writer_lock(
    tmp_path: Path,
    monkeypatch,
) -> None:
    store = _store(tmp_path)
    second = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)
    latest = datetime(2026, 5, 1, 12, 0, 0, 900000, tzinfo=UTC)
    _remember_typed(store, 'second precision', ['observation'], observed_at=second)
    _remember_typed(store, 'microsecond precision', ['observation'], observed_at=latest)
    original = store.backend.last_observed_at
    observed_lock_depths: list[int] = []

    def observe():
        observed_lock_depths.append(store._lock_depth)
        return original()

    monkeypatch.setattr(store.backend, 'last_observed_at', observe)
    monkeypatch.setattr(
        store.backend,
        'read_records',
        lambda: (_ for _ in ()).throw(
            AssertionError('remember decoded the whole store')
        ),
    )

    record = _remember_typed(
        store,
        'boundary observation',
        ['observation'],
        observed_at=datetime(2026, 5, 1, 12, 0, 0, 500000, tzinfo=UTC),
    )

    assert record.observed_at == latest
    assert observed_lock_depths == [0]


def test_concurrent_write_retries_the_unlocked_observation(tmp_path: Path) -> None:
    first = _store(tmp_path)
    second = _store(tmp_path)
    base = datetime(2026, 1, 1, tzinfo=UTC)
    future = datetime(2026, 12, 1, tzinfo=UTC)
    _remember_typed(first, 'base observation', ['observation'], observed_at=base)
    observed = Event()
    resume = Event()
    original = first.backend.last_observed_at
    calls = 0

    def pause_after_first_observation():
        nonlocal calls
        value = original()
        calls += 1
        if calls == 1:
            observed.set()
            assert resume.wait(timeout=5)
        return value

    first.backend.last_observed_at = pause_after_first_observation
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(
                _remember_typed,
                first,
                'concurrent backdated observation',
                ['observation'],
                observed_at=datetime(2026, 6, 1, tzinfo=UTC),
            )
            assert observed.wait(timeout=5)
            _remember_typed(
                second,
                'concurrent future observation',
                ['observation'],
                observed_at=future,
            )
            resume.set()
            record = pending.result(timeout=5)
    finally:
        resume.set()
        first.close()
        second.close()

    assert calls == 2
    assert record.observed_at == future


def test_projection_ack_does_not_change_the_record_revision(
    tmp_path: Path,
    canonical_store_authority,
) -> None:
    del canonical_store_authority
    store = _store(tmp_path)
    _remember_typed(store, 'record with a pending projection', ['observation'])
    before = store.backend.record_revision()
    worker = store.backend.projection_worker_backend()
    try:
        pending = worker.pending_projection()
        assert len(pending) == 1
        worker.complete_projection(pending[0].seq)
    finally:
        worker.close()

    assert store.backend.record_revision() == before


def test_continuous_record_changes_end_in_a_bounded_busy_refusal(
    tmp_path: Path,
    monkeypatch,
) -> None:
    store = _store(tmp_path)
    calls = 0

    def changing_revision():
        nonlocal calls
        calls += 1
        return calls

    monkeypatch.setattr(store.backend, 'record_revision', changing_revision)

    with pytest.raises(MemoryStoreLockTimeout, match='changed continuously'):
        _remember_typed(store, 'bounded retry target', ['observation'])

    assert calls == 6
    assert store.get(memory_id('bounded retry target')) is None


def test_last_observation_accepts_stored_offsets_and_fractional_precision(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    offset = _remember_typed(store, 'offset timestamp', ['observation'])
    fractional = _remember_typed(store, 'fraction timestamp', ['observation'])
    conn = store.backend._connection()
    conn.execute(
        'UPDATE records SET observed_at = ? WHERE id = ?',
        ('2026-05-01T12:00:00+07:00', offset.id),
    )
    conn.execute(
        'UPDATE records SET observed_at = ? WHERE id = ?',
        ('2026-05-01T05:00:00.123Z', fractional.id),
    )
    conn.commit()

    assert store.backend.last_observed_at() == datetime(
        2026, 5, 1, 5, 0, 0, 123000, tzinfo=UTC,
    )


def test_skew_detected_when_valid_at_predates_observed_at(tmp_path: Path) -> None:
    """Source valid_at earlier than local observed_at flags the skew doctor signal."""
    store = _store(tmp_path)
    far_past = datetime(2020, 1, 1, tzinfo=UTC)
    rec = _remember_typed(
        store, 'restored', ['observation'],
        valid_at=far_past,
    )
    assert rec.valid_at < rec.observed_at
    assert _has_skew_event(store) is True


def test_no_skew_when_valid_at_after_observed_at(tmp_path: Path) -> None:
    """Source valid_at AFTER local observed_at is fine (forward-time fact)."""
    store = _store(tmp_path)
    future = datetime(2099, 1, 1, tzinfo=UTC)
    rec = _remember_typed(
        store, 'forward', ['observation'],
        valid_at=future,
    )
    assert rec.valid_at > rec.observed_at
    assert _has_skew_event(store) is False


def test_no_skew_when_valid_at_not_set(tmp_path: Path) -> None:
    """Records without valid_at don't trigger the skew signal."""
    store = _store(tmp_path)
    rec = _remember_typed(store, 'no-valid-at', ['observation'])
    # The schema defaults an unset valid_at to created_at (bi-temporal axes
    # are always populated); equality with observed_at is the no-skew shape.
    assert rec.valid_at == rec.created_at
    assert _has_skew_event(store) is False


def test_skew_signal_persists_across_store_reopen(tmp_path: Path) -> None:
    """Skew signal survives a store close + reopen (durable across daemon restart)."""
    store1 = _store(tmp_path)
    _remember_typed(
        store1, 'restored', ['observation'],
        valid_at=datetime(2020, 1, 1, tzinfo=UTC),
    )
    # Simulate daemon restart by opening a fresh MemoryStore against the same root
    store2 = _store(tmp_path)
    assert _has_skew_event(store2) is True
