from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from daecore.doctor.checks import encryption


def _obligation(*, age_minutes: int = 0, attempts: int = 0):
    return SimpleNamespace(
        enqueued_at=(
            datetime.now(UTC) - timedelta(minutes=age_minutes)
        ).isoformat(),
        attempts=attempts,
        last_error='projection failed' if attempts else None,
    )


def _check(monkeypatch, pending):
    backend = SimpleNamespace(pending_projection=lambda: pending)
    store = SimpleNamespace(backend_kind='sqlcipher', backend=backend)
    monkeypatch.setattr(
        encryption, '_encrypted_store_presence', lambda _config: ('present', None),
    )
    monkeypatch.setattr('daecore.memory.store.MemoryStore', lambda *_a, **_k: store)
    return encryption._check_projection_outbox_lag(SimpleNamespace())


def test_projection_outbox_is_ok_when_empty(monkeypatch) -> None:
    finding = _check(monkeypatch, [])
    assert finding.status == 'OK'


def test_projection_outbox_recent_work_is_not_an_alarm(monkeypatch) -> None:
    finding = _check(monkeypatch, [_obligation(age_minutes=1)])
    assert finding.status == 'OK'
    assert 'drain window' in finding.message


def test_projection_outbox_repeated_failure_is_activation(monkeypatch) -> None:
    finding = _check(monkeypatch, [_obligation(attempts=5)])
    assert finding.status == 'ACTIVATION'
    assert 'attempts=5' in finding.message


def test_projection_outbox_stale_oldest_is_activation(monkeypatch) -> None:
    finding = _check(monkeypatch, [_obligation(age_minutes=10)])
    assert finding.status == 'ACTIVATION'
    assert 'oldest' in finding.message


def test_projection_outbox_check_is_registered() -> None:
    from daecore.doctor.checks import CHECK_REGISTRY

    assert any(name == 'projection-outbox-lag' for name, _fn, _kind in CHECK_REGISTRY)
