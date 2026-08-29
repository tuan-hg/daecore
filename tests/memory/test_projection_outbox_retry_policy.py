"""Retry policy for index-version failures in the memory outbox."""
import sqlite3

import pytest

from tests.memory.test_projection_outbox import _backend, _event, _record


@pytest.mark.usefixtures('canonical_store_authority')
def test_schema_error_is_saved_without_spending_a_record_retry(
    tmp_path, monkeypatch,
) -> None:
    from daecore.memory import projection_outbox as outbox

    backend = _backend(tmp_path)
    record = _record()
    backend.commit_remember(record, _event(record))
    now = [100.0]
    monkeypatch.setattr(outbox.time, 'monotonic', lambda: now[0])
    projections = []

    def project(record):
        projections.append(record.id)
        raise sqlite3.OperationalError(
            'table chunks has no column named geometry_version'
        )

    drainer = outbox.OutboxDrainer(
        backend,
        project=project,
        remove=lambda _record_id: None,
        start=False,
    )

    assert drainer.drain_once() == 0
    (pending,) = backend.pending_projection()
    assert pending.attempts == 0
    assert pending.last_error == (
        'table chunks has no column named geometry_version'
    )

    # The background poll stays outside an operation scope while throttled.
    monkeypatch.setattr(
        'daecore.daemon.maintenance.quiescence.background_mutation_unit',
        lambda _name: pytest.fail('throttled poll entered an operation scope'),
    )
    assert drainer._drain_if_pending() == 0

    # A direct drain cannot hammer the same broken index either.
    assert drainer.drain_once() == 0
    assert projections == [pending.record_id]

    now[0] += outbox._SCHEMA_DRIFT_RETRY_SECONDS
    assert drainer.drain_once() == 0
    assert projections == [pending.record_id, pending.record_id]
    (retried,) = backend.pending_projection()
    assert retried.attempts == 0
    assert retried.last_error == pending.last_error


@pytest.mark.usefixtures('canonical_store_authority')
def test_schema_retry_succeeds_after_the_index_is_rebuilt(
    tmp_path, monkeypatch,
) -> None:
    from daecore.memory import projection_outbox as outbox

    backend = _backend(tmp_path)
    record = _record()
    backend.commit_remember(record, _event(record))
    now = [200.0]
    monkeypatch.setattr(outbox.time, 'monotonic', lambda: now[0])
    stale = [True]

    def project(_record):
        if stale[0]:
            raise sqlite3.OperationalError('no such column: chunks.memory_id')

    drainer = outbox.OutboxDrainer(
        backend,
        project=project,
        remove=lambda _record_id: None,
        start=False,
    )

    assert drainer.drain_once() == 0
    stale[0] = False
    assert drainer.drain_once() == 0

    now[0] += outbox._SCHEMA_DRIFT_RETRY_SECONDS
    assert drainer.drain_once() == 1
    assert backend.pending_projection() == []


@pytest.mark.usefixtures('canonical_store_authority')
def test_record_error_that_quotes_schema_text_still_spends_a_retry(tmp_path) -> None:
    from daecore.memory.projection_outbox import OutboxDrainer

    backend = _backend(tmp_path)
    record = _record()
    backend.commit_remember(record, _event(record))
    drainer = OutboxDrainer(
        backend,
        project=lambda _record: (_ for _ in ()).throw(
            RuntimeError(
                "cannot serialize record body: 'no such table: users'"
            )
        ),
        remove=lambda _record_id: None,
        start=False,
    )

    assert drainer.drain_once() == 0
    (pending,) = backend.pending_projection()
    assert pending.attempts == 1
    assert 'cannot serialize record body' in str(pending.last_error)
