"""Full memory inspections share correction evidence without broadening individual reads."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.assurance_provider import inspect_memory_connection
from daecore.memory.canonical.correction_row_data import all_operations, read_rows_by_key
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 12, 1, tzinfo=UTC)


@pytest.fixture
def store(tmp_path, checked_daecore_home, offline_passage_geometry):
    instance = MemoryStore(store_config(tmp_path))
    try:
        yield instance
    finally:
        instance.close()


def _replace(store, number):
    at = NOW + timedelta(minutes=number)
    prior = store.remember(f'Archive rule {number} was superseded.', now=at).record
    current = store.remember(f'Updated archive rule {number}.', now=at).record
    request = CorrectionRequest(
        reason='The policy changed.',
        now=at + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, prior.id, winner=current),
    )
    supersede_record(store, prior.id, request, replacement=Replacement(store.get(current.id)))
    return prior.id


def _inspection(conn):
    count = conn.execute('SELECT COUNT(*) FROM records').fetchone()[0]
    backlog = conn.execute('SELECT COUNT(*) FROM projection_outbox').fetchone()[0]
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        report = inspect_memory_connection(conn, record_count=count, search_update_backlog=backlog)
    finally:
        conn.set_trace_callback(None)
    return report, len(statements)


def test_inspection_reads_corrections_in_batches_and_keeps_individual_checks_local(store):
    first = _replace(store, 0)
    conn = store.database._connection()
    report, initial = _inspection(conn)
    assert report.consistency_faults == 0
    for number in range(1, 65):
        _replace(store, number)
    report, expanded = _inspection(conn)
    assert report.record_count == 130 and report.consistency_faults == 0
    # A second batch is expected. Query count must not grow once per correction.
    assert expanded <= initial + 2

    # Retiring the first winner in the second batch must preserve the first contribution.
    prior = store.get(store.get(first).superseded_by)
    at = NOW + timedelta(hours=2)
    current = store.remember('Final archive rule.', now=at).record
    request = CorrectionRequest(
        reason='Another decision.',
        now=at + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, prior.id, winner=current),
    )
    supersede_record(store, prior.id, request, replacement=Replacement(store.get(current.id)))
    assert _inspection(conn)[0].consistency_faults == 0
    for rows in all_operations(conn, entries=True):
        assert rows == read_rows_by_key(conn, rows.operation['operation_key'], entries=True)

    with conn:
        conn.execute("UPDATE correction_operations SET carried_date='1999-01-01T00:00:00Z' "
                     "WHERE operation_key=(SELECT MAX(operation_key) FROM correction_operations)")
    damaged, _ = _inspection(conn)
    assert damaged.correction_faults == 1
    assert damaged.reference_index_faults == 0
    assert not store.database.retirement_conflicts([first])
