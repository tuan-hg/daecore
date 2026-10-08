"""Activity polling is bounded and advances only with committed content events."""
import pytest

from daecore.memory.canonical.backend import SqlcipherBackend
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.schema import MemoryEvent
from tests._helpers.records import commit_test_records, make_record

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def backend(tmp_path):
    store = SqlcipherBackend(tmp_path / 'memory', b'a' * 32)
    yield store
    store.close()


def test_maintenance_history_does_not_increase_activity_polling_work(backend):
    record = make_record('current activity')
    commit_test_records(backend, [record])
    before = backend.activity_revision()
    backend.commit_correction([], [
        MemoryEvent(record_id=record.id, event_type=MemoryEventType.RESTAMPED)
        for _ in range(2000)
    ], enqueue_projection=False)
    steps = 0

    def progress():
        nonlocal steps
        steps += 100
        return 0

    conn = backend._connection()
    conn.set_progress_handler(progress, 100)
    try:
        assert backend.activity_revision() == before
    finally:
        conn.set_progress_handler(None, 0)
    assert steps < 500
    backend.commit_correction([], [
        MemoryEvent(record_id=record.id, event_type=MemoryEventType.CORRECTION_REVERTED),
    ], enqueue_projection=False)
    after = backend.activity_revision()
    assert after[0] == before[0] and after[1] == before[1] + 1


def test_failed_event_batch_does_not_advance_activity(backend):
    record = make_record('atomic activity')
    commit_test_records(backend, [record])
    before = backend.activity_revision()
    events_before = backend._connection().execute('SELECT count(*) FROM events').fetchone()[0]
    with pytest.raises(TypeError, match='JSON serializable'):
        backend.commit_correction([], [
            MemoryEvent(record_id=record.id, event_type=MemoryEventType.CORRECTION_REVERTED),
            MemoryEvent(record_id=record.id, event_type=MemoryEventType.CORRECTION_REVERTED,
                        metadata={'invalid': object()}),
        ], enqueue_projection=False)
    assert backend.activity_revision() == before
    assert backend._connection().execute('SELECT count(*) FROM events').fetchone()[0] == events_before


def test_existing_store_without_a_counter_is_read_without_mutation(backend):
    record = make_record('existing activity')
    commit_test_records(backend, [record])
    conn = backend._connection()
    conn.execute("DELETE FROM runtime_state WHERE key='activity_event_revision'")
    conn.commit()
    with backend.query_snapshot(include_activity=True) as reader:
        assert reader.activity_revision() == (backend.query_revision(), 0)
    assert conn.execute("SELECT 1 FROM runtime_state WHERE key='activity_event_revision'").fetchone() is None
    backend.commit_correction([], [
        MemoryEvent(record_id=record.id, event_type=MemoryEventType.CORRECTION_REVERTED),
    ], enqueue_projection=False)
    assert backend.activity_revision()[1] == 1


@pytest.mark.parametrize('invalid', ['', '-1', 'broken', '\u0661'])
def test_invalid_activity_revision_is_not_silently_repaired_by_a_write(backend, invalid):
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError

    record = make_record('revision fault')
    commit_test_records(backend, [record])
    conn = backend._connection()
    conn.execute("UPDATE runtime_state SET value=? WHERE key='activity_event_revision'", (invalid,))
    conn.commit()
    before = conn.execute('SELECT count(*) FROM events').fetchone()[0]
    with pytest.raises(MemoryStoreIntegrityError, match='activity revision is invalid'):
        backend.activity_revision()
    with pytest.raises(MemoryStoreIntegrityError, match='cannot advance'):
        backend.commit_correction([], [
            MemoryEvent(record_id=record.id, event_type=MemoryEventType.CORRECTION_REVERTED),
        ], enqueue_projection=False)
    assert conn.execute('SELECT count(*) FROM events').fetchone()[0] == before
    assert conn.execute("SELECT value FROM runtime_state WHERE key='activity_event_revision'").fetchone()[0] == invalid
