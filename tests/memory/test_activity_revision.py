"""Activity polling is bounded and advances only with committed content events."""
import pytest

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.schema import MemoryEvent
from tests._helpers.records import commit_test_records, make_record

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def database(tmp_path):
    store = CanonicalDatabase(tmp_path / 'memory', b'a' * 32)
    yield store
    store.close()


def test_maintenance_history_does_not_increase_activity_polling_work(database):
    record = make_record('current activity')
    commit_test_records(database, [record])
    before = database.activity_revision()
    database.commit_correction([], [
        MemoryEvent(record_id=record.id, event_type=MemoryEventType.RESTAMPED)
        for _ in range(2000)
    ], enqueue_projection=False)
    steps = 0

    def progress():
        nonlocal steps
        steps += 100
        return 0

    conn = database._connection()
    conn.set_progress_handler(progress, 100)
    try:
        assert database.activity_revision() == before
    finally:
        conn.set_progress_handler(None, 0)
    assert steps < 500
    database.commit_correction([], [
        MemoryEvent(record_id=record.id, event_type=MemoryEventType.CORRECTION_REVERTED),
    ], enqueue_projection=False)
    after = database.activity_revision()
    assert after[0] == before[0] and after[1] == before[1] + 1


def test_failed_event_batch_does_not_advance_activity(database):
    record = make_record('atomic activity')
    commit_test_records(database, [record])
    before = database.activity_revision()
    events_before = database._connection().execute('SELECT count(*) FROM events').fetchone()[0]
    with pytest.raises(TypeError, match='JSON serializable'):
        database.commit_correction([], [
            MemoryEvent(record_id=record.id, event_type=MemoryEventType.CORRECTION_REVERTED),
            MemoryEvent(record_id=record.id, event_type=MemoryEventType.CORRECTION_REVERTED,
                        metadata={'invalid': object()}),
        ], enqueue_projection=False)
    assert database.activity_revision() == before
    assert database._connection().execute('SELECT count(*) FROM events').fetchone()[0] == events_before


def test_existing_store_without_a_counter_is_read_without_mutation(database):
    record = make_record('existing activity')
    commit_test_records(database, [record])
    conn = database._connection()
    conn.execute("DELETE FROM runtime_state WHERE key='activity_event_revision'")
    conn.commit()
    with database.query_snapshot(include_activity=True) as reader:
        assert reader.activity_revision() == (database.query_revision(), 0)
    assert conn.execute("SELECT 1 FROM runtime_state WHERE key='activity_event_revision'").fetchone() is None
    database.commit_correction([], [
        MemoryEvent(record_id=record.id, event_type=MemoryEventType.CORRECTION_REVERTED),
    ], enqueue_projection=False)
    assert database.activity_revision()[1] == 1


@pytest.mark.parametrize('invalid', ['', '-1', 'broken', '\u0661'])
def test_invalid_activity_revision_is_not_silently_repaired_by_a_write(database, invalid):
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError

    record = make_record('revision fault')
    commit_test_records(database, [record])
    conn = database._connection()
    conn.execute("UPDATE runtime_state SET value=? WHERE key='activity_event_revision'", (invalid,))
    conn.commit()
    before = conn.execute('SELECT count(*) FROM events').fetchone()[0]
    with pytest.raises(MemoryStoreIntegrityError, match='activity revision is invalid'):
        database.activity_revision()
    with pytest.raises(MemoryStoreIntegrityError, match='cannot advance'):
        database.commit_correction([], [
            MemoryEvent(record_id=record.id, event_type=MemoryEventType.CORRECTION_REVERTED),
        ], enqueue_projection=False)
    assert conn.execute('SELECT count(*) FROM events').fetchone()[0] == before
    assert conn.execute("SELECT value FROM runtime_state WHERE key='activity_event_revision'").fetchone()[0] == invalid
