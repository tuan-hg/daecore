"""Shared fixtures and assertions for tests of stored name checks."""
from datetime import UTC, datetime

from daecore.memory.code_references import limits
from daecore.memory.code_references.decisions import ABSENCE_SECONDS
from tests._helpers.name_rounds import flags, publish_round

NOW = datetime(2026, 10, 20, tzinfo=UTC)
START = NOW.timestamp()


def published(store):
    return store.database.name_published_round()


def rows(store, record_ids):
    """The published round's rows for these memories, by name key then project."""
    return store.database.name_round_rows(published(store), record_ids)


def stored_names(store):
    return [row[0] for row in store.database._connection().execute('SELECT value FROM name_targets ORDER BY value')]


def seed_flag(store, record_id, *, at=START):
    publish_round(store, at + 1, True)
    publish_round(store, at + 100, False)
    publish_round(store, at + 101 + ABSENCE_SECONDS, False)
    assert 'old.py' in flags(store, record_id)


def assert_erased_everywhere(store, record_id):
    connection = store.database._connection()
    for table in ('name_targets', 'name_reviews', 'name_round_assertions', 'name_round_dropped'):
        assert connection.execute(f'SELECT COUNT(*) FROM {table} WHERE record_id=?', (record_id,)).fetchone()[0] == 0


def one_name_per_batch(monkeypatch):
    monkeypatch.setattr(limits, 'ROUND_BATCH_ROWS', 1)
    monkeypatch.setattr(limits, 'ROUND_BATCH_PAUSE_SECONDS', 0)
