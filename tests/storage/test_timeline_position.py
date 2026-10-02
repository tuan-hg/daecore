"""Every indexed passage has a timeline position, with the source and precision it came from."""

from __future__ import annotations

import pytest

from daecore.storage.index import chunk_projection, connections
from tests._helpers.chunks import make_chunk, project_chunks

FIRST_SEEN = '2026-09-20T08:15:30.123456Z'


@pytest.fixture
def index(tmp_path):
    conn = connections.open_db(tmp_path / 'index.db', encryption_key=b'x' * 32)
    chunk_projection.init_schema(conn, embed_dim=3)
    try:
        yield conn
    finally:
        conn.close()


def _position(index, *, date=None, corpus_date=None) -> tuple:
    chunk = project_chunks([make_chunk('timeline passage', date=date)], source_name='lessons')[0]
    chunk['updated_at'] = FIRST_SEEN
    chunk['corpus_date'] = corpus_date
    rowid = chunk_projection.insert_chunk(index, chunk=chunk, embedding=(1.0, 0.0, 0.0), now_epoch=1)
    index.commit()
    row = index.execute(
        'SELECT o.timeline_at, o.timeline_basis, o.timeline_precision '
        'FROM search_occurrences o JOIN chunks c ON c.id = o.id WHERE c.rowid = ?',
        (rowid,),
    ).fetchone()
    return tuple(row)


@pytest.mark.parametrize(('date', 'corpus_date', 'expected'), [
    ('2026-09-01', '2026-08-01', ('2026-09-01T00:00:00.000000Z', 'date', 'day')),
    (None, '2026-08-01', ('2026-08-01T00:00:00.000000Z', 'corpus_date', 'day')),
    (None, '2026-08-01T21:45:10Z', ('2026-08-01T21:45:10.000000Z', 'corpus_date', 'instant')),
    # Written text that is not a real day or UTC instant is no date at all.
    ('2026-02-30', '2026-08-01', ('2026-08-01T00:00:00.000000Z', 'corpus_date', 'day')),
    ('2026-02-30T12:00:00Z', '2026-08-01', ('2026-08-01T00:00:00.000000Z', 'corpus_date', 'day')),
    ('2026-08-01T24:00:00Z', None, (FIRST_SEEN, 'updated_at', 'instant')),
    ('2024-02-29T12:00:00Z', None, ('2024-02-29T12:00:00.000000Z', 'date', 'instant')),
    ('2026-09-01T23:59:59.999999Z', None, ('2026-09-01T23:59:59.999999Z', 'date', 'instant')),
    (None, '2026-08-01T21:45:10.123456Z', ('2026-08-01T21:45:10.123456Z', 'corpus_date', 'instant')),
    ('2026-02-30T12:00:00.123456Z', None, (FIRST_SEEN, 'updated_at', 'instant')),
    ('2026-09-01T12:00:00.abcdefZ', None, (FIRST_SEEN, 'updated_at', 'instant')),
    ('0000-01-01', None, (FIRST_SEEN, 'updated_at', 'instant')),
    (None, '0000-01-01T00:00:00Z', (FIRST_SEEN, 'updated_at', 'instant')),
    (None, 'soon', (FIRST_SEEN, 'updated_at', 'instant')),
    (None, '2026-08-01T21:45:10+02:00', (FIRST_SEEN, 'updated_at', 'instant')),
    (None, None, (FIRST_SEEN, 'updated_at', 'instant')),
])
def test_the_position_falls_back_from_passage_to_document_to_first_seen(index, date, corpus_date, expected):
    assert _position(index, date=date, corpus_date=corpus_date) == expected


def test_a_memory_row_is_positioned_when_it_was_written(index):
    from daecore.memory.index_projection import record_to_chunk
    from tests._helpers.records import make_record

    record = make_record(content='a remembered decision about timelines')
    rowid = chunk_projection.upsert_memory_chunk(
        index, chunk=record_to_chunk(record), embedding=(1.0, 0.0, 0.0), now_epoch=1,
    )
    index.commit()
    row = index.execute(
        'SELECT o.timeline_basis, o.timeline_precision, o.timeline_at = c.updated_at '
        'FROM search_occurrences o JOIN chunks c ON c.id = o.id WHERE c.rowid = ?',
        (rowid,),
    ).fetchone()
    assert tuple(row) == ('updated_at', 'instant', 1)
