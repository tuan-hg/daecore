"""Occurrence counts share ranking's compact, transactionally maintained records."""
from datetime import UTC, datetime

from daecore.retrieval.selection import ChunkSelection
from tests.retrieval.test_unique_text_ranking import _put


def test_a_period_keeps_memory_by_its_saved_day_and_passages_by_their_date(native_text_searcher):
    from daecore.memory.index_projection import record_to_chunk
    from daecore.storage.index import chunk_projection
    from daecore.time_utils import UTC_CALENDAR, civil_date
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.records import make_record

    conn = native_text_searcher.conn
    for name, date in (('dated', '2026-07-16'), ('undated', None)):
        chunk = project_chunks([make_chunk(f'{name} passage', source='docs', source_path=f'docs/{name}.md',
                                           corpus_date=date, workspace_id='a')], source_name='docs')[0]
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1.0, 0.0, 0.0], now_epoch=1)
    saved = {}
    for day in (16, 20):
        record = make_record(f'A memory saved on July {day}.', created_at=datetime(2026, 7, day, 23, 30, tzinfo=UTC))
        chunk_projection.upsert_memory_chunk(conn, chunk=record_to_chunk(record), embedding=[1.0, 0.0, 0.0],
                                             now_epoch=1)
        saved[record.id] = day
    conn.commit()

    def selected(lower, upper):
        period = ChunkSelection.recorded_between(UTC_CALENDAR.select(civil_date(lower), civil_date(upper)))
        rows = conn.execute('SELECT c.memory_id, k.source_path FROM search_occurrences c '
                            f'JOIN chunks k ON k.id=c.id WHERE {period.sql}', period.parameters).fetchall()
        return sorted((saved[memory] if memory else path for memory, path in rows), key=str)

    assert selected('2026-07-16', '2026-07-16') == [16, 'docs/dated.md']
    assert selected('2026-07-17', None) == [20]
    assert selected(None, '2026-07-15') == []
    assert ChunkSelection.recorded_between(UTC_CALENDAR.select(None, None)).count(conn) == 3, 'only the undated passage falls outside'


def test_a_period_of_several_spans_keeps_exactly_their_instants(native_text_searcher):
    from datetime import date

    from daecore.memory.index_projection import record_to_chunk
    from daecore.storage.index import chunk_projection
    from daecore.time_utils import DateSelection
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.records import make_record

    conn = native_text_searcher.conn
    for name, written in (('day-of', '2026-07-16'), ('day-after', '2026-07-17'), ('early', '2026-07-16T01:00:00Z'),
                          ('between', '2026-07-16T05:00:00Z'), ('late', '2026-07-16T09:00:00Z')):
        chunk = project_chunks([make_chunk(f'{name} passage', source='docs', source_path=f'docs/{name}.md',
                                           corpus_date=written, workspace_id='a')], source_name='docs')[0]
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1.0, 0.0, 0.0], now_epoch=1)
    saved = {}
    for hour in (5, 9):
        record = make_record(f'A memory saved at {hour}:30.', created_at=datetime(2026, 7, 16, hour, 30, tzinfo=UTC))
        chunk_projection.upsert_memory_chunk(conn, chunk=record_to_chunk(record), embedding=[1.0, 0.0, 0.0],
                                             now_epoch=1)
        saved[record.id] = f'memory {hour}:30'
    conn.commit()

    def selected(spans):
        # A calendar whose clock went back can select one date as stretches of time with a gap between.
        period = ChunkSelection.recorded_between(DateSelection((date(2026, 7, 16), date(2026, 7, 16)), spans))
        rows = conn.execute('SELECT c.memory_id, k.source_path FROM search_occurrences c '
                            f'JOIN chunks k ON k.id=c.id WHERE {period.sql}', period.parameters).fetchall()
        return sorted(saved[memory] if memory else path for memory, path in rows)

    gap = (('2026-07-16T00:00:00.000000Z', '2026-07-16T03:59:59.999999Z'),
           ('2026-07-16T08:00:00.000000Z', '2026-07-16T23:59:59.999999Z'))
    assert selected(gap) == ['docs/day-of.md', 'docs/early.md', 'docs/late.md', 'memory 9:30']
    # A date the zone skipped holds no instant, yet a date written as that day still names it.
    assert selected(()) == ['docs/day-of.md']


def test_memory_kinds_select_owned_and_imported_rows_apart(native_text_searcher):
    from daecore.memory.index_projection import record_to_chunk
    from daecore.storage.index import chunk_projection
    from tests._helpers.records import make_record

    conn = native_text_searcher.conn
    ids = {}
    for name, overrides in (('owned', {}), ('imported', {'origin': 'imported'})):
        record = make_record(f'An {name} memory about the gateway.', **overrides)
        chunk_projection.upsert_memory_chunk(conn, chunk=record_to_chunk(record), embedding=[1.0, 0.0, 0.0],
                                             now_epoch=1)
        ids[name] = record.id
    conn.commit()

    def selected(*prefixes):
        selection = ChunkSelection.memory(prefixes)
        rows = conn.execute(f'SELECT c.memory_id FROM search_occurrences c WHERE {selection.sql}',
                            selection.parameters).fetchall()
        return sorted(row[0] for row in rows)

    assert ids['owned'].startswith('mem_') and ids['imported'].startswith('imp_')
    assert selected('mem_') == [ids['owned']]
    assert selected('imp_') == [ids['imported']]
    assert selected('mem_', 'imp_') == sorted(ids.values())
    assert selected() == []


def test_a_period_applies_before_the_channels_nominate_candidates(native_text_searcher):
    from daecore.retrieval.channel_fusion import LANE_DEPTH
    from daecore.storage.index import chunk_projection
    from daecore.time_utils import UTC_CALENDAR, civil_date
    from tests._helpers.chunks import make_chunk, project_chunks

    conn = native_text_searcher.conn

    def put(text, date, vector):
        chunk = project_chunks([make_chunk(text, source='docs', source_path=f'docs/{text}.md', corpus_date=date,
                                           workspace_id='a')], source_name='docs')[0]
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=vector, now_epoch=1)

    # More stronger matches outside the period than either channel nominates.
    for n in range(LANE_DEPTH + 5):
        put(f'anchor anchor anchor strong {n}', '2026-07-20', [1.0, 0.0, 0.0])
    put('anchor weak', '2026-07-16', [0.6, 0.8, 0.0])
    conn.commit()

    def ranked(day):
        period = ChunkSelection.recorded_between(UTC_CALENDAR.select(civil_date(day), civil_date(day)))
        return [row['text'] for row in native_text_searcher.hybrid_search(
            'anchor', [1.0, 0.0, 0.0], selection=ChunkSelection.corpus() & period, top_k=5)]

    assert ranked('2026-07-16') == ['anchor weak']
    # The same query under another period reads that period, not a cached one.
    other = ranked('2026-07-20')
    assert len(other) == 5 and 'anchor weak' not in other
    assert ranked('2026-07-16') == ['anchor weak']


def test_counts_follow_duplicates_moves_and_deletion_without_reading_bodies(native_text_searcher):
    searcher = native_text_searcher
    first = _put(searcher, 'a.md', 'identical text', workspace='a')
    _put(searcher, 'copy.md', 'identical text', workspace='a')
    _put(searcher, 'b.md', 'other text', workspace='b')
    selected = ChunkSelection.corpus() & ChunkSelection.workspaces(('a',))
    other = ChunkSelection.corpus() & ChunkSelection.workspaces(('b',))
    assert selected.count(searcher.conn) == 2  # occurrences, not unique texts
    searcher.conn.execute("UPDATE chunks SET workspace_id='b' WHERE rowid=?", (first,))
    searcher.conn.commit()
    statements = []
    searcher.conn.set_trace_callback(statements.append)
    try:
        assert selected.count(searcher.conn) == 1 and selected.exists(searcher.conn)
        assert other.count(searcher.conn) == 2 and other.exists(searcher.conn)
    finally:
        searcher.conn.set_trace_callback(None)
    # SQLite must answer these metadata-only reads from an index, opening no
    # passage. An authorizer would see even eliminated expressions.
    assert len(statements) == 4
    for statement in statements:
        plan = ' '.join(row[3] for row in searcher.conn.execute('EXPLAIN QUERY PLAN ' + statement))
        assert ('chunks' not in plan or 'COVERING INDEX idx_chunks_workspace_source' in plan) and 'search_atoms' not in plan
    searcher.conn.execute('DELETE FROM chunks WHERE workspace_id=?', ('b',))
    searcher.conn.commit()
    assert other.count(searcher.conn) == 0 and not other.exists(searcher.conn)
