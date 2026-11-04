"""A mirrored section keeps its source date independently of local import clocks."""
import os
from contextlib import closing
from datetime import UTC, datetime

import pytest

from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
)
from daecore.memory.records.origin_rights import SOURCE_WRITTEN_AT_KEY
from daecore.memory.store import MemoryStore
from daecore.time_utils import format_time, sortable_time
from tests._helpers.native_import import _config, _grant_consent, _wire_home

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
FIRST = datetime(2026, 9, 5, 10, tzinfo=UTC)
SECOND = datetime(2026, 10, 20, 11, tzinfo=UTC)
TEXT = '# Notes\n\n## Alpha\nAlpha uses decimal arithmetic.\n\n## Beta\nBeta uses a queue.\n'


@pytest.fixture(params=['codex', 'claude-code'])
def imported(tmp_path, monkeypatch, request):
    home = _wire_home(monkeypatch, tmp_path)
    folder = (home / '.codex' / 'memories' if request.param == 'codex'
              else home / '.claude' / 'projects' / 'C--example' / 'memory')
    folder.mkdir(parents=True)
    path = folder / ('raw_memories.md' if request.param == 'codex' else 'feedback_dates.md')
    path.write_text(TEXT, encoding='utf-8')
    os.utime(path, (FIRST.timestamp(), FIRST.timestamp()))
    source = discover_native_memory_sources(home)[0]
    _grant_consent(source)
    config = _config(tmp_path)

    def sync(text=None, at=None):
        if text is not None:
            path.write_text(text, encoding='utf-8')
        if at is not None:
            os.utime(path, (at.timestamp(), at.timestamp()))
        report = import_native_memory_sources(config, [discover_native_memory_sources(home)[0]])
        assert not report.errors
        with closing(MemoryStore(config)) as store:
            return report, {record.id: record for record in store.list_records()}

    yield config, sync


def test_unchanged_sections_keep_their_date_when_another_section_changes(imported):
    _config, sync = imported
    _, before = sync()
    assert len(before) == 2
    _, after = sync(TEXT.replace('uses a queue', 'uses two queues'), SECOND)
    for identity, record in after.items():
        original = before[identity]
        expected = FIRST if 'Alpha uses' in record.content else SECOND
        assert record.metadata[SOURCE_WRITTEN_AT_KEY] == format_time(expected)
        assert record.created_at == original.created_at
        if record.content == original.content:
            assert record.incarnation_id == original.incarnation_id
    touched, again = sync(at=datetime(2026, 10, 21, tzinfo=UTC))
    assert touched.skipped_unchanged == 2
    assert {key: value.to_dict() for key, value in again.items()} == {key: value.to_dict() for key, value in after.items()}


def test_imported_display_starts_with_the_section_words_without_a_blank_line(imported):
    from daecore.memory.records.origin_rights import mirrored_header_length
    from daecore.retrieval.context_composer import passage_body

    _config, sync = imported
    _, records = sync(text='\n\n   Indented source fact.\n')
    for record in records.values():
        before = record.to_dict()
        body = passage_body({'text': record.content, 'header_length': mirrored_header_length(record)})
        assert not body.startswith(('\n', '\r')), repr(body)
        assert body == '   Indented source fact.'
        assert record.to_dict() == before


def test_source_dates_project_on_import_and_on_section_refresh(imported):
    config, sync = imported
    _, before = sync()
    with closing(MemoryStore(config)) as store:
        rows = dict(store.database._connection().execute('SELECT id, timeline_at FROM record_queries'))
    assert rows == dict.fromkeys(before, sortable_time(format_time(FIRST)))
    _, after = sync(TEXT.replace('uses a queue', 'uses two queues'), SECOND)
    with closing(MemoryStore(config)) as store:
        rows = dict(store.database._connection().execute('SELECT id, timeline_at FROM record_queries'))
    assert rows == {key: sortable_time(format_time(FIRST if 'Alpha uses' in record.content else SECOND))
                    for key, record in after.items()}


def test_a_heading_rename_dates_its_new_text_without_changing_first_import(imported):
    _config, sync = imported
    _, before = sync()
    _, after = sync(TEXT.replace('## Alpha', '## Renamed'), SECOND)
    original = next(record for record in before.values() if 'Alpha uses' in record.content)
    changed = next(record for record in after.values() if 'Alpha uses' in record.content)
    assert changed.id == original.id and changed.content != original.content
    assert changed.metadata[SOURCE_WRITTEN_AT_KEY] == format_time(SECOND)
    assert changed.created_at == original.created_at


def test_a_future_source_clock_does_not_become_a_local_write_floor(imported):
    config, sync = imported
    future = datetime(2030, 1, 1, tzinfo=UTC)
    _, records = sync(at=future)
    with closing(MemoryStore(config)) as store:
        for record in records.values():
            store.database.require_write_time([record.id], datetime.now(tz=UTC))
            assert record.created_at < future
        assert set(dict(store.database._connection().execute('SELECT id, timeline_at FROM record_queries')).values()) == {
            sortable_time(format_time(future))}


def test_reprojection_dates_existing_rows_from_their_stored_source_stamp(imported):
    from daecore.memory.canonical.query_projection import write_record_query

    config, sync = imported
    _, records = sync()
    with closing(MemoryStore(config)) as store:
        conn = store.database._connection()
        before = {record.id: record.to_dict() for record in store.list_records()}
        conn.execute('UPDATE record_queries SET timeline_at=(SELECT created_at FROM records WHERE records.id=record_queries.id)')
        for row in conn.execute('SELECT rowid, id FROM records').fetchall():
            write_record_query(conn, row['rowid'], row['id'], before[row['id']])
        conn.commit()
        assert dict(conn.execute('SELECT id, timeline_at FROM record_queries')) == dict.fromkeys(records, sortable_time(format_time(FIRST)))
        assert {record.id: record.to_dict() for record in store.list_records()} == before


def test_sync_stamps_an_undated_section_without_changing_its_bytes_or_first_import(imported):
    from tests._helpers.memory_state import set_exact_record_state

    config, sync = imported
    _, records = sync()
    record = next(iter(records.values()))
    record.metadata.pop(SOURCE_WRITTEN_AT_KEY)
    with closing(MemoryStore(config)) as store:
        set_exact_record_state(store, [record])
        before_revision = store.database.query_revision()
        row = store.database._connection().execute('SELECT timeline_at FROM record_queries WHERE id=?', (record.id,)).fetchone()
        assert row[0] == sortable_time(format_time(record.created_at))
    report, after = sync()
    assert report.records_updated == 1 and report.skipped_unchanged == 1
    refreshed = after[record.id]
    assert refreshed.content == record.content and refreshed.incarnation_id == record.incarnation_id
    assert refreshed.created_at == record.created_at
    assert refreshed.metadata[SOURCE_WRITTEN_AT_KEY] == format_time(FIRST)
    with closing(MemoryStore(config)) as store:
        assert store.database.query_revision() > before_revision
        row = store.database._connection().execute('SELECT timeline_at FROM record_queries WHERE id=?', (record.id,)).fetchone()
        assert row[0] == sortable_time(format_time(FIRST))
