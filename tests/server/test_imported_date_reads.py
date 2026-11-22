"""Exact and ranked reads date imported text by its source, including pending text."""
from contextlib import closing
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from daecore.memory import index_projection
from daecore.memory.consent import consent_state
from daecore.memory.records.coordinates import Origin
from daecore.memory.records.origin_rights import SOURCE_WRITTEN_AT_KEY
from daecore.storage.index import chunk_projection, connections
from daecore.sync.consent import grant_install_sources
from tests._helpers.evidence_ids import shown
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.records import make_record
from tests._helpers.replies import rendered
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def mirror(served, tmp_path):
    tools, base, store = served
    path = tmp_path / 'native'
    path.mkdir()
    grant_install_sources([SimpleNamespace(kind='codex', consent_key='imported:codex', workspace_id=None,
                                          path=path, files=(), segment_key='')])
    record = make_record('Source clock evidence about retries.', origin=Origin.IMPORTED, origin_subtype='codex',
                         created_at=datetime(2026, 10, 21, tzinfo=UTC),
                         metadata={'_daecore_source_id': consent_state()['imported:codex']['source_id'],
                                   SOURCE_WRITTEN_AT_KEY: '2026-09-05T10:00:00Z'})
    set_exact_record_state(store, [record])
    return tools, base, store, record


def test_browse_sorts_filters_and_names_the_source_date(mirror):
    tools, _base, store, record = mirror
    local = store.remember('Owned clock evidence about retries.', now=datetime(2026, 9, 10, tzinfo=UTC)).record
    page = rendered(tools['browse'](query={'where': {'id_prefix': ['mem_', 'imp_']}, 'order': 'oldest_first'}))
    assert [item['id'] for item in page['items']] == [shown(record.id), shown(local.id)]
    first = page['items'][0]
    assert first['recorded_at'] == '2026-09-05T10:00:00+00:00' and first['time_basis'] == 'source_written'
    selected = rendered(tools['browse'](query={'where': {'id_prefix': ['imp_'], 'recorded_from': '2026-09-05',
                                                'recorded_to': '2026-09-05'}, 'include': ['totals']}))
    assert [item['id'] for item in selected['items']] == [shown(record.id)]
    counted = rendered(tools['fetch_stats'](query={'where': {'id_prefix': ['imp_'], 'recorded_from': '2026-09-05',
                                                    'recorded_to': '2026-09-05'}}))
    assert selected['totals'] == counted['totals']
    outside = rendered(tools['browse'](query={'where': {'id_prefix': ['imp_'], 'recorded_from': '2026-10-21'}}))
    assert outside['outcome'] == 'empty' and not outside.get('items')


def test_recall_filters_and_shows_the_source_date(mirror):
    from daecore.retrieval.contracts import RetrievalRequest
    from daecore.server.reads.execution import execute_retrieval

    tools, base, _store, record = mirror
    with closing(connections.open_db(base)) as conn:
        old = {**index_projection.record_to_chunk(record), 'updated_at': '2026-10-21T00:00:00.000000Z'}
        chunk_projection.upsert_memory_chunk(conn, chunk=old, embedding=[1., 0., 0.], now_epoch=0)
        old_id = conn.execute('SELECT id FROM chunks WHERE memory_id=?', (record.id,)).fetchone()[0]
        index_projection.project_record(conn, record, [1., 0., 0.], consent=consent_state())
        projected = conn.execute('SELECT id, updated_at FROM chunks WHERE memory_id=?', (record.id,)).fetchone()
        assert tuple(projected) == (old_id, '2026-09-05T10:00:00.000000Z')
        conn.commit()
    result = rendered(tools['recall']('Source clock', id_prefix=['imp_'],
                                     recorded_from='2026-09-05', recorded_to='2026-09-05'))
    assert [item['id'] for item in result.get('items', [])] == [shown(record.id)], result
    assert result['items'][0]['recorded_at'] == '2026-09-05T10:00:00+00:00'
    assert result['items'][0]['time_basis'] == 'source_written'
    # The daemon's protocol payload keeps canonical times.
    wire = execute_retrieval(RetrievalRequest.search('Source clock', id_prefix=['imp_'],
                                                    recorded_from='2026-09-05', recorded_to='2026-09-05')).response.items[0]
    assert wire['created_at'].startswith('2026-10-21')
    assert wire['recorded_at'] == '2026-09-05T10:00:00Z' and wire['time_basis'] == 'source_written'
    outside = rendered(tools['recall']('Source clock', id_prefix=['imp_'], recorded_from='2026-10-21'))
    assert outside['outcome'] == 'empty' and not outside.get('items') and not outside.get('pending')


def test_every_reader_selects_the_local_day_of_an_evening_source_time(mirror, monkeypatch):
    from datetime import timedelta, timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone
    from daecore.retrieval.contracts import RetrievalRequest
    from daecore.server.reads.execution import execute_retrieval

    tools, base, store, record = mirror
    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    # Written at 22:00 on September 4 there, which is September 5 in UTC.
    record.metadata[SOURCE_WRITTEN_AT_KEY] = '2026-09-05T03:00:00Z'
    set_exact_record_state(store, [record])
    evening, morning = {'recorded_from': '2026-09-04', 'recorded_to': '2026-09-04'}, {'recorded_from': '2026-09-05'}
    # Before indexing, recall's just-saved check finds it; browse and statistics read the store.
    assert [item['id'] for item in rendered(tools['recall']('Source clock', id_prefix=['imp_'], **evening))
            .get('pending', [])] == [shown(record.id)]
    assert not rendered(tools['recall']('Source clock', id_prefix=['imp_'], **morning)).get('pending')
    page = rendered(tools['browse'](query={'where': {'id_prefix': ['imp_'], **evening}, 'include': ['totals']}))
    assert [item['id'] for item in page['items']] == [shown(record.id)]
    assert page['items'][0]['recorded_at'] == '2026-09-04T22:00:00-05:00'
    assert page['totals'] == rendered(tools['fetch_stats'](query={'where': {'id_prefix': ['imp_'], **evening}}))['totals']
    assert rendered(tools['browse'](query={'where': {'id_prefix': ['imp_'], **morning}}))['outcome'] == 'empty'
    with closing(connections.open_db(base)) as conn:
        index_projection.project_record(conn, record, [1., 0., 0.], consent=consent_state())
        conn.commit()
    # Indexed, recall ranks it under the same day, and the CLI's search selects that day too while its
    # protocol payload keeps the canonical time.
    ranked = rendered(tools['recall']('Source clock', id_prefix=['imp_'], **evening))
    assert [item['id'] for item in ranked.get('items', [])] == [shown(record.id)], ranked
    assert ranked['items'][0]['recorded_at'] == '2026-09-04T22:00:00-05:00'
    wire = execute_retrieval(RetrievalRequest.search('Source clock', id_prefix=['imp_'], **evening)).response
    assert [item['recorded_at'] for item in wire.items] == ['2026-09-05T03:00:00Z']
    assert not execute_retrieval(RetrievalRequest.search('Source clock', id_prefix=['imp_'], **morning)).response.items


def test_pending_imports_use_the_same_date_filter(mirror):
    tools, _base, _store, record = mirror
    result = rendered(tools['recall']('Source clock', id_prefix=['imp_'],
                                     recorded_from='2026-09-05', recorded_to='2026-09-05'))
    assert [item['id'] for item in result.get('pending', [])] == [shown(record.id)], result
    assert result['pending'][0]['recorded_at'] == '2026-09-05T10:00:00+00:00'
    assert result['pending'][0]['time_basis'] == 'source_written'
    outside = rendered(tools['recall']('Source clock', id_prefix=['imp_'], recorded_from='2026-10-21'))
    assert not outside.get('pending')


def test_source_dates_are_filtered_by_their_instant_not_their_written_day(mirror):
    tools, _base, store, record = mirror
    # Written on September 5 at +05:30, which is September 4 in the tests' UTC calendar.
    record.metadata[SOURCE_WRITTEN_AT_KEY] = '2026-09-05T01:30:00+05:30'
    set_exact_record_state(store, [record])
    result = rendered(tools['browse'](query={'where': {'id_prefix': ['imp_'], 'recorded_from': '2026-09-04',
                                              'recorded_to': '2026-09-04'}}))
    assert result['items'][0]['recorded_at'] == '2026-09-04T20:00:00+00:00'
    assert result['items'][0]['time_basis'] == 'source_written'
    pending = rendered(tools['recall']('Source clock', id_prefix=['imp_'],
                                      recorded_from='2026-09-04', recorded_to='2026-09-04'))
    assert [item['id'] for item in pending['pending']] == [shown(record.id)]


def test_a_missing_source_stamp_is_not_presented_as_source_written(mirror):
    tools, _base, store, record = mirror
    record.metadata.pop(SOURCE_WRITTEN_AT_KEY)
    set_exact_record_state(store, [record])
    result = rendered(tools['browse'](query={'where': {'id_prefix': ['imp_']}}))
    assert result['items'][0]['recorded_at'] == '2026-10-21T00:00:00+00:00'
    assert result['items'][0]['time_basis'] == 'recorded'


@pytest.mark.parametrize('surface', ['inspect', 'links', 'explore'])
@pytest.mark.parametrize('source_stamp', [True, False])
def test_inspection_and_link_reads_keep_the_imported_text_date(mirror, surface, source_stamp):
    tools, _base, store, record = mirror
    if not source_stamp:
        record.metadata.pop(SOURCE_WRITTEN_AT_KEY)
        set_exact_record_state(store, [record])
    if surface == 'inspect':
        item = rendered(tools['inspect'](id=record.id))
    elif surface == 'links':
        packet = rendered(tools['inspect'](id=record.id, links=True))
        assert packet['outcome'] == 'served', packet
        item = packet['root']
    else:
        packet = rendered(tools['explore_link'](root=record.id))
        item = next(item for item in packet['items'] if item['id'] == shown(record.id))
    assert item['recorded_at'] == ('2026-09-05T10:00:00+00:00' if source_stamp else '2026-10-21T00:00:00+00:00')
    assert item['time_basis'] == ('source_written' if source_stamp else 'recorded')


def test_recent_memory_content_date_is_separate_from_note_activity(mirror):
    from tests._helpers.annotations import make_annotation

    tools, _base, store, _record = mirror
    at = datetime(2026, 9, 10, tzinfo=UTC)
    record = store.remember('Owned date remains the save date after a note.', now=at).record
    record.metadata['annotations'] = [make_annotation('A later observation.', at='2026-09-11T00:00:00Z')]
    set_exact_record_state(store, [record])
    item = next(item for item in rendered(tools['recent_context']())['items'] if item['id'] == shown(record.id))
    assert item['recorded_at'] == '2026-09-10T00:00:00+00:00'
    assert item['time_basis'] == 'recorded'
    assert item['activity_at'] != item['recorded_at']


def test_imported_openings_drop_blank_lines_in_browse_and_pending_recall(mirror):
    from daecore.memory.records.contracts import correction_revision_identity
    from daecore.memory.records.origin_rights import HEADER_LENGTH_KEY

    tools, _base, store, record = mirror
    record.content = 'File title\n\n\n\n   Indented source fact.'
    record.metadata[HEADER_LENGTH_KEY] = len('File title\n\n')
    record.correction_revision_identity = correction_revision_identity(record.id, record.content)
    set_exact_record_state(store, [record])
    before = store.get(record.id).to_dict()
    browse = rendered(tools['browse'](query={'where': {'id_prefix': ['imp_'], 'contains': 'source fact'}}))
    assert browse['items'][0]['content'] == '   Indented source fact.'
    recall = rendered(tools['recall']('source fact', id_prefix=['imp_']))
    assert recall['pending'][0]['content'] == '   Indented source fact.'
    assert store.get(record.id).to_dict() == before


def test_an_owned_body_without_a_frame_keeps_its_blank_lines_whole(mirror):
    tools, _base, store, _record = mirror
    body = '\n\nPreserve this body exactly.'
    store.remember(body)
    page = rendered(tools['browse'](query={'where': {'id_prefix': ['mem_']}, 'include': ['full_text']}))
    (row,) = page['full_text']
    assert row['content'] == body and not row.get('shortened')


def test_recall_names_an_imported_memorys_heading_only_while_its_file_places_it(mirror):
    """While its file's accepted version places an imported memory, recall names its heading; once it left the file
    and awaits withdrawal, recall names its file alone, as inspect shows it."""
    import hashlib

    from daecore.evidence_identity import EvidenceKind, derive
    from daecore.memory.records.origin_rights import (
        IMPORTED_SOURCE_UID_KEY,
        PARSER_SECTION_PATH_KEY,
        SOURCE_CONSENT_KEY,
        SOURCE_ID_KEY,
        SOURCE_RELATIVE_PATH_KEY,
    )

    tools, base, store, _record = mirror
    source = consent_state()['imported:codex']['source_id']
    text = 'Backoff evidence from the retry notes.'
    record = make_record(text, id=derive(EvidenceKind.IMPORTED, 'retry note'), origin=Origin.IMPORTED,
                         origin_subtype='codex', metadata={
        IMPORTED_SOURCE_UID_KEY: 'retry note', SOURCE_ID_KEY: source, SOURCE_CONSENT_KEY: 'imported:codex',
        SOURCE_RELATIVE_PATH_KEY: 'MEMORY.md', PARSER_SECTION_PATH_KEY: '## Retries',
        SOURCE_WRITTEN_AT_KEY: '2026-09-05T10:00:00Z',
    })
    digest = hashlib.sha256(text.encode()).hexdigest()

    def version(digest, members, awaiting):
        store.database.commit_native_file(
            [record] if members else [], [], source_id=source, path='MEMORY.md', digest=digest, imported_at=1.0,
            members=members, awaiting=awaiting)

    version(digest, [SimpleNamespace(record_id=record.id, incarnation_id=record.incarnation_id, passage_digest=digest,
                                     words_start=0, words_end=len(text.encode()))], [])
    with closing(connections.open_db(base)) as conn:
        index_projection.project_record(conn, record, [1., 0., 0.], consent=consent_state())
        conn.commit()

    def located():
        (item,) = rendered(tools['recall']('Backoff evidence', id_prefix=['imp_']))['items']
        return item['source_path'], item.get('section_path')

    assert located() == ('MEMORY.md', '## Retries')
    version(hashlib.sha256(b'the file without it').hexdigest(), [], [record.id])
    assert located() == ('MEMORY.md', None)
