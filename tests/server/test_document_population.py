"""Whole documents list and count as one file each, only when the request names them."""
from __future__ import annotations

import hashlib
from contextlib import closing

import pytest

from daecore.documents.identity import document_id
from daecore.memory.filter_request import compile_filters
from daecore.memory.filtering import FilterError
from daecore.storage.index import connections
from tests._helpers.evidence_ids import shown
from tests._helpers.replies import rendered
from tests.server._link_fixture import OTHER, TEXTS, WS, _write
from tests.server._link_fixture import served as served

DOCUMENTS = {'id_prefix': ['doc_']}


def _counted(served, where, *, group=None, workspaces=('test',)):
    query = {'where': where, **({'group': group} if group else {})}
    return rendered(served.stats(query=query, workspaces=list(workspaces) if workspaces != 'all' else 'all'))


def _listed(served, where, *, include=(), workspaces=('test',), cursor=None):
    return rendered(served.browse(query={'where': where, 'include': list(include)},
                                  workspaces=list(workspaces) if workspaces != 'all' else 'all',
                                  **({'cursor': cursor} if cursor else {})))


def _buckets(packet, dimension):
    return {row['key'][dimension]: row['records'] for row in packet['groups']['buckets']}


def test_documents_count_and_list_as_one_file_each_whatever_their_passages(served):
    counted = _counted(served, DOCUMENTS, group=['id_prefix'])
    listed = _listed(served, DOCUMENTS, include=['totals'])
    expected = {shown(document_id(workspace, path)) for workspace, path in TEXTS if workspace == WS}
    assert counted['totals'] == listed['totals'] == {'records': 3, 'doc_': 3}
    assert _buckets(counted, 'id_prefix') == {'doc_': 3}
    assert {item['id'] for item in listed['items']} == expected
    assert all(item['source_path'] and item['recorded_at'] and item['content'] for item in listed['items'])


def test_a_query_that_names_no_kind_reads_no_whole_document(served):
    """A file is not counted beside its own passages unless the request asks for both."""
    counted = _counted(served, {}, group=['id_prefix'])
    assert 'doc_' not in counted['totals'] and 'doc_' not in _buckets(counted, 'id_prefix')
    assert not any(item['id'].startswith('doc_') for item in _listed(served, {})['items'])
    both = _counted(served, {'id_prefix': ['corp_', 'doc_']}, group=['id_prefix'])
    assert _buckets(both, 'id_prefix') == {'corp_': both['totals']['corp_'], 'doc_': 3}
    assert both['totals']['records'] == both['totals']['corp_'] + 3


def test_words_are_read_in_the_whole_file_and_counted_as_they_are_listed(served):
    where = {**DOCUMENTS, 'contains': 'rebuild'}
    counted = _counted(served, where)
    listed = _listed(served, where, include=['full_text', 'totals'])
    assert counted['totals']['doc_'] == listed['totals']['doc_'] == 1
    assert [item['id'] for item in listed['items']] == [shown(document_id(WS, 'docs/notes.md'))]
    assert listed['full_text'][0]['content'] == TEXTS[WS, 'docs/notes.md']
    assert _counted(served, {**DOCUMENTS, 'contains': 'no_such_word_anywhere'})['totals']['doc_'] == 0


def test_the_same_path_in_two_selected_workspaces_is_two_documents(served):
    with closing(connections.open_db(served.base)) as conn:
        _write(conn, OTHER, 'docs/guide.md', '# Other guide\n\nSeparate file.\n')
        conn.commit()
    counted = _counted(served, DOCUMENTS, group=['origin_workspace'], workspaces='all')
    listed = _listed(served, DOCUMENTS, workspaces='all')
    assert counted['totals']['doc_'] == 5 and sorted(_buckets(counted, 'origin_workspace').values()) == [2, 3]
    assert len({item['id'] for item in listed['items']}) == 5
    assert sum(item['source_path'] == 'docs/guide.md' for item in listed['items']) == 2
    one = _counted(served, {**DOCUMENTS, 'origin_workspace': 'other'}, workspaces='all')
    assert one['totals']['doc_'] == 2


def test_a_document_listing_continues_to_every_file_once(served):
    with closing(connections.open_db(served.base)) as conn:
        for index in range(25):
            _write(conn, WS, f'pages/{index}.md', f'# Page {index}\n\nIndependent text.\n')
        conn.commit()
    first = _listed(served, DOCUMENTS)
    assert len(first['items']) == 20 and first.get('cursor')
    second = _listed(served, DOCUMENTS, cursor=first['cursor'])
    ids = [item['id'] for page in (first, second) for item in page['items']]
    assert len(ids) == len(set(ids)) == 28 and not second.get('cursor')


def test_a_records_file_is_read_through_every_unit_it_holds(served):
    from daecore.storage.index.document_writers import IndexedDocument, write_document

    units = ('x' * 497, 'tail_identifier')
    content = '\n\n'.join(units)
    with closing(connections.open_db(served.base)) as conn:
        write_document(conn, IndexedDocument(workspace_id=WS, source_path='data.jsonl', corpus_state='live',
                       input_sha256=hashlib.sha256(content.encode()).hexdigest(), outline=None, record_units=units))
        conn.commit()
    where = {**DOCUMENTS, 'contains': 'tail_identifier'}
    assert _counted(served, where)['totals']['doc_'] == 1
    listed = _listed(served, where, include=['full_text'])
    assert listed['full_text'] == [{'id': shown(document_id(WS, 'data.jsonl')), 'content': content}]


def test_a_document_is_among_the_records_a_memory_fact_cannot_describe(served):
    """A file has no retirement, so the inapplicable bucket counts and lists it."""
    where = {**DOCUMENTS, 'state': 'all', 'retired_how': ['inapplicable']}
    counted = _counted(served, {**DOCUMENTS, 'state': 'all'}, group=['retired_how'])
    assert _buckets(counted, 'retired_how') == {'inapplicable': 3}
    assert len(_listed(served, where)['items']) == _counted(served, where)['totals']['doc_'] == 3


def test_a_retired_selection_holds_no_document_and_says_which_kinds_it_read(served):
    """A file is always current, so asking for retired records leaves documents out of the question."""
    counted = _counted(served, {'id_prefix': ['mem_', 'doc_'], 'state': 'retired'})
    assert set(counted['totals']) == {'records', 'mem_'}
    assert _buckets(_counted(served, DOCUMENTS, group=['state']), 'state') == {'current': 3}


def test_a_condition_no_document_carries_is_refused_when_only_documents_are_asked():
    resolve = {'resolve_workspace': lambda name: name}
    with pytest.raises(FilterError, match='can hold only for mem_ and imp_ records, and id_prefix names doc_'):
        compile_filters({**DOCUMENTS, 'state': 'all', 'retired_how': ['replaced']}, **resolve)
    with pytest.raises(FilterError, match='named_file can hold only for mem_ and imp_ records, and id_prefix names corp_ and doc_'):
        compile_filters({'id_prefix': ['corp_', 'doc_'], 'named_file': 'guide.md'}, **resolve)
    with pytest.raises(FilterError, match='source_provider can hold only for imp_ records, and id_prefix names corp_ and doc_; '
                                          'drop that condition or name imp_ in id_prefix'):
        compile_filters({'id_prefix': ['corp_', 'doc_'], 'source_provider': 'codex'}, **resolve)
    # Imports carry it, so they are read and the documents are left out.
    assert compile_filters({'id_prefix': ['imp_', 'doc_'], 'source_provider': 'codex'}, **resolve).lanes == ('imp_',)


def test_a_file_an_import_mirrors_is_not_a_document_of_any_workspace(served):
    """A host's note file belongs to its source: its text is read as imported memory, never as a document."""
    from daecore.documents.outline import outline_document
    from daecore.storage.index.document_writers import IndexedDocument, write_document
    from tests._helpers.records import source_id_fixture

    text = '# Host notes\n\nMirrored words that only the import may serve.\n'
    with closing(connections.open_db(served.base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=source_id_fixture(), source_path='MEMORY.md', corpus_state='live', origin='imported',
            input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True)))
        conn.commit()
    listed = _listed(served, DOCUMENTS, workspaces='all', include=['totals'])
    assert listed['totals']['doc_'] == 4 and all(item['source_path'] != 'MEMORY.md' for item in listed['items'])
    assert _counted(served, {**DOCUMENTS, 'contains': 'mirrored'}, workspaces='all')['totals']['doc_'] == 0


def test_a_very_large_document_lists_with_a_preview_and_pages_its_whole_text(served):
    big = '# Big\n\n' + '\n\n'.join(f'Paragraph {index} of a long file with enough words to fill a page.'
                                    for index in range(4000)) + '\n\nThe closing_marker ends the file.\n'
    with closing(connections.open_db(served.base)) as conn:
        _write(conn, WS, 'docs/big.md', big)
        conn.commit()
    where = {**DOCUMENTS, 'contains': 'closing_marker'}
    result = served.browse(query={'where': where}, workspaces=['test'])
    listed = rendered(result)
    assert not result.is_error and [item['id'] for item in listed['items']] == [shown(document_id(WS, 'docs/big.md'))]
    assert len(result.content[0].text.encode()) < 16_000 and 'closing_marker' in listed['items'][0]['content']
    # Its whole text does not fit one reply: the body is cut and marked, and inspect pages the file.
    (body,) = rendered(served.browse(query={'where': where, 'include': ['full_text']}, workspaces=['test']))['full_text']
    assert body['shortened'] is True and body['original_chars'] == len(big) and big.startswith(body['content'])


def test_documents_take_their_place_in_date_order_among_memory_across_pages(served):
    """A dated file sorts by its date, an undated one after every date, whichever kinds share the listing."""
    from datetime import UTC, datetime

    from daecore.documents.outline import outline_document
    from daecore.storage.index.document_writers import IndexedDocument, write_document

    with closing(connections.open_db(served.base)) as conn:
        for day in range(1, 23):
            text = f'# Dated {day}\n\nWritten on day {day}.\n'
            write_document(conn, IndexedDocument(
                workspace_id=WS, source_path=f'dated/{day:02}.md', corpus_state='live',
                input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
                recorded_at=f'2026-09-{day:02}', time_basis='dated_in_document'))
        conn.commit()
    memory = served.store.remember('Saved between the dated files.', now=datetime(2026, 9, 10, 12, tzinfo=UTC)).record
    where = {'id_prefix': ['mem_', 'doc_']}
    pages, cursor = [], None
    while True:
        page = rendered(served.browse(query={'where': where, 'order': 'oldest_first'}, workspaces=['test'],
                                      **({'cursor': cursor} if cursor else {})))
        pages.append(page['items'])
        cursor = page.get('cursor')
        if not cursor:
            break
    listed = [item for page in pages for item in page]
    assert len(pages) == 2 and len(listed) == len({item['id'] for item in listed}) == 26
    dated = [item for item in listed if item.get('time_basis') != 'first_indexed']
    assert [item.get('source_path', 'memory') for item in dated] == [
        *(f'dated/{day:02}.md' for day in range(1, 11)), 'memory', *(f'dated/{day:02}.md' for day in range(11, 23))]
    assert shown(memory.id) == dated[10]['id']
    # The three files with no date of their own come after every dated record.
    assert [item['time_basis'] for item in listed[-3:]] == ['first_indexed'] * 3
    ranged = _counted(served, {**DOCUMENTS, 'recorded_from': '2026-09-05', 'recorded_to': '2026-09-09'})
    assert ranged['totals']['doc_'] == 5


def test_a_phrase_in_a_late_file_is_reached_at_once_or_by_following_the_cursor(served):
    """Words that few files hold name those files. A phrase whose words every file holds is confirmed a bounded
    number of files a page, and a page that found nothing yet says to continue."""
    with closing(connections.open_db(served.base)) as conn:
        for index in range(230):
            _write(conn, WS, f'many/{index:03}.md', f'# File {index}\n\nOrdinary words only.\n')
        _write(conn, WS, 'many/last.md', '# Last\n\nThe sought words only, ordinary here.\n')
        conn.commit()

    def walk(where):
        found, cursor, pages = [], None, 0
        while pages == 0 or cursor:
            page = rendered(served.browse(query={'where': where, 'include': ['totals']}, workspaces=['test'],
                                          **({'cursor': cursor} if cursor else {})))
            assert page['totals']['doc_'] == 1
            found += [item['source_path'] for item in page.get('items', [])]
            pages, cursor = pages + 1, page.get('cursor')
            assert pages < 10
        assert found == ['many/last.md'] and _counted(served, where)['totals']['doc_'] == 1
        return pages

    assert walk({**DOCUMENTS, 'contains': 'sought words', 'match': 'phrase'}) == 1
    assert walk({**DOCUMENTS, 'contains': 'only ordinary', 'match': 'phrase'}) > 1


def test_a_document_is_dated_by_the_rule_that_dates_its_passages(served):
    """A date of unknown provenance is still a date; a text that is no date leaves the file undated."""
    from daecore.documents.outline import outline_document
    from daecore.storage.index.document_writers import IndexedDocument, write_document

    stored = {'unknown.md': ('2026-09-10', 'unknown'), 'instant.md': ('2026-09-10T12:00:00Z', 'last_committed'),
              'odd.md': ('2026-09-10T12:00:00,500000Z', 'dated_in_document')}
    with closing(connections.open_db(served.base)) as conn:
        for name, (recorded_at, basis) in stored.items():
            text = f'# {name}\n\nDated text.\n'
            write_document(conn, IndexedDocument(
                workspace_id=WS, source_path=f'dates/{name}', corpus_state='live',
                input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
                recorded_at=recorded_at, time_basis=basis))
        conn.commit()
    day = {**DOCUMENTS, 'recorded_from': '2026-09-10', 'recorded_to': '2026-09-10'}
    listed = _listed(served, day, include=['totals'])
    assert {item['source_path']: item['time_basis'] for item in listed['items']} == {
        'dates/unknown.md': 'unknown', 'dates/instant.md': 'last_committed'}
    assert listed['totals']['doc_'] == _counted(served, day)['totals']['doc_'] == 2
    odd = next(item for item in _listed(served, DOCUMENTS)['items'] if item['source_path'] == 'dates/odd.md')
    assert odd['time_basis'] == 'first_indexed'


def test_the_links_report_reads_whole_documents_and_never_passages(served):
    """The guide links to the notes. Selected as a document it counts that link once, with or without its
    passages; its passages alone write no link, so the report has nothing to measure."""
    def report(id_prefix):
        return rendered(served.stats(query={'where': {'id_prefix': id_prefix}, 'reports': ['links']},
                                     workspaces=['test']))

    assert report(['doc_'])['links'] == report(['corp_', 'doc_'])['links']
    assert sum(value for value in report(['doc_'])['links']['written'].values() if isinstance(value, int)) >= 1
    passages = report(['corp_'])
    assert 'links' not in passages and [notice['code'] for notice in passages['notices']] == ['reports_empty']
