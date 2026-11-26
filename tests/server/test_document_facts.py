"""A file's path, format and headings select and split passages and whole documents."""
from __future__ import annotations

import hashlib
from contextlib import closing
from itertools import combinations

import pytest

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.memory.filter_request import compile_filters
from daecore.memory.filtering import FilterError
from daecore.server.reads.bucket_listing import group_listing
from daecore.storage.index import chunk_projection, connections
from daecore.storage.index.document_writers import IndexedDocument, write_document
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.evidence_ids import shown
from tests._helpers.replies import rendered
from tests.server._link_fixture import TEXTS, WS
from tests.server._link_fixture import served as served

DOCUMENTS = {'id_prefix': ['doc_']}
PASSAGES = {'id_prefix': ['corp_']}


def _counted(served, where, group=None):
    return rendered(served.stats(query={'where': where, **({'group': group} if group else {})}, workspaces=['test']))


def _listed(served, where):
    return rendered(served.browse(query={'where': where}, workspaces=['test']))


def _buckets(packet, dimension):
    return {row['key'][dimension]: row['records'] for row in packet['groups']['buckets']}


@pytest.fixture
def files(served):
    """The fixture's three markdown files, plus a plain text file, a records file and passages of two files."""
    plain = 'Plain words with no heading.\n'
    units = ('first unit', 'second unit')
    with closing(connections.open_db(served.base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='notes/log.txt', corpus_state='live',
            input_sha256=hashlib.sha256(plain.encode()).hexdigest(), outline=outline_document(plain, markdown=False)))
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='data/rows.jsonl', corpus_state='live',
            input_sha256=hashlib.sha256('\n\n'.join(units).encode()).hexdigest(), outline=None, record_units=units))
        for section, text in (('# Notes', TEXTS[WS, 'docs/notes.md']), ('# Notes > Later', 'A later passage of the notes.')):
            passage = project_chunks([make_chunk(text, source_path='docs/notes.md', section_path=section,
                                                 workspace_id=WS)])[0]
            chunk_projection.insert_chunk(conn, chunk=passage, embedding=[0.25] * 3, now_epoch=0)
        conn.commit()
    return served


def test_a_path_selects_the_passages_of_one_file_and_its_document(files):
    files.store.remember('A memory comes from no file, whatever path is asked for.')
    listed = _listed(files, {'source_path': 'docs/notes.md'})
    # Memory names no file of its own, so only the passages are read.
    counted = rendered(files.browse(query={'where': {'source_path': 'docs/notes.md'}, 'include': ['totals']},
                                    workspaces=['test']))
    assert set(counted['totals']) == {'records', 'corp_'}
    assert len(listed['items']) == 2 and {item['source_path'] for item in listed['items']} == {'docs/notes.md'}
    assert _counted(files, {'source_path': 'docs/notes.md'})['totals'] == {'records': 2, 'corp_': 2}
    whole = _listed(files, {**DOCUMENTS, 'source_path': 'docs/notes.md'})
    assert [item['id'] for item in whole['items']] == [shown(document_id(WS, 'docs/notes.md'))]
    assert _counted(files, {'id_prefix': ['corp_', 'doc_'], 'source_path': 'docs/notes.md'})['totals'] == {
        'records': 3, 'corp_': 2, 'doc_': 1}
    assert not _listed(files, {'source_path': 'docs/absent.md'}).get('items')


def test_a_path_is_matched_as_stored_and_never_trimmed(files):
    """Two files can differ only by a space in their names; each bucket lists its own file."""
    with closing(connections.open_db(files.base)) as conn:
        for path in (' spaced.md', 'spaced.md'):
            passage = project_chunks([make_chunk(f'Words of {path!r}.', source_path=path, section_path='# Top',
                                                 workspace_id=WS)])[0]
            chunk_projection.insert_chunk(conn, chunk=passage, embedding=[0.25] * 3, now_epoch=0)
        conn.commit()
    counted = _buckets(_counted(files, PASSAGES, group=['document']), 'document')
    assert counted[' spaced.md'] == counted['spaced.md'] == 1
    for path in (' spaced.md', 'spaced.md'):
        listed = _listed(files, {**PASSAGES, 'source_path': path})
        assert [item['source_path'] for item in listed['items']] == [path]


def test_passages_split_by_their_document_and_each_bucket_lists_with_its_path(files):
    counted = _counted(files, PASSAGES, group=['document'])
    assert _buckets(counted, 'document') == {'docs/guide.md': 1, 'docs/notes.md': 2}
    for path, records in _buckets(counted, 'document').items():
        listed = _listed(files, {**PASSAGES, 'source_path': path})
        assert len(listed['items']) == records and all(item['source_path'] == path for item in listed['items'])


def test_documents_split_by_how_they_were_read(files):
    counted = _counted(files, DOCUMENTS, group=['format'])
    assert _buckets(counted, 'format') == {'markdown': 3, 'text': 1, 'records': 1}
    for name, records in _buckets(counted, 'format').items():
        assert _counted(files, {**DOCUMENTS, 'format': [name]})['totals']['doc_'] == records
    listed = _listed(files, {**DOCUMENTS, 'format': ['text', 'records']})
    assert sorted(item['source_path'] for item in listed['items']) == ['data/rows.jsonl', 'notes/log.txt']


def test_a_heading_selects_documents_by_its_exact_title(files):
    listed = _listed(files, {**DOCUMENTS, 'heading': 'Guide'})
    assert [item['source_path'] for item in listed['items']] == ['docs/guide.md']
    assert _counted(files, {**DOCUMENTS, 'heading': 'Guide'})['totals']['doc_'] == 1
    # The title as written: neither another case nor a word of the text under it.
    for other in ('guide', 'installer', 'Guid'):
        assert not _listed(files, {**DOCUMENTS, 'heading': other}).get('items')


def test_a_fact_of_a_file_is_inapplicable_to_what_cannot_carry_it(files):
    files.store.remember('A memory names no document of its own.')
    by_document = _counted(files, {}, group=['document'])
    assert _buckets(by_document, 'document') == {'docs/guide.md': 1, 'docs/notes.md': 2, 'inapplicable': 1}
    by_format = _counted(files, {'id_prefix': ['mem_', 'corp_', 'doc_']}, group=['format'])
    assert _buckets(by_format, 'format') == {'inapplicable': 4, 'markdown': 3, 'text': 1, 'records': 1}
    assert _buckets(_counted(files, DOCUMENTS, group=['document']), 'document') == {'inapplicable': 5}


def test_a_count_s_listing_keeps_its_conditions_as_browse_takes_them(files):
    # Replies name some internal fields differently; a suggested call's arguments are never renamed.
    where = {**DOCUMENTS, 'heading': 'Guide'}
    counted = _counted(files, where, group=['format'])
    call, = counted['next']
    assert call['arguments']['query']['where'] == {**where, 'format': ['markdown']}, call
    listed = rendered(files.browse(query={**call['arguments']['query'], 'include': ['totals']},
                                   workspaces=call['arguments']['workspaces']))
    assert listed['totals']['records'] == counted['groups']['buckets'][0]['records'] == 1, listed


# The groupings a count of memory, passages and whole documents takes, alone and in every pair.
FILE_DIMENSIONS = ['id_prefix', 'document', 'format', 'size', 'origin_workspace', 'week', 'recorded_within', 'state']
FILE_GROUPS = [[dimension] for dimension in FILE_DIMENSIONS] + list(map(list, combinations(FILE_DIMENSIONS, 2)))


@pytest.mark.parametrize('where', [{}, {'id_prefix': ['corp_', 'doc_']}, {'id_prefix': ['mem_', 'corp_', 'doc_']}])
def test_every_file_group_lists_back_exactly_what_it_counted(files, where):
    files.store.remember('A memory names no document of its own.')
    for group in FILE_GROUPS:
        counted = _counted(files, where, group=group)
        # Old files fall in no rolling window, so a group list can be empty.
        assert 'groups' in counted, (group, counted)
        for bucket in counted['groups']['buckets']:
            found = group_listing({'where': where, 'group': group}, bucket['key'])
            if found is None:
                # A memory saved outside any workspace is in no group a condition selects.
                assert bucket['key'].get('origin_workspace', '') is None, (group, bucket)
                continue
            listed = rendered(files.browse(query={**found[0], 'include': ['totals']}, workspaces=['test']))
            assert listed['totals']['records'] == bucket['records'], (group, bucket, found[0], listed)


@pytest.mark.parametrize('where, message', [
    ({'heading': 'Guide'}, 'heading can hold only for doc_ records, and id_prefix reads mem_ and imp_ and corp_ unless '
                           'given; drop that condition or name doc_ in id_prefix'),
    ({'id_prefix': ['corp_'], 'format': ['markdown']}, 'format can hold only for doc_ records, and id_prefix names corp_'),
    ({'id_prefix': ['mem_'], 'source_path': 'docs/guide.md'}, 'source_path can hold only for corp_ and doc_ records'),
])
def test_a_condition_no_kind_read_can_meet_is_refused_with_the_kind_to_name(where, message):
    with pytest.raises(FilterError, match=message):
        compile_filters(where, resolve_workspace=lambda name: name)
