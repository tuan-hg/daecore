"""Sizes and counts select and split records, and every counted bucket lists exactly its records."""
from __future__ import annotations

import hashlib
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.filtering import FilterError, compile_filters
from daecore.server.reads.exact import (
    compile_request,
    continuation_for,
    fetch_stats,
    read_exact_page,
)
from daecore.storage.index import connections
from daecore.storage.index.document_writers import IndexedDocument, write_document
from tests._helpers.evidence_ids import shown
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.records import commit_test_records, make_record, source_id_fixture
from tests._helpers.replies import rendered
from tests.server._link_fixture import TEXTS, WS, _remember
from tests.server._link_fixture import served as served
from tests.server.test_exact_search import add_passage
from tests.server.test_exact_search import exact_population as exact_population

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 9, 12, tzinfo=UTC)
BOTH = {'id_prefix': ['mem_', 'corp_']}
EDGES = {499: '<500', 500: '500-1999', 1999: '500-1999', 2000: '2000-7999', 7999: '2000-7999', 8000: '8000+'}


def _request(tool, query):
    return compile_request(tool, query, resolve_workspace=lambda value: value)


def _ids(where, deps):
    request = _request('browse', {'where': where})
    ids, cursor = set(), None
    while True:
        page = read_exact_page(request, **deps, cursor=cursor)
        selected = {item.id for item in page.matches}
        assert not ids & selected
        ids.update(selected)
        cursor = continuation_for(page.prefix())
        if cursor is None:
            return ids


def _counted(served, where, group=None):
    return rendered(served.stats(query={'where': where, **({'group': group} if group else {})}, workspaces=['test']))


def _listed(served, where):
    packet = rendered(served.browse(query={'where': where}, workspaces=['test']))
    return packet, {item['id'] for item in packet.get('items', [])}


def _buckets(packet, dimension):
    return {row['key'][dimension]: row['records'] for row in packet['groups']['buckets']}


def test_size_buckets_and_ranges_agree_at_every_character_boundary(exact_population):
    searcher, database, deps = exact_population
    expected = {label: set() for label in EDGES.values()}
    sizes, records = {}, []
    for size, label in EDGES.items():
        record = make_record('界' * size, created_at=NOW)
        records.append(record)
        passage = add_passage(searcher, f'{size}.md', '文' * size, '2026-11-09')
        expected[label].update({record.id, passage})
        sizes.update({record.id: size, passage: size})
    commit_test_records(database, records)
    result = fetch_stats(_request('fetch_stats', {'where': BOTH, 'group': ['size']}), **deps)
    assert result['complete'], result
    assert {row['key']['size']: row['records'] for row in result['groups']['buckets']} == {
        label: len(members) for label, members in expected.items()}
    for label, members in expected.items():
        assert _ids({**BOTH, 'size': label}, deps) == members
    # A range is the same question without a bucket's edges.
    assert _ids({**BOTH, 'size': {'min': 500, 'max': 1999}}, deps) == expected['500-1999']
    assert _ids({**BOTH, 'size': {'min': 2000}}, deps) == expected['2000-7999'] | expected['8000+']
    assert _ids({**BOTH, 'size': {'max': 499}}, deps) == expected['<500']
    assert _ids({**BOTH, 'size': {'min': 1999, 'max': 2000}}, deps) == {
        record for record, size in sizes.items() if size in (1999, 2000)}


def test_a_size_counts_text_after_the_frame_its_source_added(exact_population):
    from daecore.memory.records.origin_rights import HEADER_LENGTH_KEY

    searcher, database, deps = exact_population
    frame = 'Title line\n\n'
    framed = add_passage(searcher, 'framed.md', frame + 'p' * 500, '2026-11-09', header_length=len(frame))
    plain = add_passage(searcher, 'plain.md', 'q' * 499, '2026-11-09')
    mirrored = make_record('# Notes\n\n' + 'm' * 600, origin='imported', created_at=NOW,
                           metadata={HEADER_LENGTH_KEY: len('# Notes\n\n')})
    commit_test_records(database, [mirrored])
    deps['policy_snapshot']()['consent'] = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
    every = {'id_prefix': ['imp_', 'corp_']}
    assert _ids({**every, 'size': {'min': 500, 'max': 500}}, deps) == {framed}
    assert _ids({**every, 'size': {'min': 600, 'max': 600}}, deps) == {mirrored.id}
    assert _ids({**every, 'size': '<500'}, deps) == {plain}


def test_a_size_counts_every_character_a_memory_holds(exact_population):
    _, database, deps = exact_population
    # SQLite's own length stops at a NUL character, which a memory may hold.
    record = make_record('a\x00' + 'x' * 499, created_at=NOW)
    commit_test_records(database, [record])
    assert _ids({'id_prefix': ['mem_'], 'size': {'min': 501, 'max': 501}}, deps) == {record.id}
    grouped = fetch_stats(_request('fetch_stats', {'where': {'id_prefix': ['mem_']}, 'group': ['size']}), **deps)
    assert {row['key']['size']: row['records'] for row in grouped['groups']['buckets']} == {'500-1999': 1}


@pytest.mark.parametrize('frame', ['"7"', '508', '-1', 'true'])
def test_a_size_the_record_reader_refuses_is_never_guessed(exact_population, frame):
    from daecore.memory.records.origin_rights import HEADER_LENGTH_KEY

    _, database, deps = exact_population
    mirrored = make_record('# Notes' + 'm' * 500, origin='imported', created_at=NOW, metadata={HEADER_LENGTH_KEY: 7})
    commit_test_records(database, [mirrored])
    deps['policy_snapshot']()['consent'] = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
    # A stored frame that is not a whole number within the text, as damage could leave it.
    database._connection().execute(
        f"UPDATE records SET payload=json_set(payload, '$.metadata.{HEADER_LENGTH_KEY}', json(?)) WHERE id=?",
        (frame, mirrored.id))
    database._connection().commit()
    imports = {'id_prefix': ['imp_']}
    for query in ({'where': imports, 'group': ['size']}, {'where': {**imports, 'size': {'min': 0}}}):
        counted = fetch_stats(_request('fetch_stats', query), **deps)
        assert counted['complete'] is False and counted['reason'] == 'a memory record could not be read'
    page = read_exact_page(_request('browse', {'where': {**imports, 'size': {'min': 0}}}), **deps)
    assert not page.matches and [omission.code for omission in page.omissions] == ['memory_record_unreadable']


def test_a_whole_document_is_sized_by_its_text(served):
    long_text = '# Long\n\n' + 'w' * 2500 + '\n'
    with closing(connections.open_db(served.base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path='docs/long.md', corpus_state='live',
            input_sha256=hashlib.sha256(long_text.encode()).hexdigest(), outline=outline_document(long_text, markdown=True)))
        conn.commit()
    documents = {'id_prefix': ['doc_']}
    assert _buckets(_counted(served, documents, group=['size']), 'size') == {'<500': 3, '2000-7999': 1}
    long_id = shown(document_id(WS, 'docs/long.md'))
    for where in ({**documents, 'size': '2000-7999'}, {**documents, 'size': {'min': len(long_text), 'max': len(long_text)}}):
        assert _listed(served, where)[1] == {long_id}
        assert _counted(served, where)['totals']['doc_'] == 1
    small = {**documents, 'size': {'max': max(len(text) for text in TEXTS.values())}}
    assert len(_listed(served, small)[1]) == _counted(served, small)['totals']['doc_'] == 3


def test_lineage_counts_the_memories_that_share_a_correction_history(served):
    old = served.store.remember('The former setting.', now=NOW).record
    new = served.store.remember('The replacement setting.', now=NOW).record
    alone = served.store.remember('A memory nothing ever corrected.', now=NOW).record
    supersede_record(served.store, old.id, CorrectionRequest(
        reason='Replace the old setting.', now=NOW + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(served.store, old.id, winner=new),
    ), replacement=Replacement(new))
    everything = {'id_prefix': ['mem_'], 'state': 'all'}
    expected = {'2': {shown(old.id), shown(new.id)}, '1': {shown(alone.id)}}
    assert _buckets(_counted(served, everything, group=['lineage_members']), 'lineage_members') == {'2': 2, '1': 1}
    for label, members in expected.items():
        assert _listed(served, {**everything, 'lineage_members': label})[1] == members
        assert _counted(served, {**everything, 'lineage_members': label})['totals']['mem_'] == len(members)
    assert _listed(served, {**everything, 'lineage_members': {'min': 2}})[1] == expected['2']
    # Only the replacement is current, and it still has two in its history.
    assert _listed(served, {'id_prefix': ['mem_'], 'lineage_members': '2'})[1] == {shown(new.id)}
    # A passage has no correction history.
    with_passages = _counted(served, {'state': 'all'}, group=['lineage_members'])
    assert _buckets(with_passages, 'lineage_members') == {'2': 2, '1': 1, 'inapplicable': 1}


def test_citations_count_what_an_owned_memory_cites(served):
    citing = _remember(served, 'The installer runs twice.', (WS, 'docs/guide.md'))
    twice = _remember(served, 'Two files say how to start.', (WS, 'docs/guide.md'), (WS, 'docs/notes.md'))
    bare = _remember(served, 'A memory that cites nothing.')
    packet, cited = _listed(served, {'citations': {'min': 1}})
    # Only owned memory makes citations, so no other kind is read.
    assert packet['population']['id_prefix'] == ['mem_']
    assert cited == {shown(citing), shown(twice)}
    assert _listed(served, {'citations': {'min': 2}})[1] == {shown(twice)}
    assert _listed(served, {'citations': {'max': 0}})[1] == {shown(bare)}
    assert _counted(served, {'citations': {'min': 1, 'max': 1}})['totals'] == {
        'records': 1, 'mem_': 1, 'imp_': 0, 'corp_': 0}


def test_a_citation_count_never_reads_an_imported_memory(exact_population):
    _, database, deps = exact_population
    owned = make_record('An owned memory that cites nothing.', created_at=NOW)
    imported = make_record('A mirrored note, which makes no citation of its own.', origin='imported', created_at=NOW)
    commit_test_records(database, [owned, imported])
    deps['policy_snapshot']()['consent'] = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
    assert _ids({'id_prefix': ['mem_', 'imp_']}, deps) == {owned.id, imported.id}
    assert _ids({'citations': {'max': 0}}, deps) == {owned.id}
    counted = fetch_stats(_request('fetch_stats', {'where': {'citations': {'max': 0}}}), **deps)
    assert counted['totals'] == {'records': 1, 'mem_': 1, 'imp_': 0, 'corp_': 0}


def test_passages_count_what_a_whole_document_was_cut_into(served):
    documents = {'id_prefix': ['doc_']}
    packet, cut = _listed(served, {**documents, 'passages': {'min': 1}})
    assert cut == {shown(document_id(WS, 'docs/guide.md'))}
    assert len(_listed(served, {**documents, 'passages': {'max': 0}})[1]) == 2
    assert _counted(served, {**documents, 'passages': {'min': 1}})['totals']['doc_'] == 1


@pytest.mark.parametrize('where, message', [
    ({'size': 'huge'}, 'size must be one of <500, 500-1999, 2000-7999, 8000\\+, or an object with min, max or both'),
    ({'size': {'min': 5, 'max': 2}}, 'size.min must not be above size.max'),
    ({'size': {'min': -1}}, 'each a whole number of 0 or more'),
    ({'size': {}}, 'size must be one of'),
    ({'size': {'min': 1.5}}, 'each a whole number of 0 or more'),
    ({'size': {'least': 1}}, 'size must be one of'),
    ({'id_prefix': ['mem_'], 'citations': '1'}, 'citations must be an object with min, max or both'),
    ({'id_prefix': ['corp_'], 'lineage_members': '2'}, 'lineage_members can hold only for mem_ and imp_ records'),
    ({'passages': {'min': 1}}, 'passages can hold only for doc_ records, and id_prefix reads mem_ and imp_ and corp_'),
])
def test_a_number_condition_that_cannot_be_answered_is_refused(where, message):
    with pytest.raises(FilterError, match=message):
        compile_filters(where, resolve_workspace=lambda name: name)
