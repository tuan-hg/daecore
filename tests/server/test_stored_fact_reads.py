"""Pages, counts and word searches that stored facts decide equal the same files read one by one."""
from __future__ import annotations

import hashlib
import random
from contextlib import closing, contextmanager

import pytest

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.retrieval import lexical
from daecore.server.reads.dating import day_placement
from daecore.server.reads.exact import fetch_stats
from daecore.storage.index import chunk_projection, connections
from daecore.storage.index.document_writers import IndexedDocument, write_document
from daecore.time_utils import UTC_CALENDAR
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.evidence_ids import shown
from tests._helpers.replies import rendered
from tests.retrieval.test_unique_text_ranking import _put
from tests.server._link_fixture import WS
from tests.server._link_fixture import served as served
from tests.server.test_exact_search import add_passage
from tests.server.test_exact_search import exact_population as exact_population
from tests.server.test_number_order_and_measure import _request, _walk

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
DAYS, SIZES = ('2026-08-31', '2026-09-01', '2026-09-30', None, '2026-09-01T10:30:00Z', '2026-08-31T23:59:59.500000Z'), (40, 90, 400)


@pytest.fixture
def many(exact_population):
    """Passages that share few dates and sizes, some undated, beside passages no request here may read."""
    searcher, _, deps = exact_population
    passages = {}
    for number in range(72):
        day, size = DAYS[number % 11 % 6], SIZES[number % 5 % 3]
        passages[add_passage(searcher, f'{number:02d}.md', f'{number:02d} '.ljust(size, 'x'), day)] = (day, size)
    _put(searcher, 'other.md', 'Another workspace.', workspace='b')
    _put(searcher, 'gone.md', 'A withdrawn passage.', workspace='a', retired=True)
    return searcher, deps, passages


@pytest.fixture
def index_reads(many, monkeypatch):
    """Every statement a request runs on the index."""
    searcher, statements = many[0], []
    acquire = searcher.read_snapshot

    @contextmanager
    def observed(**kwargs):
        with acquire(**kwargs) as revision:
            searcher.conn.set_trace_callback(statements.append)
            try:
                yield revision
            finally:
                searcher.conn.set_trace_callback(None)

    monkeypatch.setattr(searcher, 'read_snapshot', observed)
    return statements


SELECTIONS = {
    'all': ({}, lambda day, size: True),
    'by size': ({'size': {'min': 60}}, lambda day, size: size >= 60),
    'undated': ({'dated': False}, lambda day, size: day is None),
    'dated and by size': ({'dated': True, 'size': {'max': 90}}, lambda day, size: day is not None and size <= 90),
    'a month': ({'recorded_from': '2026-09-01', 'recorded_to': '2026-09-30'}, lambda day, size: (day or '')[:7] == '2026-09'),
    'a month and by size': ({'recorded_from': '2026-09-01', 'recorded_to': '2026-09-30', 'size': {'max': 90}},
                            lambda day, size: (day or '')[:7] == '2026-09' and size <= 90),
    'none': ({'size': {'min': 5000}}, lambda day, size: False),
}


def test_every_page_continues_through_equal_dates_and_sizes(many, index_reads):
    """Passages of one date or size are ordered by id, found by walking the ids when many share it and a page takes
    few, and by sorting otherwise. Each passage comes once, in the order of the whole list."""
    _, deps, passages = many
    for per_page in (3, 20):
        for label, (where, holds) in SELECTIONS.items():
            chosen = {ident: facts for ident, facts in passages.items() if holds(*facts)}
            for descending in (True, False):
                # A passage without a date comes after every dated one, whichever way the dates run.
                by_date = [sorted((ident for ident, (day, _) in chosen.items() if (day is None) is undated),
                                  key=lambda ident: (chosen[ident][0] or '', ident), reverse=descending)
                           for undated in (False, True)]
                listed = _walk({'where': {'id_prefix': ['corp_'], **where},
                                'order': 'newest_first' if descending else 'oldest_first'}, deps, per_page=per_page)
                assert [item['id'] for item in listed] == [ident for part in by_date for ident in part], (
                    label, descending, per_page)
                listed = _walk({'where': {'id_prefix': ['corp_'], **where},
                                'order': {'by': 'size', 'desc': descending}}, deps, per_page=per_page)
                assert [item['id'] for item in listed] == sorted(
                    chosen, key=lambda ident: (chosen[ident][1], ident), reverse=descending), (label, descending, per_page)
    routes = [sql for sql in index_reads if 'ORDER BY c.id' in sql]
    assert any('INDEXED BY sqlite_autoindex_chunks_1' in sql for sql in routes)
    assert any('INDEXED BY idx_chunks_workspace_source' in sql for sql in routes)


def test_counts_and_measures_follow_every_condition(many, index_reads):
    searcher, deps, passages = many
    values = {'month': lambda day, size: day and day[:7], 'id_prefix': lambda day, size: 'corp_',
              'origin_workspace': lambda day, size: 'a'}
    for label, (where, holds) in SELECTIONS.items():
        chosen = [facts for facts in passages.values() if holds(*facts)]
        for group in ((), ('month',), ('month', 'id_prefix'), ('origin_workspace', 'month')):
            expected = {}
            for facts in chosen:
                held = expected.setdefault(tuple(values[dimension](*facts) for dimension in group), [0, 0])
                held[0] += 1
                held[1] += facts[1]
            found = fetch_stats(_request('fetch_stats', {
                'where': {'id_prefix': ['corp_'], **where}, 'measure': {'op': 'sum', 'of': 'size'},
                **({'group': list(group)} if group else {})}), **deps)
            assert found['complete'] and found['totals'].get('corp_', 0) == len(chosen), (label, group)
            assert found['measure']['records'] == len(chosen), (label, group)
            assert (found['measure']['value'] or 0) == sum(size for _, size in chosen), (label, group)
            if group:
                assert {tuple(row['key'][dimension] for dimension in group): [row['records'], row['value']]
                        for row in found['groups']['buckets']} == expected, (label, group)
    # An index holds every fact these counts read, so none of them opens a passage.
    with day_placement(searcher.conn, UTC_CALENDAR):
        plans = {row[3] for sql in set(index_reads) if ' chunks ' in sql
                 for row in searcher.conn.execute('EXPLAIN QUERY PLAN ' + sql)}
    opened = {step for step in plans if step.startswith(('SCAN', 'SEARCH')) and 'COVERING INDEX' not in step}
    assert any('COVERING INDEX idx_chunks_workspace_source' in step for step in plans)
    assert not {step for step in opened if step.split()[1] in ('c', 'chunks', 'passage', 'search_occurrences')}, opened


def test_a_range_of_dates_reads_the_same_by_lookup_and_from_the_facts(many, index_reads, monkeypatch):
    """A short range looks its passages up and a wide one reads every passage's facts, chosen from a sample."""
    searcher, deps, passages = many
    where = {'recorded_from': '2026-09-01', 'recorded_to': '2026-09-30'}
    chosen = sorted((day, ident) for ident, (day, _) in passages.items() if (day or '')[:7] == '2026-09')

    def counted(where):
        index_reads.clear()
        found = fetch_stats(_request('fetch_stats', {'where': {'id_prefix': ['corp_'], **where}, 'group': ['month']}), **deps)
        read_facts = any('INDEXED BY idx_chunks_workspace_source' in sql for sql in index_reads)
        return found['totals'].get('corp_', 0), [row['records'] for row in found['groups']['buckets']], read_facts

    # An index smaller than the sample is quick to read either way, and looks its passages up.
    for sample in (400, 40):
        monkeypatch.setattr('daecore.server.reads.exact._population._DATE_SAMPLE', sample)
        listed = _walk({'where': {'id_prefix': ['corp_'], **where}, 'order': 'oldest_first'}, deps, per_page=5)
        assert [item['id'] for item in listed] == [ident for _, ident in chosen]
        assert counted(where) == (len(chosen), [len(chosen)], sample == 40)
    assert counted({'recorded_from': '2020-01-01', 'recorded_to': '2020-12-31'}) == (0, [], False)
    # Removed passages leave their row numbers behind, so most of a sample can meet nothing.
    monkeypatch.setattr('daecore.server.reads.exact._population._DATE_SAMPLE', 400)
    with closing(connections.open_db(searcher.resolved_db_path)) as conn:
        conn.execute('UPDATE chunks SET rowid = rowid + 3000')
        conn.commit()
    assert counted(where) == (len(chosen), [len(chosen)], True)


WORDS = ('alpha', 'beta', 'gamma', 'delta', 'port_3001', 'epsilon-zeta', 'tail.identifier')


def _file(conn, path, text, cuts):
    """One indexed file whose passages end at ``cuts``, so a word a cut falls inside is whole in no passage."""
    parts = [text[low:high] for low, high in zip((0, *cuts), (*cuts, len(text)), strict=True)]
    parts = [part for part in parts if part.strip()]
    for number, part in enumerate(parts):
        chunk, = project_chunks([make_chunk(part, source_path=path, section_path=str(number), workspace_id=WS)])
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[.25] * 3, now_epoch=0)
    write_document(conn, IndexedDocument(
        workspace_id=WS, source_path=path, corpus_state='live', input_sha256=hashlib.sha256(text.encode()).hexdigest(),
        outline=outline_document(text, markdown=True)), parts)


@pytest.mark.parametrize('naming_texts', [0, 20_000])
def test_a_file_is_found_by_the_words_of_its_whole_text(served, monkeypatch, naming_texts):
    """Its words can lie in different passages, or be cut by one, and a common word is looked up another way."""
    monkeypatch.setattr(lexical, '_NAMING_TEXTS', naming_texts)
    rng, texts = random.Random(48), {}
    with closing(connections.open_db(served.base)) as conn:
        for number in range(40):
            words = [rng.choice(WORDS) if rng.random() < .15 else f'filler{rng.randrange(9)}' for _ in range(12)]
            text = f'# Notes {number}\n\n' + ' '.join(words) + '\n'
            _file(conn, f'cut/{number}.md', text, sorted(rng.sample(range(12, len(text) - 2), 3)))
            texts[shown(document_id(WS, f'cut/{number}.md'))] = text
        conn.commit()
    # A memory that holds the same words names no file.
    served.store.remember('Memory holds alpha beta gamma as well.')
    asked = [({'contains': word}, lambda text, word=word: word in text) for word in (*WORDS, 'filler3', 'absentword')]
    for first, second in (('alpha', 'beta'), ('gamma', 'port_3001'), ('epsilon-zeta', 'absentword'), ('delta', 'filler1')):
        pair = f'{first} {second}'
        asked += [({'contains': pair, 'match': 'all'}, lambda text, a=first, b=second: a in text and b in text),
                  ({'contains': pair, 'match': 'any'}, lambda text, a=first, b=second: a in text or b in text)]
    found = 0
    for where, holds in asked:
        query = {'where': {'id_prefix': ['doc_'], **where}}
        expected = {ident for ident, text in texts.items() if holds(text)}
        seen, cursor = set(), None
        while True:
            page = rendered(served.browse(query=query, workspaces=['test'], **({'cursor': cursor} if cursor else {})))
            seen |= {item['id'] for item in page['items']}
            if not (cursor := page.get('cursor')):
                break
        assert seen == expected, where
        counted = rendered(served.stats(query=query, workspaces=['test']))
        assert counted['totals'].get('doc_', 0) == len(expected), where
        found += bool(expected)
    assert found >= 10
