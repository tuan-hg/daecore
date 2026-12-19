"""Native keyword state shares the encrypted source transaction and exact tokens."""
from __future__ import annotations

import hashlib
import random
import sqlite3

import numpy as np
import pytest
from daecore_core import sqlcipher

from daecore.retrieval.channel_fusion import LANE_DEPTH
from daecore.retrieval.lexical import RANK_DEPTH, nominations
from daecore.storage import native
from daecore.storage.index import lexical, metadata
from daecore.storage.index.connections import open_db, open_db_readonly
from daecore.storage.index.errors import SchemaMismatchError
from tests._helpers.earlier_words import earlier_word_rule


@pytest.fixture
def catalog(tmp_path):
    path = tmp_path / 'index.enc'
    key = bytes(range(32))
    conn = open_db(path, encryption_key=key)
    conn.execute('CREATE TABLE search_atoms(atom_id INTEGER PRIMARY KEY, text_sha256_bytes BLOB NOT NULL, '
                 'text_sha256 TEXT GENERATED ALWAYS AS (lower(hex(text_sha256_bytes))) VIRTUAL, '
                 'content_length INTEGER NOT NULL)')
    conn.execute('CREATE INDEX search_atom_hash_lookup ON search_atoms(atom_id,text_sha256_bytes)')
    lexical.initialize(conn)
    conn.execute(f'CREATE TRIGGER atom_insert AFTER INSERT ON search_atoms BEGIN {lexical.INSERT_BODY} END')
    conn.execute(f'CREATE TRIGGER atom_delete AFTER DELETE ON search_atoms BEGIN {lexical.DELETE_BODY} END')
    conn.commit()
    try:
        yield conn, path, key
    finally:
        conn.close()


def _put(conn, atom, content, *, digest=None):
    conn.payloads.stage(content.encode())
    conn.execute('INSERT INTO search_atoms VALUES(?,?,?)',
                 (atom, bytes.fromhex(digest) if digest else hashlib.sha256(content.encode()).digest(), len(content)))


def test_nested_commit_cannot_publish_a_document_before_its_payloads(catalog):
    conn, _, _ = catalog
    conn.execute('BEGIN IMMEDIATE')
    with pytest.raises(RuntimeError, match='nested'):
        with conn.publication(document=True):
            _put(conn, 1, 'must remain private')
            conn.commit()
    assert not conn.in_transaction
    assert conn.execute('SELECT count(*) FROM search_atoms').fetchone()[0] == 0
    _put(conn, 1, 'retry')
    conn.commit()
    lexical.verify_integrity(conn)


def test_unfinished_keyword_tail_cannot_escape_its_transaction(catalog):
    conn, _, _ = catalog
    conn.execute('BEGIN')
    directory = lexical.Directory(lambda: conn, writable=True)
    directory.create('unfinished')
    directory.write('unfinished', 0, b'partial tail')
    with pytest.raises(SchemaMismatchError, match='unfinished'):
        directory.size('unfinished')
    with pytest.raises(SchemaMismatchError, match='Unfinished'):
        conn.commit()
    assert conn.execute("SELECT 1 FROM lexical_files WHERE name='unfinished'").fetchone() is None
    conn.execute('BEGIN')
    replacement = lexical.Directory(lambda: conn, writable=True)
    replacement.create('unfinished')
    replacement.write('unfinished', 0, b'new ')
    replacement.write('unfinished', 4, b'contents')
    replacement.finish('unfinished', 12)
    conn.commit()
    assert lexical.Directory(lambda: conn).read('unfinished', 0, 12) == b'new contents'


def test_each_commit_finds_unfinished_keyword_files_without_reading_every_file(catalog):
    """The check every index transaction makes stays a lookup however many segment files the index holds."""
    conn, _, _ = catalog
    plan = [row[3] for row in conn.execute('EXPLAIN QUERY PLAN SELECT 1 FROM lexical_files WHERE complete=0 LIMIT 1')]
    assert plan == ['SEARCH lexical_files USING COVERING INDEX lexical_file_completion (complete=?)']


def _rank(conn, queries, *, reader=None, watched=(), depth=LANE_DEPTH):
    module = native.load()
    _, count, length = lexical.read_state(conn)
    words = lexical.tokenizer(conn)
    forms = []
    for query in queries:
        form = []
        for word, _, _ in words.tokens(query):
            row = conn.execute('SELECT documents FROM lexical_terms WHERE term=?', (word,)).fetchone()
            form.append((word, row[0] if row else 0))
        forms.append(form)
    rows = conn.execute('SELECT atom_id FROM search_atoms ORDER BY atom_id').fetchall()
    masks = {}
    for (atom,) in rows:
        mask = masks.setdefault(atom // native.BLOCK_ROWS, bytearray(native.BLOCK_ROWS // 8))
        mask[(atom % native.BLOCK_ROWS) // 8] |= 1 << (atom % 8)
    if reader is None:
        reader = module.Reader(lexical.Directory(lambda: conn), count, lexical.PAGE_CACHE_BYTES)
    return reader.rank(forms, length / count if count else 0, [(block, bytes(mask)) for block, mask in masks.items()], native.BLOCK_ROWS, depth, list(watched))


def test_sqlite_and_sqlcipher_tokenizers_keep_independent_provider_state(catalog):
    conn, _, _ = catalog
    plain = sqlite3.connect(':memory:')
    try:
        plain.execute("CREATE VIRTUAL TABLE words USING fts5(content,tokenize='unicode61')")
        plain.execute("CREATE VIRTUAL TABLE vocabulary USING fts5vocab(words,'instance')")
        left, right = lexical.tokenizer(plain), lexical.tokenizer(conn)
        text = 'Straße STRASSE Đường phố Việt Nam İstanbul IĞDIR Café'
        plain.execute('INSERT INTO words VALUES(?)', (text,))
        expected = [r[0] for r in plain.execute('SELECT term FROM vocabulary ORDER BY offset')]
        for tokenizer in (left, right, left, right):
            assert [word for word, _, _ in tokenizer.tokens(text)] == expected
    finally:
        plain.close()


def test_native_rank_matches_full_precision_fts_and_shares_query_forms(catalog):
    conn, _, _ = catalog
    reference = sqlite3.connect(':memory:')
    reference.execute('CREATE VIRTUAL TABLE words USING fts5(content)')
    texts = ['common Straße road', 'common common street', 'rare Straße', 'other unrelated', 'Đường phố']
    try:
        for atom, content in enumerate(texts, 1):
            _put(conn, atom, content)
            reference.execute('INSERT INTO words(rowid,content) VALUES(?,?)', (atom, content))
        conn.commit()
        queries = ['common Straße', 'rare common', 'Đường phố']
        together = _rank(conn, queries)
        for query, found in zip(queries, together, strict=True):
            assert _rank(conn, [query])[0] == found
            terms = lexical.tokenizer(conn).tokens(query)
            match = ' OR '.join('"' + word + '"' for word, _, _ in terms)
            expected = reference.execute('SELECT rowid,-bm25(words) FROM words WHERE words MATCH ?', (match,)).fetchall()
            expected.sort(key=lambda row: (-row[1], hashlib.sha256(texts[row[0] - 1].encode()).hexdigest()))
            assert [row[0] for row in found] == [row[0] for row in expected]
            np.testing.assert_allclose([row[1] for row in found], [row[1] for row in expected], atol=1e-14, rtol=1e-14)
    finally:
        reference.close()


def test_complete_match_bits_join_sql_in_a_readonly_snapshot(catalog):
    from daecore.retrieval.lexical import match_parameter, matching

    conn, path, key = catalog
    for atom in (1, 8, 65535, 65536, 65537):
        _put(conn, atom, f'anchor {atom}')
    _put(conn, 99, 'unrelated')
    conn.commit()
    reader = open_db_readonly(path, encryption_key=key, allow_wal=True)
    try:
        reader.execute('BEGIN')
        for _ in range(2):
            bits = match_parameter(matching(lambda: reader, ['anchor']))
            found = [row[0] for row in reader.execute('SELECT atom_id FROM daecore_matches(?) ORDER BY atom_id', (bits,))]
            assert found == [1, 8, 65535, 65536, 65537]
        assert reader.execute('PRAGMA query_only').fetchone()[0] == 1
        assert not reader.execute('SELECT 1 FROM sqlite_temp_master').fetchone()
    finally:
        reader.close()


def test_membership_rejects_malformed_or_repeated_blocks(catalog):
    conn, _, _ = catalog
    lexical.tokenizer(conn)
    block = (0).to_bytes(8, 'little') + bytes(native.BLOCK_ROWS // 8)
    for value in (b'x', block + block, (2**63).to_bytes(8, 'little') + block[8:]):
        with pytest.raises(sqlcipher.DatabaseError):
            conn.execute('SELECT * FROM daecore_matches(?)', (value,)).fetchall()


def test_query_words_remain_literal_and_bounded(native_text_searcher):
    from daecore.retrieval.lexical import retrieve
    from daecore.retrieval.selection import ChunkSelection
    from tests.retrieval.test_unique_text_ranking import _put

    conn = native_text_searcher.conn
    _put(native_text_searcher, 'words.md', 'a b foo bar idr 007 why not this')
    _put(native_text_searcher, 'late.md', 'term32')

    def ranked(*queries):
        return retrieve(lambda: conn, None, list(queries), ChunkSelection.corpus())

    assert ranked('a! b?') == [[]]
    assert ranked('foo bar')[0] and ranked('idr-007') == ranked('idr 007')
    assert ranked('why NOT this') == ranked('why not this')
    assert ranked(' '.join(f'term{i}' for i in range(33))) == [[]]
    assert ranked('term32')[0]


@pytest.mark.parametrize(('text', 'stored'), [
    ('先备份数据库。', {'先备', '备份', '份数', '数据', '据库'}),
    ('設定ファイル', {'設定', '定フ', 'ファ', 'ァイ', 'イル'}),
    ('佐々木、猫', {'佐々', '々木', '猫'}),
    ('用API v2调用', {'用', 'api', 'v2', '调用'}),
])
def test_chinese_and_japanese_text_is_stored_as_overlapping_pairs(catalog, text, stored):
    """Neither language puts spaces between words, so a word is rarely the whole run that holds it."""
    conn, _, _ = catalog
    _put(conn, 1, text)
    conn.commit()
    assert {word for (word,) in conn.execute('SELECT term FROM lexical_terms')} == stored
    lexical.verify_integrity(conn)
    conn.execute('DELETE FROM search_atoms')
    conn.commit()
    assert lexical.read_state(conn)[1:] == (0, 0)
    assert conn.execute('SELECT 1 FROM lexical_terms').fetchone() is None


def test_words_of_other_scripts_are_stored_as_the_tokenizer_reads_them(catalog):
    conn, _, _ = catalog
    text = ('Straße snake_case v2.1 Việt Nam İstanbul Привет мир Ελλάδα עברית العربية हिन्दी '
            '한국어 데이터베이스를 ภาษาไทย')
    _put(conn, 1, text)
    conn.commit()
    assert ({word for (word,) in conn.execute('SELECT term FROM lexical_terms')}
            == {word for word, _, _ in lexical.tokenizer(conn).tokens(text)})


@pytest.mark.parametrize('named', [False, True])
def test_an_index_another_rule_split_takes_no_word_until_its_stored_text_is_split_again(catalog, named):
    conn, _, _ = catalog
    texts = ['升级之前请先备份数据库', 'ordinary words', 'この設定ファイル and ordinary words']

    def store():
        for atom, text in enumerate(texts, 1):
            _put(conn, atom, text)
        conn.commit()

    def held():
        return lexical.read_state(conn)[1:], [
            [tuple(row) for row in conn.execute(f'SELECT * FROM {table} ORDER BY 1')]
            for table in ('lexical_terms', 'lexical_documents', 'lexical_blocks')]

    store()
    fresh = held()
    conn.execute('DELETE FROM search_atoms')
    conn.commit()
    with earlier_word_rule():
        metadata.set_meta(conn, lexical.WORD_RULE_META, lexical.WORD_RULE)
        store()
    earlier = held()
    assert earlier != fresh
    if not named:
        metadata.delete_meta(conn, lexical.WORD_RULE_META)
        conn.commit()

    lexical.initialize(conn)  # Preparing the tables again says nothing about the words they hold.
    _put(conn, 4, 'one more text')
    with pytest.raises(SchemaMismatchError, match="another Daecore version's rule"):
        conn.commit()
    assert held() == earlier

    lexical.recut(conn)
    conn.commit()

    assert lexical.word_rule_fault(conn) is None and held() == fresh
    lexical.require_coverage(conn)
    lexical.verify_integrity(conn)


def _files_found(searcher, question):
    """The files the keyword lane finds for one question, best first."""
    from daecore.retrieval.lexical import retrieve
    from daecore.retrieval.selection import ChunkSelection

    conn = searcher.conn
    return [conn.execute('SELECT source_path FROM chunks JOIN chunk_search_atoms ON chunk_id=chunks.id WHERE atom_id=?',
                         (atom,)).fetchone()[0]
            for atom, _, _ in retrieve(lambda: conn, None, [question], ChunkSelection.corpus())[0]]


@pytest.mark.parametrize(('passage', 'question'), [
    ('升级之前请先备份数据库，然后重启服务。', '数据库在哪里？'),
    ('この設定ファイルを編集すると再起動が必要です。', '設定ファイルの場所'),
    ('请用API调用服务', 'the API reference'),
])
def test_a_question_finds_a_chinese_or_japanese_word_inside_longer_text(native_text_searcher, passage, question):
    from tests.retrieval.test_unique_text_ranking import _put

    _put(native_text_searcher, 'other.md', '完全无关的内容')
    _put(native_text_searcher, 'wanted.md', passage)
    assert _files_found(native_text_searcher, question) == ['wanted.md']


def test_a_long_chinese_question_keeps_its_first_pairs(native_text_searcher):
    from daecore.retrieval.lexical import MAX_TERMS
    from tests.retrieval.test_unique_text_ranking import _put

    question = ''.join(chr(0x4e00 + index) for index in range(MAX_TERMS + 2))
    _put(native_text_searcher, 'last-kept.md', question[MAX_TERMS - 1:MAX_TERMS + 1])
    _put(native_text_searcher, 'first-dropped.md', question[MAX_TERMS:])
    assert _files_found(native_text_searcher, question) == ['last-kept.md']


def test_query_terms_are_normalized_and_deduplicated_before_the_limit(catalog):
    from daecore.retrieval.lexical import MAX_TERMS, matching, ranking_policy
    from daecore.storage.index.text_match import QueryLimits, compile_query

    conn, _, _ = catalog
    _put(conn, 1, 'the distinct cafe a b')
    conn.commit()
    assert matching(lambda: conn, [' '.join(['the'] * 40 + ['distinct'])]) == matching(lambda: conn, ['the distinct'])
    assert matching(lambda: conn, ['café CAFE café']) == matching(lambda: conn, ['cafe'])
    query = compile_query('a b', mode='all', limits=QueryLimits(200))
    assert [part.words for part in query.parts] == [('a',), ('b',)]
    assert ranking_policy()['query_term_limit'] == MAX_TERMS
    assert 'native_version' not in ranking_policy()
    with pytest.raises(ValueError, match='at most 32'):
        matching(lambda: conn, [' '.join(f'word{i}' for i in range(33))])
    reader = native.load().Reader(lexical.Directory(lambda: conn), 1, lexical.PAGE_CACHE_BYTES)
    with pytest.raises(ValueError, match='at most 32'):
        reader.matching([f'word{i}' for i in range(33)], native.BLOCK_ROWS)


@pytest.mark.parametrize('damage', ['missing', 'wrong_count', 'wrong_block'])
def test_keyword_block_inventory_is_verified_across_block_boundaries(catalog, damage):
    conn, _, _ = catalog
    for atom in (1, native.BLOCK_ROWS, native.BLOCK_ROWS + 1):
        _put(conn, atom, f'anchor {atom}')
    conn.commit()
    lexical.require_coverage(conn)
    lexical.verify_integrity(conn)
    if damage == 'missing':
        conn.execute('DELETE FROM lexical_blocks WHERE block=1')
    elif damage == 'wrong_count':
        conn.execute('UPDATE lexical_blocks SET documents=documents+1 WHERE block=1')
    else:
        conn.execute('UPDATE lexical_blocks SET block=2 WHERE block=1')
    for check in (lexical.require_coverage, lexical.verify_integrity):
        with pytest.raises(SchemaMismatchError, match='keyword block'):
            check(conn)
    if damage != 'wrong_block':
        with pytest.raises(SchemaMismatchError, match='keyword block'):
            lexical.read_state(conn)


def test_full_tie_rank_counts_only_eligible_matches(catalog):
    from daecore.retrieval.searcher import SemanticSearcher

    conn, _, _ = catalog
    for atom in range(1, 201):
        _put(conn, atom, f'anchor common{atom}')
    conn.commit()
    reader = native.load().Reader(lexical.Directory(lambda: conn), 200, lexical.PAGE_CACHE_BYTES)
    bits = bytearray(native.BLOCK_ROWS // 8)
    for atom in range(1, 81):
        bits[atom // 8] |= 1 << (atom % 8)
    lexical_head = reader.rank([[('anchor', 200)]], 2., [(0, bytes(bits))], native.BLOCK_ROWS, LANE_DEPTH, [])[0]
    assert len(lexical_head) == 50
    assert {rank for _, _, rank in lexical_head} == {40.5}
    scores = SemanticSearcher._rrf_scores([[(atom, rank) for atom, _, rank in lexical_head], [(150, 1)]])
    assert next(iter(scores)) == 150


@pytest.mark.parametrize('size', [60, 200, 1000])
def test_dense_peers_receive_equal_keyword_credit_across_the_cutoff(catalog, size):
    from daecore.retrieval.searcher import SemanticSearcher

    conn, _, _ = catalog
    for atom in range(1, size + 1):
        _put(conn, atom, f'anchor marker{atom}')
    conn.commit()
    reader = native.load().Reader(lexical.Directory(lambda: conn), size, lexical.PAGE_CACHE_BYTES)
    mask = bytearray(native.BLOCK_ROWS // 8)
    for atom in range(1, size + 1):
        mask[atom // 8] |= 1 << (atom % 8)
    args = ([[('anchor', size)]], 2., [(0, bytes(mask))], native.BLOCK_ROWS, LANE_DEPTH)
    head = reader.rank(*args, [])[0]
    inside = head[0][0]
    outside = next(atom for atom in range(1, size + 1) if atom not in {row[0] for row in head})
    credited = reader.rank(*args, [outside, inside])[0]
    assert len(credited) == 51
    assert {atom for atom, _, _ in credited} == {atom for atom, _, _ in head} | {outside}
    ranks = {atom: rank for atom, _, rank in credited}
    assert ranks[outside] == ranks[inside] == (size + 1) / 2
    scores = SemanticSearcher._rrf_scores([[(atom, rank) for atom, _, rank in credited], [(outside, 1), (inside, 2)]])
    assert scores[outside] > scores[inside]


def test_native_pages_bound_read_amplification_across_merges(catalog, monkeypatch):
    """One publication reuses immutable decrypted pages across its native batches."""
    from collections import Counter

    conn, _, _ = catalog
    pages_read, writes = [], []
    read, write = lexical.Directory.read, lexical.Directory.write
    module = native.load()
    writer_type, passes = module.Writer, [0]

    class CountedWriter:
        def __init__(self, *args):
            self.writer = writer_type(*args)

        def apply(self, *args):
            passes[0] += 1
            return self.writer.apply(*args)

    def measured_read(self, name, start, end):
        if not name.endswith('.json'):  # atomic files bypass the page cache by design
            pages_read.extend((name, page)
                              for page in range(start // lexical.PAGE_BYTES, -(-end // lexical.PAGE_BYTES)))
        return read(self, name, start, end)

    def measured_write(self, name, offset, data):
        writes.append(len(data))
        return write(self, name, offset, data)

    monkeypatch.setattr(module, 'Writer', CountedWriter)
    monkeypatch.setattr(lexical.Directory, 'read', measured_read)
    monkeypatch.setattr(lexical.Directory, 'write', measured_write)
    for atom in range(1, 4609):
        _put(conn, atom, f'common evidence unique{atom} bucket{atom % 17}')
    conn.commit()
    assert len(writes) > 40 and passes[0] > 1, 'the fixture must reach a native segment merge across passes'
    fetched = Counter(pages_read)
    repeated = sorted((count, *key) for key, count in fetched.items() if count > 1)
    assert fetched and not repeated, f'a publication must fetch each decrypted page through Python once: {repeated[-5:]}'
    assert lexical.read_state(conn)[1] == 4608
    assert _rank(conn, ['unique4608'])[0][0][0] == 4608
    lexical.verify_integrity(conn)


def test_repeated_recalls_reuse_native_pages_within_the_bound(catalog, monkeypatch):
    conn, _, _ = catalog
    for atom in range(1, 201):
        _put(conn, atom, f'anchor common{atom} marker{atom % 7}')
    conn.commit()
    reads = []
    original = lexical.Directory.read

    def measured(self, name, start, end):
        reads.append(end - start)
        return original(self, name, start, end)

    monkeypatch.setattr(lexical.Directory, 'read', measured)
    cached = native.load().Reader(lexical.Directory(lambda: conn), 200, lexical.PAGE_CACHE_BYTES)
    first = _rank(conn, ['anchor marker3'], reader=cached)
    warm = len(reads)
    assert warm > 0 and 0 < cached.cached_bytes <= cached.cache_capacity == lexical.PAGE_CACHE_BYTES
    assert _rank(conn, ['anchor marker3'], reader=cached) == first
    assert len(reads) == warm, 'a warm recall reads nothing through Python'
    unbounded = native.load().Reader(lexical.Directory(lambda: conn), 200, 0)
    del reads[:]
    assert _rank(conn, ['anchor marker3'], reader=unbounded) == first
    cold = len(reads)
    assert _rank(conn, ['anchor marker3'], reader=unbounded) == first
    assert cold > 0 and len(reads) == 2 * cold and unbounded.cached_bytes == 0, 'without a bound every recall reads again'


@pytest.mark.parametrize('fault', [sqlcipher.OperationalError, MemoryError, TypeError])
def test_native_read_keeps_callback_exception_type(catalog, monkeypatch, fault):
    from daecore.retrieval.lexical import matching

    conn, _, _ = catalog
    _put(conn, 1, 'valid native evidence')
    conn.commit()

    def fail(*_args):
        raise fault('callback fault')

    monkeypatch.setattr(lexical.Directory, 'read', fail)
    with pytest.raises(fault, match='callback fault'):
        matching(lambda: conn, ['evidence'])


def test_native_buffers_report_retained_and_peak_memory(catalog):
    conn, _, _ = catalog
    for atom in range(1, 81):
        _put(conn, atom, f'anchor marker{atom}')
    conn.commit()
    reader = native.load().Reader(lexical.Directory(lambda: conn), 80, lexical.PAGE_CACHE_BYTES)
    retained = reader.resident_bytes
    _rank(conn, ['anchor marker1', 'anchor marker2'], reader=reader)
    assert reader.resident_bytes == retained
    assert 0 < reader.cached_bytes <= reader.cache_capacity
    assert reader.peak_bytes >= retained + reader.cached_bytes


def test_full_integrity_checks_native_membership_and_component_bytes(catalog):
    conn, _, _ = catalog
    _put(conn, 1, 'anchor useful evidence')
    conn.commit()
    lexical.verify_integrity(conn)
    conn.execute('UPDATE lexical_documents SET tokens=tokens+1 WHERE atom_id=1')
    conn.execute('UPDATE lexical_state SET tokens=tokens+1')
    with pytest.raises(SchemaMismatchError):
        lexical.verify_integrity(conn)


def test_deleted_terms_and_rolled_back_source_changes_stay_consistent(catalog):
    conn, _, _ = catalog
    _put(conn, 1, 'common unique')
    _put(conn, 2, 'common other')
    conn.commit()
    original = _rank(conn, ['common unique'])
    conn.execute('DELETE FROM search_atoms WHERE atom_id=1')
    conn.rollback()
    assert _rank(conn, ['common unique']) == original
    conn.execute('DELETE FROM search_atoms WHERE atom_id=1')
    conn.commit()
    assert lexical.read_state(conn)[1:] == (1, 2)
    assert conn.execute("SELECT documents FROM lexical_terms WHERE term='common'").fetchone()[0] == 1
    assert conn.execute("SELECT documents FROM lexical_terms WHERE term='unique'").fetchone() is None
    assert _rank(conn, ['unique']) == [[]]
    _put(conn, 3, 'never published')
    conn.execute('DELETE FROM search_atoms WHERE atom_id=3')
    conn.commit()
    assert lexical.read_state(conn)[1:] == (1, 2)


def test_native_write_failure_rolls_back_source_files_and_statistics(catalog, monkeypatch):
    conn, _, _ = catalog
    _put(conn, 1, 'accepted before failure')
    conn.commit()
    before = {name: [tuple(row) for row in conn.execute(f'SELECT * FROM {name} ORDER BY 1,2')]
              for name in ('search_atoms', 'lexical_files', 'lexical_pages', 'lexical_state', 'lexical_terms')}
    original = lexical.Directory.write

    def fail(self, name, offset, data):
        original(self, name, offset, data)
        raise OSError('injected write fault')

    monkeypatch.setattr(lexical.Directory, 'write', fail)
    _put(conn, 2, 'must roll back with its keyword files')
    with pytest.raises(OSError, match='injected write fault'):
        conn.commit()
    assert not conn.in_transaction
    for name, expected in before.items():
        assert [tuple(row) for row in conn.execute(f'SELECT * FROM {name} ORDER BY 1,2')] == expected


def test_failed_rollback_retires_the_index_connection(catalog, monkeypatch):
    conn, path, key = catalog
    _put(conn, 1, 'durable')
    conn.commit()
    _put(conn, 2, 'uncommitted')

    def failed_publish():
        raise OSError('publication failed')

    def failed_rollback():
        raise OSError('rollback failed')

    monkeypatch.setattr(conn.payloads, 'rollback', failed_rollback)
    with pytest.raises(OSError, match='publication failed'):
        conn.commit(before_publish=failed_publish)
    with pytest.raises(sqlcipher.ProgrammingError):
        conn.execute('SELECT 1')
    reader = open_db_readonly(path, encryption_key=key)
    try:
        assert [row[0] for row in reader.execute('SELECT atom_id FROM search_atoms')] == [1]
    finally:
        reader.close()


def _commit_forced_hashes(conn, text, monkeypatch):
    from daecore.storage.index import payloads as index_payloads

    # These deliberately forced full hashes exercise native tie ordering,
    # not SHA-256. Supply the fixture's passage at the text-loading boundary;
    # shared-object identity refusal is covered by test_shared_objects.
    with monkeypatch.context() as fixture:
        fixture.setattr(index_payloads, 'read_texts', lambda connection, references: [text for _ in references])
        conn.commit()


def test_tied_hash_prefixes_use_full_hashes_at_the_cutoff(catalog, monkeypatch):
    conn, _, _ = catalog
    for atom in range(1, 81):
        _put(conn, atom, 'identical lexical score', digest='0' * 16 + f'{81 - atom:048x}')
    _commit_forced_hashes(conn, 'identical lexical score', monkeypatch)
    found = _rank(conn, ['lexical'])[0]
    assert [row[0] for row in found] == list(range(80, 30, -1))
    assert {row[2] for row in found} == {40.5}


def test_four_byte_prefix_collisions_preserve_the_full_hash_order(catalog, monkeypatch):
    conn, _, _ = catalog
    for atom in range(1, 81):
        _put(conn, atom, 'same lexical score', digest='12345678' + f'{81 - atom:08x}' + f'{atom:048x}')
    _commit_forced_hashes(conn, 'same lexical score', monkeypatch)
    reads = []
    original = lexical.Directory.hash

    def counted(self, atom):
        reads.append(atom)
        return original(self, atom)

    monkeypatch.setattr(lexical.Directory, 'hash', counted)
    found = _rank(conn, ['lexical'])[0]
    assert [row[0] for row in found] == list(range(80, 30, -1))
    assert reads, 'the narrower prefix must resolve collisions against the full identity'


def test_old_wal_snapshot_keeps_its_lexical_files_through_deletion(catalog):
    conn, path, key = catalog
    _put(conn, 1, 'before deletion')
    conn.commit()
    reader = open_db_readonly(path, encryption_key=key, allow_wal=True)
    try:
        reader.execute('BEGIN')
        old = _rank(reader, ['deletion'])
        conn.execute('DELETE FROM search_atoms')
        conn.commit()
        assert _rank(reader, ['deletion']) == old
        reader.rollback()
        assert _rank(reader, ['deletion']) == [[]]
    finally:
        reader.close()


def test_unpublished_native_state_is_never_success_shaped(catalog):
    conn, _, _ = catalog
    _put(conn, 1, 'unpublished keyword state')
    with pytest.raises(SchemaMismatchError, match='unpublished'):
        _rank(conn, ['keyword'])


def test_missing_native_catalog_refuses_writes_instead_of_replacing_history(catalog):
    conn, _, _ = catalog
    _put(conn, 1, 'existing evidence')
    conn.commit()
    conn.execute("DELETE FROM lexical_files WHERE name='meta.json'")
    _put(conn, 2, 'later evidence')
    with pytest.raises(SchemaMismatchError, match='keyword state is missing'):
        conn.commit()
    assert _rank(conn, ['existing'])[0][0][0] == 1
    assert conn.execute('SELECT count(*) FROM search_atoms').fetchone()[0] == 1


def test_keyword_components_remain_inside_ciphertext(catalog):
    conn, path, _ = catalog
    marker = 'SecretLexicalSentinelZebra68472618'
    _put(conn, 1, marker)
    conn.commit()
    assert _rank(conn, [marker])[0][0][0] == 1
    conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    pool = conn.payloads.catalog.path
    allowed = {base.name + suffix for base in (path, pool) for suffix in ('', '-wal', '-shm')}
    for file in path.parent.iterdir():
        if file.is_file():
            assert marker.encode() not in file.read_bytes()
            assert file.name in allowed
    with sqlite3.connect(pool) as plain:
        with pytest.raises(sqlite3.DatabaseError):
            plain.execute('SELECT data FROM objects').fetchone()


def test_generation_copy_shares_pages_with_independent_rollback_protection(catalog, monkeypatch):
    from contextlib import closing

    from daecore.storage.index import key as index_key
    from daecore.storage.index.connections import snapshot_index_copy

    conn, path, key = catalog
    from daecore.storage.index.document_schema import init_document_schema
    from tests._helpers.chunks import VECTOR_REFERENCE_DDL

    conn.execute(VECTOR_REFERENCE_DDL)
    init_document_schema(conn)
    for atom in range(1, 81):
        _put(conn, atom, f'common evidence distinct{atom}')
    conn.commit()
    expected = _rank(conn, ['distinct79 common'])
    before = tuple(conn.payloads.catalog._conn.execute(
        'SELECT count(*),sum(length(data)) FROM objects',
    ).fetchone())
    target = path.parent / 'next.enc'
    monkeypatch.setattr(index_key, 'key_for_open', lambda **_: key)
    snapshot_index_copy(path, target)
    with closing(open_db_readonly(target, encryption_key=key, allow_wal=True)) as copied:
        assert copied.payloads.root.identity != conn.payloads.root.identity
        assert copied.payloads.catalog.identity == conn.payloads.catalog.identity
        assert _rank(copied, ['distinct79 common']) == expected
        assert tuple(conn.payloads.catalog._conn.execute(
            'SELECT count(*),sum(length(data)) FROM objects',
        ).fetchone()) == before
        conn.execute('DELETE FROM search_atoms WHERE atom_id=79')
        conn.commit()
        assert _rank(copied, ['distinct79 common']) == expected


def test_pruned_scoring_matches_the_full_population_oracle_with_ties_and_peers(catalog):
    """Common query words carry almost no weight, so most documents cannot reach
    the retained cutoff; skipping them must leave membership, order, scores,
    tie ranks and dense-peer credit exactly as a full traversal produces."""
    conn, _, _ = catalog
    reference = sqlite3.connect(':memory:')
    reference.execute('CREATE VIRTUAL TABLE words USING fts5(content)')
    rng = random.Random(1729)
    rare = [f'rare{i}' for i in range(12)]
    texts = []
    for _ in range(400):
        parts = ['alpha', 'beta', 'gamma'] * rng.randint(1, 3)
        for word in rng.sample(rare, rng.randint(0, 3)):
            parts += [word] * rng.randint(1, 4)
        parts += ['filler'] * rng.randint(0, 10)
        rng.shuffle(parts)
        texts.append(' '.join(parts))
    # Eighty byte-distinct texts with identical tokens share one exact score;
    # two rare words in a two-token text outrank almost every other document,
    # so the first form's cutoff falls inside this tie group.
    texts += ['rare0 rare1' + ' ' * pad for pad in range(80)]
    try:
        for atom, content in enumerate(texts, 1):
            _put(conn, atom, content)
            reference.execute('INSERT INTO words(rowid,content) VALUES(?,?)', (atom, content))
        conn.commit()
        digests = dict(conn.execute('SELECT atom_id,text_sha256 FROM search_atoms'))
        queries = ['alpha beta gamma rare0 rare1', 'alpha beta gamma filler rare2 rare3 rare4',
                   'gamma rare5 rare6 rare7 rare8 rare9 rare10 rare11 alpha beta']
        expected_by_form = []
        for query in queries:
            terms = lexical.tokenizer(conn).tokens(query)
            match = ' OR '.join('"' + word + '"' for word, _, _ in terms)
            scored = {row[0]: row[1] for row in reference.execute(
                'SELECT rowid,-bm25(words) FROM words WHERE words MATCH ?', (match,)).fetchall()}
            grouped = {}
            for atom, score in scored.items():
                grouped.setdefault(round(score, 9), []).append(atom)
            ordered = sorted(scored, key=lambda atom: (-scored[atom], digests[atom]))
            ranks = {}
            for atom in scored:
                key = round(scored[atom], 9)
                above = sum(len(members) for value, members in grouped.items() if value > key)
                ranks[atom] = above + (len(grouped[key]) + 1) / 2
            expected_by_form.append((scored, ordered, ranks))
        # Watched peers: a member of the cutoff tie that lost the hash order, one
        # below the cutoff, and one already selected.
        scored, ordered, _ = expected_by_form[0]
        cutoff = scored[ordered[LANE_DEPTH - 1]]
        tied_outside = next(atom for atom in ordered[LANE_DEPTH:] if round(scored[atom], 9) == round(cutoff, 9))
        below = next(atom for atom in reversed(ordered) if round(scored[atom], 9) < round(cutoff, 9))
        watched = [tied_outside, below, ordered[0]]
        results = _rank(conn, queries, watched=watched)
        for form, (found, (scored, ordered, ranks)) in enumerate(zip(results, expected_by_form, strict=True)):
            assert len(ordered) > LANE_DEPTH
            head = found[:LANE_DEPTH]
            assert [row[0] for row in head] == ordered[:LANE_DEPTH]
            np.testing.assert_allclose([row[1] for row in head], [scored[atom] for atom in ordered[:LANE_DEPTH]],
                                       atol=1e-14, rtol=1e-14)
            assert [row[2] for row in head] == [ranks[atom] for atom in ordered[:LANE_DEPTH]]
            extra = {row[0]: row for row in found[LANE_DEPTH:]}
            if form == 0:
                assert set(extra) == {tied_outside}
                assert extra[tied_outside][2] == ranks[tied_outside]
                np.testing.assert_allclose(extra[tied_outside][1], scored[tied_outside], atol=1e-14, rtol=1e-14)
            else:
                assert all(round(scored.get(atom, 0.0), 9) >= round(scored[ordered[LANE_DEPTH - 1]], 9)
                           for atom in extra)
            assert below not in extra
        # The search reads further down the order, and names the same nominees from it.
        deep = _rank(conn, queries, watched=watched, depth=RANK_DEPTH)
        assert [nominations(form, watched) for form in deep] == results
        assert all(len(form) > len(found) for form, found in zip(deep, results, strict=True))
    finally:
        reference.close()


def test_common_terms_contribute_through_seeks_and_scans_alike(catalog):
    """Once the rare words fix the cutoff, a word in every document is looked
    up by seeking to each candidate while a word in half of them is scanned
    across the window; both routes must reproduce the full-traversal oracle."""
    conn, _, _ = catalog
    reference = sqlite3.connect(':memory:')
    reference.execute('CREATE VIRTUAL TABLE words USING fts5(content)')
    rng = random.Random(4242)
    texts = []
    for atom in range(1, 3001):
        parts = ['common', f'doc{atom}'] + ['mid'] * (atom % 2)
        if atom % 50 == 1:
            parts += ['rare1'] * rng.randint(1, 3)
        if atom % 50 == 26:
            parts += ['rare2'] * rng.randint(1, 3)
        parts += [f'fill{i}' for i in rng.choices(range(10), k=rng.randint(0, 12))]
        rng.shuffle(parts)
        texts.append(' '.join(parts))
    try:
        for atom, content in enumerate(texts, 1):
            _put(conn, atom, content)
            reference.execute('INSERT INTO words(rowid,content) VALUES(?,?)', (atom, content))
        conn.commit()
        digests = dict(conn.execute('SELECT atom_id,text_sha256 FROM search_atoms'))
        queries = ['common mid rare1 rare2', 'rare2 common mid']
        expected_by_form = []
        for query in queries:
            terms = lexical.tokenizer(conn).tokens(query)
            match = ' OR '.join('"' + word + '"' for word, _, _ in terms)
            scored = {row[0]: row[1] for row in reference.execute(
                'SELECT rowid,-bm25(words) FROM words WHERE words MATCH ?', (match,)).fetchall()}
            grouped = {}
            for atom, score in scored.items():
                grouped.setdefault(round(score, 9), []).append(atom)
            ordered = sorted(scored, key=lambda atom: (-scored[atom], digests[atom]))
            ranks = {}
            for atom in scored:
                key = round(scored[atom], 9)
                above = sum(len(members) for value, members in grouped.items() if value > key)
                ranks[atom] = above + (len(grouped[key]) + 1) / 2
            expected_by_form.append((scored, ordered, ranks))
        scored, ordered, _ = expected_by_form[0]
        cutoff = scored[ordered[LANE_DEPTH - 1]]
        below = next(atom for atom in reversed(ordered) if round(scored[atom], 9) < round(cutoff, 9))
        results = _rank(conn, queries, watched=[below, ordered[0]])
        for found, (scored, ordered, ranks) in zip(results, expected_by_form, strict=True):
            assert len(ordered) == 3000 and scored[ordered[LANE_DEPTH - 1]] > 1.0
            head = found[:LANE_DEPTH]
            assert [row[0] for row in head] == ordered[:LANE_DEPTH]
            np.testing.assert_allclose([row[1] for row in head], [scored[atom] for atom in ordered[:LANE_DEPTH]],
                                       atol=1e-14, rtol=1e-14)
            assert [row[2] for row in head] == [ranks[atom] for atom in ordered[:LANE_DEPTH]]
            assert below not in {row[0] for row in found[LANE_DEPTH:]}
    finally:
        reference.close()


def test_credited_peers_resolve_hash_prefix_collisions_before_ordering(catalog):
    conn, _, _ = catalog
    # These byte-distinct, single-token texts share their first four digest
    # bytes. Atom order deliberately opposes full-digest order.
    peers = ('anchor !::?:...', 'anchor -:.,??..')
    hashes = [hashlib.sha256(text.encode()).hexdigest() for text in peers]
    assert hashes[0][:8] == hashes[1][:8] and hashes[0] > hashes[1]
    atom = 0
    for count in range(1, 1000):
        text = 'anchor ' + '.' * count
        if hashlib.sha256(text.encode()).hexdigest() < hashes[1]:
            atom += 1
            _put(conn, atom, text)
            if atom == LANE_DEPTH:
                break
    assert atom == LANE_DEPTH
    for atom, text in enumerate(peers, LANE_DEPTH + 1):
        _put(conn, atom, text)
    conn.commit()
    ranked = _rank(conn, ['anchor'], watched=[51, 52])[0]
    assert [hit[0] for hit in ranked[LANE_DEPTH:]] == [52, 51]
    assert len({(hit[1], hit[2]) for hit in ranked}) == 1, 'every peer retains the complete tie rank'
