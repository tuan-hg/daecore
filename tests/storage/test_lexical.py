"""Native keyword state shares the encrypted source transaction and exact tokens."""
from __future__ import annotations

import hashlib
import sqlite3

import numpy as np
import pytest

from daecore.retrieval.channel_fusion import RERANK_MAX
from daecore.storage import encrypted, lexical
from daecore.storage.profiles import SchemaMismatchError


@pytest.fixture
def catalog(tmp_path):
    path = tmp_path / 'index.enc'
    key = bytes(range(32))
    conn = encrypted.open_encrypted_db(path, key, connection_factory=lexical.connection_factory(encrypted._sqlcipher))
    conn.execute('CREATE TABLE search_atoms(atom_id INTEGER PRIMARY KEY, text_sha256 TEXT NOT NULL, content TEXT NOT NULL)')
    conn.execute('CREATE INDEX search_atom_hash_lookup ON search_atoms(atom_id,text_sha256)')
    lexical.initialize(conn)
    conn.execute(f'CREATE TRIGGER atom_insert AFTER INSERT ON search_atoms BEGIN {lexical.INSERT_BODY} END')
    conn.execute(f'CREATE TRIGGER atom_delete AFTER DELETE ON search_atoms BEGIN {lexical.DELETE_BODY} END')
    conn.commit()
    try:
        yield conn, path, key
    finally:
        conn.close()


def _put(conn, atom, content, *, digest=None):
    conn.execute('INSERT INTO search_atoms VALUES(?,?,?)', (atom, digest or hashlib.sha256(content.encode()).hexdigest(), content))


def _rank(conn, queries, *, reader=None):
    native = lexical._native()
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
        mask = masks.setdefault(atom // lexical.BLOCK_ROWS, bytearray(lexical.BLOCK_ROWS // 8))
        mask[(atom % lexical.BLOCK_ROWS) // 8] |= 1 << (atom % 8)
    if reader is None:
        reader = native.Reader(lexical.Directory(lambda: conn), count)
    return reader.rank(forms, length / count if count else 0, [(block, bytes(mask)) for block, mask in masks.items()], lexical.BLOCK_ROWS, RERANK_MAX, [])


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
    reader = encrypted.open_encrypted_db(path, key, mode='recovery-ro')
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
    block = (0).to_bytes(8, 'little') + bytes(lexical.BLOCK_ROWS // 8)
    for value in (b'x', block + block, (2**63).to_bytes(8, 'little') + block[8:]):
        with pytest.raises(encrypted._sqlcipher.DatabaseError):
            conn.execute('SELECT * FROM daecore_matches(?)', (value,)).fetchall()


def test_query_words_remain_literal_and_bounded(catalog):
    from daecore.retrieval.lexical import _terms

    conn, _, _ = catalog
    assert _terms(conn, ['a! b?', 'foo bar', 'idr-007']) == [[], ['foo', 'bar'], ['idr', '007']]
    assert _terms(conn, ['why NOT this']) == [['why', 'not', 'this']]
    assert len(_terms(conn, [' '.join(f't{i}' for i in range(100))])[0]) == 32
    assert _terms(conn, ['a b'], chronology=True) == [['a', 'b']]


def test_query_terms_are_normalized_and_deduplicated_before_the_limit(catalog):
    from daecore.retrieval.lexical import MAX_TERMS, _terms, matching, ranking_policy

    conn, _, _ = catalog
    assert _terms(conn, [' '.join(['the'] * 40 + ['distinct'])]) == [['the', 'distinct']]
    assert _terms(conn, ['café CAFE café']) == [['cafe']]
    assert ranking_policy()['query_term_limit'] == MAX_TERMS
    assert 'native_version' not in ranking_policy()
    with pytest.raises(ValueError, match='at most 32'):
        matching(lambda: conn, [' '.join(f'word{i}' for i in range(33))])
    reader = lexical._native().Reader(lexical.Directory(lambda: conn), 0)
    with pytest.raises(ValueError, match='at most 32'):
        reader.matching([f'word{i}' for i in range(33)], lexical.BLOCK_ROWS)


@pytest.mark.parametrize('damage', ['missing', 'wrong_count', 'wrong_block'])
def test_keyword_block_inventory_is_verified_across_block_boundaries(catalog, damage):
    conn, _, _ = catalog
    for atom in (1, lexical.BLOCK_ROWS, lexical.BLOCK_ROWS + 1):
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
    native = lexical._native().Reader(lexical.Directory(lambda: conn), 200)
    bits = bytearray(lexical.BLOCK_ROWS // 8)
    for atom in range(1, 81):
        bits[atom // 8] |= 1 << (atom % 8)
    lexical_head = native.rank([[('anchor', 200)]], 2., [(0, bytes(bits))], lexical.BLOCK_ROWS, RERANK_MAX, [])[0]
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
    reader = lexical._native().Reader(lexical.Directory(lambda: conn), size)
    mask = bytearray(lexical.BLOCK_ROWS // 8)
    for atom in range(1, size + 1):
        mask[atom // 8] |= 1 << (atom % 8)
    args = ([[('anchor', size)]], 2., [(0, bytes(mask))], lexical.BLOCK_ROWS, RERANK_MAX)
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


def test_page_cache_bounds_small_read_amplification_across_merges(catalog, monkeypatch):
    conn, _, _ = catalog
    requested = []
    statements = []
    original = lexical.Directory.read

    def measured(self, name, start, end):
        requested.append(end - start)
        return original(self, name, start, end)

    monkeypatch.setattr(lexical.Directory, 'read', measured)
    conn.set_trace_callback(statements.append)
    for atom in range(1, 4609):
        _put(conn, atom, f'common evidence unique{atom} bucket{atom % 17}')
    conn.commit()
    conn.set_trace_callback(None)
    page_reads = sum('SELECT data FROM lexical_pages' in statement for statement in statements)
    assert len(requested) > 1000, 'the fixture must reach a native segment merge'
    assert page_reads < len(requested) // 10, 'small reads must reuse decrypted pages through the merge'
    assert lexical.read_state(conn)[1] == 4608
    assert _rank(conn, ['unique4608'])[0][0][0] == 4608
    lexical.verify_integrity(conn)


@pytest.mark.parametrize('fault', [encrypted._sqlcipher.OperationalError, MemoryError, TypeError])
def test_native_read_keeps_callback_exception_type(catalog, monkeypatch, fault):
    from daecore.retrieval.lexical import _reader

    conn, _, _ = catalog
    _put(conn, 1, 'valid native evidence')
    conn.commit()

    def fail(*_args):
        raise fault('callback fault')

    monkeypatch.setattr(lexical.Directory, 'read', fail)
    with pytest.raises(fault, match='callback fault'):
        _reader(lambda: conn, None)


def test_native_buffers_report_retained_and_peak_memory(catalog):
    conn, _, _ = catalog
    for atom in range(1, 81):
        _put(conn, atom, f'anchor marker{atom}')
    conn.commit()
    reader = lexical._native().Reader(lexical.Directory(lambda: conn), 80)
    retained = reader.resident_bytes
    _rank(conn, ['anchor marker1', 'anchor marker2'], reader=reader)
    assert reader.resident_bytes == retained
    assert reader.peak_bytes >= retained


def test_deep_integrity_checks_native_membership_and_component_bytes(catalog):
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


def test_tied_hash_prefixes_use_full_hashes_at_the_cutoff(catalog):
    conn, _, _ = catalog
    for atom in range(1, 81):
        _put(conn, atom, 'identical lexical score', digest='0' * 16 + f'{81 - atom:048x}')
    conn.commit()
    found = _rank(conn, ['lexical'])[0]
    assert [row[0] for row in found] == list(range(80, 30, -1))
    assert {row[2] for row in found} == {40.5}


def test_four_byte_prefix_collisions_preserve_the_full_hash_order(catalog, monkeypatch):
    conn, _, _ = catalog
    for atom in range(1, 81):
        _put(conn, atom, 'same lexical score', digest='12345678' + f'{81 - atom:08x}' + f'{atom:048x}')
    conn.commit()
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
    reader = encrypted.open_encrypted_db(path, key, mode='recovery-ro')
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
    for file in path.parent.iterdir():
        if file.is_file():
            assert marker.encode() not in file.read_bytes()
            assert file.name in {path.name, path.name + '-wal', path.name + '-shm'}
