"""Sign-code discovery, accurate rescoring, invalidation and bounded caches."""
import math

import numpy as np
import pytest

from daecore.retrieval import (
    dense,
    index_vectors,
)
from daecore.retrieval.selection import ChunkSelection
from daecore.storage.index import chunk_projection, vector_encoding
from daecore.storage.index.search_atoms import (
    replace_chunk_vector,
    search_integrity_faults,
)
from tests.retrieval.test_unique_text_ranking import _put


def _reference(searcher, queries, limit):
    """Exact cosine order over every stored vector, ties on the text hash."""
    references = []
    rows = searcher.conn.execute(
        'SELECT v.rowid, v.embedding_ref, a.text_sha256 FROM vec_chunks v JOIN search_atoms a ON a.atom_id=v.rowid'
    ).fetchall()
    vectors = searcher.conn.payloads.read(row[1] for row in rows)
    rows = [(row[0], vector, row[2]) for row, vector in zip(rows, vectors, strict=True)]
    for vector in queries:
        expected = []
        for atom_id, payload, text_hash in rows:
            values = vector_encoding.unpack_embedding(payload)
            score = math.fsum(float(a) * b for a, b in zip(vector, values, strict=True))
            score /= math.hypot(*map(float, vector)) * math.hypot(*values)
            expected.append((atom_id, max(-1., min(1., score)), text_hash))
        expected.sort(key=lambda row: (-row[1], row[2]))
        references.append([(row[0], row[1]) for row in expected[:limit]])
    return references


def test_three_forms_match_reference_cosine_order_with_cutoff_ties(native_text_searcher):
    searcher = native_text_searcher
    rng = np.random.default_rng(1729)
    for i in range(70):
        vector = rng.normal(size=3).astype(np.float32) if i < 60 else np.array([1., 0., 0.], dtype=np.float32)
        _put(searcher, f'{i}.md', f'dense passage {i}', vector=vector)
    queries = np.array([[1., 0., 0.], [.3, -.7, .1], [-.6, .5, .8]], dtype=np.float32)
    with searcher.read_snapshot():
        references = _reference(searcher, queries, 7)
        actual = searcher._dense_retrieve_many(queries, 7)
    for expected, result in zip(references, actual, strict=True):
        assert [row[0] for row in result] == [row[0] for row in expected]
        assert [row[1] for row in result] == pytest.approx([row[1] for row in expected], abs=1e-6)
        assert all(-1. <= score <= 1. for _, score in result)


def test_coarse_head_prunes_before_the_exact_rescore(native_text_searcher, monkeypatch):
    """A head that covers every atom at or inside the exact top-k's Hamming
    radius reproduces the exact result; a head below k returns only the head."""
    from daecore.storage.index.vector_encoding import sign_codes

    searcher = native_text_searcher
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(96, 3)).astype(np.float32)
    for i, vector in enumerate(vectors):
        _put(searcher, f'{i}.md', f'dense passage {i}', vector=vector)
    query = np.array([1., 1., -1.], dtype=np.float32)
    with searcher.read_snapshot():
        expected = _reference(searcher, [query], 10)[0]
        stored = searcher.conn.execute('SELECT rowid, embedding_ref FROM vec_chunks').fetchall()
        vectors = searcher.conn.payloads.read(row[1] for row in stored)
        rows = {int(row[0]): vector_encoding.unpack_embedding(vector) for row, vector in zip(stored, vectors, strict=True)}
    distances = {atom: int(np.bitwise_count(sign_codes(vector, 3).view('<u8') ^ sign_codes(query, 3).view('<u8')).sum())
                 for atom, vector in rows.items()}
    radius = max(distances[atom] for atom, _ in expected)
    head = sum(distance <= radius for distance in distances.values())
    assert 10 <= head < len(rows)
    monkeypatch.setattr(dense, 'coarse_head', lambda population: head)
    actual = searcher._dense_retrieve(query, 10)
    assert [row[0] for row in actual] == [row[0] for row in expected]
    monkeypatch.setattr(dense, 'coarse_head', lambda population: 4)
    assert len(searcher._dense_retrieve(query, 10)) == 4


def test_coarse_head_ladder_grows_sublinearly_and_is_capped():
    assert dense.coarse_head(0) == dense.coarse_head(249_999) == 3200
    assert dense.coarse_head(250_000) == dense.coarse_head(2_499_999) == 6400
    assert dense.coarse_head(2_500_000) == 12800
    assert dense.coarse_head(25_000_000) == dense.HEAD_MAX == 16384


@pytest.mark.parametrize('native_text_searcher', [768], indirect=True)
def test_production_head_retains_close_matches_across_all_768_dimensions(native_text_searcher):
    """A fixed production head must beat noisy and blended distractors.

    This regression exercises real pruning and all twelve code words. It is
    deliberately a controlled margin case, not the real-corpus scale gate.
    """
    searcher = native_text_searcher
    dimensions, population, neighbors = 768, 4096, 50
    rng = np.random.default_rng(8301)
    queries = rng.normal(size=(3, dimensions)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    vectors = rng.normal(size=(population, dimensions)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    for form, query in enumerate(queries):
        start = form * neighbors
        noise = np.linspace(0.04, 0.3, neighbors, dtype=np.float32)[:, None]
        vectors[start:start + neighbors] = query + noise * vectors[start:start + neighbors]
        start = 200 + form * 200
        vectors[start:start + 200] = 0.6 * query + 0.8 * vectors[start:start + 200]
    for index, vector in enumerate(vectors):
        _put(searcher, f'{index}.md', f'controlled margin passage {index}', vector=vector, commit=False)
    searcher.conn.commit()
    assert dense.coarse_head(population) == 3200 < population
    stats = {}
    with searcher.read_snapshot():
        references = _reference(searcher, queries, neighbors)
        actual = dense.retrieve(searcher.conn, searcher._dense_cache_owner, queries, neighbors,
                               ChunkSelection.corpus(), stats=stats)
    assert stats['head'] == 3200
    for expected, found in zip(references, actual, strict=True):
        assert [atom for atom, _ in found] == [atom for atom, _ in expected]
        assert [score for _, score in found] == pytest.approx([score for _, score in expected], abs=1e-6)


def test_workspaces_share_one_bounded_coarse_cut_per_block(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    for i in range(40):
        _put(searcher, f'{i}.md', f'shared block evidence {i}', workspace=f'ws-{i % 8}', commit=False)
    searcher.conn.commit()
    expected = [row[0] for row in searcher.conn.execute('SELECT atom_id FROM search_atoms ORDER BY text_sha256 LIMIT 5')]
    original = dense._nearest
    cuts = []

    def counted(conn, distances, ids, limit, **kwargs):
        cuts.append(len(ids))
        return original(conn, distances, ids, limit, **kwargs)

    monkeypatch.setattr(dense, 'HEAD_MAX', 8)
    monkeypatch.setattr(dense, 'coarse_head', lambda _population: 5)
    monkeypatch.setattr(dense, '_nearest', counted)
    result = searcher._dense_retrieve([1., 0., 0.], 5)
    assert [atom for atom, _ in result] == expected
    assert cuts == [40, 8], 'workspace count must not multiply encrypted cutoff reads'


@pytest.mark.parametrize('invalid', [[0., 0., 0.], [float('inf'), 1., 0.], [float('nan'), 1., 0.]])
def test_invalid_query_cannot_become_a_perfect_or_zero_similarity_hit(native_text_searcher, invalid):
    _put(native_text_searcher, 'a.md', 'finite vector')
    assert native_text_searcher._dense_retrieve(invalid, 1) == []


def test_a_replaced_vector_is_what_the_next_search_reads(native_text_searcher):
    searcher = native_text_searcher
    rowid = _put(searcher, 'a.md', 'original vector')
    assert searcher._dense_retrieve([1., 0., 0.], 1)[0][1] == 1.
    with searcher.read_snapshot():
        assert searcher.conn.execute('PRAGMA query_only').fetchone()[0] == 1
    replace_chunk_vector(searcher.conn, rowid, vector_encoding.pack_embedding([-1., 0., 0.]))
    searcher.conn.commit()
    assert searcher._dense_retrieve([1., 0., 0.], 1)[0][1] == -1.
    assert search_integrity_faults(searcher.conn) == []


def _put_from_source(searcher, path, text, *, source, vector):
    from tests._helpers.chunks import make_chunk, project_chunks

    chunk = project_chunks([make_chunk(
        text, source=source, source_path=path, section_path=path, workspace_id='a',
    )], source_name=source)[0]
    rowid = chunk_projection.insert_chunk(searcher.conn, chunk=chunk, embedding=vector, now_epoch=1)
    searcher.conn.commit()
    return rowid


def test_narrow_predicate_is_applied_before_the_coarse_head(native_text_searcher, monkeypatch):
    """Better but excluded rows cannot crowd out any of the eligible texts."""
    searcher = native_text_searcher
    rng = np.random.default_rng(11)
    for i in range(96):
        _put(searcher, f'{i}.md', f'common passage {i}', vector=rng.normal(size=3).astype(np.float32))
    rare = {}
    for i, vector in enumerate(([-1., 0., 0.], [-1., .1, 0.], [-1., 0., .1])):
        rare[_put_from_source(searcher, f'rare-{i}.md', f'rare passage {i}', source='rare', vector=vector)] = vector
    monkeypatch.setattr(dense, 'coarse_head', lambda population: 4)
    monkeypatch.setattr(dense, 'HEAD_MAX', 8)
    result = searcher._dense_retrieve([1., 0., 0.], 10, selection=ChunkSelection.source('rare'))
    assert sorted(atom for atom, _ in result) == sorted(rare)


def test_a_text_present_in_two_partitions_is_scored_once(native_text_searcher):
    searcher = native_text_searcher
    _put(searcher, 'shared.md', 'shared passage', workspace='a', vector=(1., 0., 0.))
    _put(searcher, 'shared.md', 'shared passage', workspace='b', vector=(1., 0., 0.))
    _put(searcher, 'other.md', 'other passage', vector=(0., 1., 0.))
    atoms = [atom for atom, _ in searcher._dense_retrieve([1., 0., 0.], 5)]
    assert len(atoms) == len(set(atoms)) == 2


def test_cross_workspace_copies_cannot_consume_the_coarse_head(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    for i in range(8):
        _put(searcher, f'{i}.md', f'head passage {i}', vector=(1., i / 10, 0.))
    monkeypatch.setattr(dense, 'coarse_head', lambda population: 4)
    monkeypatch.setattr(dense, 'HEAD_MAX', 4)
    before = searcher._dense_retrieve([1., 0., 0.], 2)
    duplicated = searcher.result_rows.fetch([before[0][0]])[0]['content']
    reference = searcher.conn.execute('SELECT embedding_ref FROM vec_chunks WHERE rowid=?', (before[0][0],)).fetchone()[0]
    vector = vector_encoding.unpack_embedding(searcher.conn.payloads.read([reference])[0])
    for i in range(6):
        _put(searcher, f'copy-{i}.md', duplicated, workspace=f'other-{i}', vector=vector)
    assert searcher._dense_retrieve([1., 0., 0.], 2) == before


def test_dense_ties_are_stable_when_an_index_is_rebuilt_in_reverse_order(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    monkeypatch.setattr(dense, 'coarse_head', lambda population: 4)
    monkeypatch.setattr(dense, 'HEAD_MAX', 4)

    def build_and_search(order):
        for i in order:
            _put(searcher, f'{i}.md', f'tied text {i}', vector=(1., 1., 1.))
        atoms = [atom for atom, _ in searcher._dense_retrieve([1., 1., 1.], 4)]
        return [row['content'] for row in searcher.result_rows.fetch(atoms)]

    before = build_and_search(range(40))
    searcher.conn.execute('DELETE FROM chunks')
    searcher.conn.commit()
    assert build_and_search(reversed(range(40))) == before


def test_query_dimension_mismatch_is_reported_as_a_mismatch(native_text_searcher):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'dim passage', vector=(1., 0., 0.))
    with pytest.raises(ValueError, match='dimensions differ'):   # a different sign-code width
        searcher._dense_retrieve([1.] + [0.] * 99, 1)
    with pytest.raises(ValueError, match='dimensions differ'):   # the same code width, another row width
        searcher._dense_retrieve([1., 0., 0., 0.], 1)


@pytest.mark.parametrize('populated', [False, True])
def test_exact_dimension_is_checked_before_any_code_scan(native_text_searcher, monkeypatch, populated):
    searcher = native_text_searcher
    if populated:
        _put(searcher, 'a.md', 'geometry before scanning')
    monkeypatch.setattr(index_vectors, 'load_code_block', lambda *args: pytest.fail('mismatched query scanned codes'))
    with pytest.raises(ValueError, match='dimensions differ'):
        searcher._dense_retrieve([1., 0., 0., 0.], 1)


def test_an_orphan_code_tie_reports_a_repairable_index_fault(native_text_searcher):
    from daecore.storage.index.errors import SchemaMismatchError

    with pytest.raises(SchemaMismatchError, match='orphan sign codes.*refresh'):
        dense._nearest(native_text_searcher.conn, np.array([0, 0]), np.array([9001, 9002]), 1,
                       prefixes=np.zeros(2, dtype=np.uint16), hashes={})


def test_coarse_prefix_collisions_preserve_full_hash_order(native_text_searcher):
    import hashlib

    searcher = native_text_searcher
    seen = {}
    for number in range(10_000):
        text = f'prefix collision {number}'
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest[:4] in seen:
            texts = [seen[digest[:4]], text]
            break
        seen[digest[:4]] = text
    else:
        pytest.fail('deterministic collision fixture did not find its pair')
    for number, text in enumerate([*texts, *(f'other text {i}' for i in range(62))]):
        _put(searcher, f'{number}.md', text, commit=False)
    searcher.conn.commit()
    rows = searcher.conn.execute('SELECT atom_id,text_sha256 FROM search_atoms ORDER BY atom_id').fetchall()
    ids = np.array([row[0] for row in rows])
    full = {row[0]: row[1] for row in rows}
    prefixes = np.array([int(row[1][:4], 16) for row in rows], dtype=np.uint16)
    distances = np.random.default_rng(27).integers(1, 5, len(ids))
    distances[:2] = 0
    assert prefixes[0] == prefixes[1]
    for limit in (1, 2, 7, 31):
        expected = sorted(range(len(ids)), key=lambda i: (distances[i], full[ids[i]]))[:limit]
        for permutation in (np.arange(len(ids)), np.random.default_rng(limit).permutation(len(ids))):
            actual = dense._nearest(searcher.conn, distances[permutation], ids[permutation], limit,
                                    prefixes=prefixes[permutation], hashes={})
            assert set(ids[permutation][actual]) == set(ids[expected])
