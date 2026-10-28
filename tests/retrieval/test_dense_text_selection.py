"""Exact scoped dense search retains finite hits without a global depth ceiling."""
import math
import struct

import pytest

from daecore.retrieval.selection import ChunkSelection
from tests.retrieval.test_unique_text_ranking import _put


def test_scoped_member_past_4096_global_neighbors_is_still_retrieved(native_text_searcher):
    for number in range(4100):
        _put(native_text_searcher, f'other-{number}.md', f'other text {number}', workspace='b', commit=False)
    _put(native_text_searcher, 'wanted.md', 'wanted passage', vector=(0.5, 0.5, 0.0))
    selection = ChunkSelection.workspaces(('a',))
    dense = native_text_searcher._dense_retrieve([1.0, 0.0, 0.0], top_n=1, selection=selection)
    assert len(dense) == 1
    assert math.isclose(dense[0][1], 2 ** -0.5, abs_tol=1e-6)
    assert native_text_searcher.result_rows.fetch([dense[0][0]], selection=selection)[0]['content'] == 'wanted passage'


@pytest.mark.parametrize('peak', [0.0, float('nan'), float('inf')])
def test_nonfinite_distance_never_consumes_a_dense_candidate(native_text_searcher, peak):
    malformed = struct.pack('<f', peak) + bytes([127, 0, 0])
    rowid = _put(native_text_searcher, 'invalid.md', 'invalid vector')
    # Normal writes reject malformed payloads. Corrupt the stored row to
    # exercise the independent read-side exclusion without weakening that guard.
    native_text_searcher.conn.execute(
        'UPDATE vec_chunks SET embedding_ref=? WHERE rowid=('
        'SELECT atom_id FROM chunk_search_atoms WHERE chunk_id='
        '(SELECT id FROM chunks WHERE rowid=?))', (native_text_searcher.conn.payloads.stage(malformed), rowid),
    )
    native_text_searcher.conn.commit()
    _put(native_text_searcher, 'valid.md', 'finite vector')
    dense = native_text_searcher._dense_retrieve([1.0, 0.0, 0.0], top_n=1)
    assert len(dense) == 1
    assert dense[0][1] == pytest.approx(1.0)
    assert native_text_searcher.result_rows.fetch([dense[0][0]])[0]['content'] == 'finite vector'


def test_missing_scope_returns_empty_without_widening(native_text_searcher):
    _put(native_text_searcher, 'a.md', 'anchor first')
    assert native_text_searcher._dense_retrieve(
        [1.0, 0.0, 0.0], top_n=1, selection=ChunkSelection.none(),
    ) == []


def test_workspace_scope_admits_no_memory_occurrence():
    selection = ChunkSelection.workspaces(('a',))
    assert selection.scopes == frozenset({'corpus:a'})
    assert 'c.memory_id IS NULL' in selection.sql, 'the predicate matches what the declared scopes read'
