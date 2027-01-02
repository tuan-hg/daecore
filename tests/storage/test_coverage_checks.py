"""A lost part of the index is found without reading the whole index each time."""
import math

import pytest

from daecore.storage import native
from daecore.storage.index import coverage_checks
from daecore.storage.index.coverage_checks import (
    CheckedCoverage,
    require_sampled_keywords,
    sample_lacks_codes,
)
from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.held_workspaces import held_workspaces
from daecore.storage.index.search_atoms import replace_chunk_vector
from daecore.storage.index.vector_encoding import pack_embedding
from tests.retrieval.test_unique_text_ranking import _put


@pytest.fixture
def index(native_text_searcher):
    """Two workspaces over three blocks of texts; the second holds few passages beside many of the first."""
    searcher = native_text_searcher
    for block in range(3):
        _next_text(searcher, block * native.BLOCK_ROWS)
        for n in range(5):
            _put(searcher, f'{block}-{n}.md', f'passage {n} of block {block}', workspace='b' if n == 4 else 'a', vector=_vector(block, n))
    return searcher


def _vector(block, n):
    return math.cos(block + n), math.sin(block + n), .1


def _next_text(searcher, atom: int) -> None:
    texts = searcher.conn.payloads.catalog._conn
    texts.execute("UPDATE sqlite_sequence SET seq=? WHERE name='text_atoms'", (atom,))
    texts.commit()


DAMAGE = {
    'the codes of one block': f'DELETE FROM search_scope_codes WHERE atom_id/{native.BLOCK_ROWS}=1',
    'the codes of a small workspace': "DELETE FROM search_scope_codes WHERE scope='corpus:b'",
    'the revision of one block': "DELETE FROM search_scope_revisions WHERE scope='codes:corpus:a:2'",
    'codes that differ from their vectors': f'UPDATE search_scope_codes SET code=zeroblob(8) WHERE atom_id/{native.BLOCK_ROWS}=0',
}
KEYWORD_DAMAGE = {
    'the keywords of one block': f'DELETE FROM lexical_documents WHERE atom_id/{native.BLOCK_ROWS}=1',
    'a count that is wrong': 'UPDATE lexical_blocks SET documents=documents+1 WHERE block=2',
}


def test_opening_looks_into_every_block_of_a_large_workspace(index, monkeypatch):
    """The newest passages of a workspace lie in few blocks, so they cannot speak for the others."""
    monkeypatch.setattr(coverage_checks, '_PER_WORKSPACE', 1)
    assert not sample_lacks_codes(index.conn)
    index.conn.execute(DAMAGE['the codes of one block'])
    assert sample_lacks_codes(index.conn)


@pytest.mark.parametrize('damage', DAMAGE)
def test_opening_finds_a_part_without_codes(index, damage):
    assert not sample_lacks_codes(index.conn)
    index.conn.execute(DAMAGE[damage])
    assert sample_lacks_codes(index.conn)


@pytest.mark.parametrize('damage', KEYWORD_DAMAGE)
def test_opening_finds_a_part_without_keywords(index, damage):
    require_sampled_keywords(index.conn)
    index.conn.execute(KEYWORD_DAMAGE[damage])
    with pytest.raises(SchemaMismatchError, match='refresh --all'):
        require_sampled_keywords(index.conn)


def test_each_workspace_is_listed_once_and_by_lookups(index):
    conn = index.conn
    assert held_workspaces(conn, 'chunk_search_atoms') == {'a', 'b'}
    plan = ' '.join(str(row[3]) for row in conn.execute(
        'EXPLAIN QUERY PLAN SELECT min(workspace_id) FROM ledger_files WHERE workspace_id>?', ('a',)))
    assert 'SEARCH' in plan
    assert held_workspaces(conn, 'ledger_files') == set()


def test_an_empty_index_lacks_nothing(native_text_searcher):
    assert not sample_lacks_codes(native_text_searcher.conn)


@pytest.fixture
def compared(monkeypatch):
    """Which blocks a check compares; ``whole`` for the whole index."""
    seen, original = [], coverage_checks.scope_codes_missing

    def record(conn, texts='1', parameters=()):
        seen.append(parameters[0] // native.BLOCK_ROWS if parameters else 'whole')
        return original(conn, texts, parameters)

    monkeypatch.setattr(coverage_checks, 'scope_codes_missing', record)
    return seen


def _check(checked, conn, compared):
    compared.clear()
    return checked.is_incomplete(conn), list(compared)


def test_a_repeated_check_compares_only_what_changed(index, compared):
    now = [0.]
    checked, conn = CheckedCoverage(clock=lambda: now[0]), index.conn
    assert _check(checked, conn, compared) == (False, ['whole'])
    assert _check(checked, conn, compared) == (False, [])
    _put(index, 'new.md', 'a passage in the newest block', vector=_vector(7, 7))
    assert _check(checked, conn, compared) == (False, [2])
    conn.execute("UPDATE chunks SET invalid_at='2026-09-09' WHERE source_path='0-4.md'")
    conn.commit()
    assert _check(checked, conn, compared) == (False, [0])
    now[0] += coverage_checks.WHOLE_SECONDS
    assert _check(checked, conn, compared) == (False, ['whole']), 'once a day it looks at everything again'
    assert _check(checked, conn, compared) == (False, [])


@pytest.mark.parametrize('damage', [*DAMAGE, *KEYWORD_DAMAGE])
def test_a_repeated_check_finds_damage_and_keeps_saying_so(index, compared, damage):
    now = [0.]
    checked, conn = CheckedCoverage(clock=lambda: now[0]), index.conn
    assert not checked.is_incomplete(conn)
    conn.execute('SAVEPOINT intact')
    conn.execute((DAMAGE | KEYWORD_DAMAGE)[damage])
    if damage == 'the keywords of one block':
        # Nothing else of the block changed, so the daily look at everything finds it.
        assert not checked.is_incomplete(conn)
        now[0] += coverage_checks.WHOLE_SECONDS
    assert checked.is_incomplete(conn) and checked.is_incomplete(conn)
    conn.execute('ROLLBACK TO intact')
    assert not checked.is_incomplete(conn)


def test_a_code_the_triggers_missed_is_found_in_the_block_whose_vector_changed(index, compared):
    checked, conn = CheckedCoverage(), index.conn
    assert not checked.is_incomplete(conn)
    for trigger in ('code_partition_insert', 'scope_code_delete'):
        conn.execute(f'DROP TRIGGER {trigger}')
    [chunk] = conn.execute("SELECT rowid FROM chunks WHERE source_path='1-2.md'").fetchone()
    replace_chunk_vector(conn, chunk, pack_embedding([.2, .3, .4]))
    conn.commit()
    assert _check(checked, conn, compared) == (True, [1])
