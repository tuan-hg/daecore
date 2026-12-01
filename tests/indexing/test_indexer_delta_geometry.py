from __future__ import annotations

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from daecore.storage.index import connections
from tests._helpers.chunk_geometry import CharacterCounter, character_geometry
from tests._helpers.model_stubs import model_free_release_stack as _stub_embedder
from tests._helpers.watching import apply_file_turn
from tests.indexing.test_ledger_candidate import _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')
_WSID = 'ws-a'
BODY_A = 'A note with enough material for indexing.'


def _html(heading: str, body: str) -> str:
    return f'<html><body><h2>{heading}</h2><p>{body}</p></body></html>'


def _workspace(repo):
    # A native document keeps the parser path and its passage geometry; text formats are packed.
    work = _Workspaces(repo, {_WSID: {'notes.html': _html('Small', BODY_A).encode()}})
    return work.workspace(_WSID).config, work.roots[_WSID] / 'docs/notes.html'



def test_delta_reconciles_overflow_parent_and_bounded_passages(
    tmp_path: Path,
    index_and_store_write_authority,
) -> None:
    config, source = _workspace(tmp_path)

    source.write_text(_html('Large', 'x' * 3000), encoding='utf-8')
    batches = []
    measure = CharacterCounter.measure_batch

    def measured(counter, texts, *, offset_tokenizer=None):
        batches.append(list(texts))
        return measure(counter, texts, offset_tokenizer=offset_tokenizer)

    with _stub_embedder(), patch.object(CharacterCounter, 'measure_batch', measured):
        apply_file_turn(config, source)
    assert len(batches) == 2
    assert set(batches[0]).isdisjoint(batches[1])

    conn = connections.open_db(str(config.index_path))
    try:
        passages = conn.execute(
            'SELECT content_ref, parent_id, passage_count, qrel_target_id FROM chunks '
            'WHERE workspace_id = ? AND source_path = ? ORDER BY passage_ordinal',
            (_WSID, 'docs/notes.html'),
        ).fetchall()
        parents = conn.execute(
            'SELECT content_ref FROM chunk_parents WHERE workspace_id = ? AND source_path = ?',
            (_WSID, 'docs/notes.html'),
        ).fetchall()
        from daecore.storage.index.payloads import hydrate_text_rows

        passages = hydrate_text_rows(conn, passages)
        parents = hydrate_text_rows(conn, parents)
    finally:
        conn.close()
    assert len(passages) > 1
    assert len(parents) == 1
    assert all(len(row['content']) <= 1024 for row in passages)
    assert len({row['parent_id'] for row in passages}) == 1
    assert {row['passage_count'] for row in passages} == {len(passages)}
    assert len({row['qrel_target_id'] for row in passages}) == len(passages)
    assert 'x' * 2000 in parents[0]['content']

    source.write_text(_html('Small', BODY_A), encoding='utf-8')
    with _stub_embedder():
        apply_file_turn(config, source)

    conn = connections.open_db(str(config.index_path))
    try:
        assert conn.execute(
            'SELECT COUNT(*) FROM chunk_parents WHERE workspace_id = ? AND source_path = ?',
            (_WSID, 'docs/notes.html'),
        ).fetchone()[0] == 0
    finally:
        conn.close()


def test_delta_does_not_insert_parser_rows_removed_by_canonicalization(
    tmp_path: Path,
    index_and_store_write_authority,
) -> None:
    config, source = _workspace(tmp_path)
    source.write_text(_html('Filtered', f'{BODY_A} changed'), encoding="utf-8")
    base = character_geometry()

    class _EmptyCanonicalGeometry:
        counter = base.counter
        max_total_tokens = base.max_total_tokens
        fit_file = base.fit_file

        @staticmethod
        def canonicalize(_chunks, *, fitted):
            return []

        @staticmethod
        def project(_chunks, *, fitted):
            raise AssertionError("an empty canonical set must not be projected")

    with (
        _stub_embedder(),
        patch(
            "daecore.inference.passage_geometry.passage_geometry_for_config",
            return_value=_EmptyCanonicalGeometry(),
        ),
    ):
        apply_file_turn(config, source)

    conn = connections.open_db(str(config.index_path))
    try:
        count = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE workspace_id = ? AND source_path = ?",
            (_WSID, "docs/notes.html"),
        ).fetchone()[0]
    finally:
        conn.close()
    assert count == 0


def test_delta_refuses_index_without_geometry_version_metadata(
    tmp_path: Path,
    index_and_store_write_authority,
) -> None:
    config, source = _workspace(tmp_path)
    conn = connections.open_db(str(config.index_path))
    try:
        conn.execute("DELETE FROM daecore_meta WHERE key = 'geometry_version'")
        conn.commit()
    finally:
        conn.close()
    source.write_text("## Changed\n\nchanged body\n", encoding="utf-8")

    with _stub_embedder():
        assert apply_file_turn(config, source) == 'contract'
    with closing(connections.open_db_readonly(config.index_path)) as conn:
        assert conn.execute('SELECT COUNT(*) FROM chunks WHERE workspace_id=?', (_WSID,)).fetchone()[0] == 1


def test_deletion_delta_refuses_index_without_geometry_version_metadata(
    tmp_path: Path,
    index_and_store_write_authority,
) -> None:
    config, source = _workspace(tmp_path)
    conn = connections.open_db(str(config.index_path))
    try:
        conn.execute("DELETE FROM daecore_meta WHERE key = 'geometry_version'")
        conn.commit()
    finally:
        conn.close()
    source.unlink()

    with _stub_embedder():
        assert apply_file_turn(config, source) == 'contract'
    with closing(connections.open_db_readonly(config.index_path)) as conn:
        assert conn.execute('SELECT COUNT(*) FROM chunks WHERE workspace_id=?', (_WSID,)).fetchone()[0] == 1
