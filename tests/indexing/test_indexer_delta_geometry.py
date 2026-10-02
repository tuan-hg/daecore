from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from daecore.retrieval import delta
from daecore.retrieval.build import global_build, reembed
from daecore.storage.index import connections, errors
from tests._helpers.chunk_geometry import character_geometry
from tests._helpers.model_stubs import model_free_release_stack as _stub_embedder
from tests.indexing.test_indexer_delta import (
    _WSID,
    BODY_A,
    _make_config,
    _seeded_index,
)


def test_delta_reconciles_overflow_parent_and_bounded_passages(
    tmp_path: Path,
    index_and_store_write_authority,
) -> None:
    repo = tmp_path.resolve()
    (repo / 'docs').mkdir()
    source = repo / 'docs' / 'notes.md'
    config = _make_config(repo)
    _seeded_index(config, source, f'## Small\n\n{BODY_A}\n')

    source.write_text('## Large\n\n' + ('x' * 3000) + '\n', encoding='utf-8')
    with _stub_embedder():
        delta.delta_update_for_file(config, source)

    conn = connections.open_db(str(config.index_path))
    try:
        passages = conn.execute(
            'SELECT content_ref, parent_id, passage_count, qrel_target_id FROM chunks '
            'WHERE workspace_id = ? AND source_path = ? ORDER BY passage_ordinal',
            (_WSID, 'docs/notes.md'),
        ).fetchall()
        parents = conn.execute(
            'SELECT content_ref FROM chunk_parents WHERE workspace_id = ? AND source_path = ?',
            (_WSID, 'docs/notes.md'),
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

    source.write_text(f'## Small\n\n{BODY_A}\n', encoding='utf-8')
    with _stub_embedder():
        delta.delta_update_for_file(config, source)

    conn = connections.open_db(str(config.index_path))
    try:
        assert conn.execute(
            'SELECT COUNT(*) FROM chunk_parents WHERE workspace_id = ? AND source_path = ?',
            (_WSID, 'docs/notes.md'),
        ).fetchone()[0] == 0
    finally:
        conn.close()


def test_reembed_falls_back_when_geometry_metadata_is_absent(
    tmp_path: Path,
    index_and_store_write_authority,
) -> None:
    repo = tmp_path.resolve()
    (repo / "docs").mkdir()
    source = repo / "docs" / "notes.md"
    config = _make_config(repo)
    _seeded_index(config, source, f"## Small\n\n{BODY_A}\n")

    from daecore.storage.index.pointer import resolve_index_path

    conn = connections.open_db(resolve_index_path(config.index_path))
    try:
        conn.execute(
            "DELETE FROM daecore_meta WHERE key IN "
            "('chunking_contract_version', 'geometry_version', "
            "'passage_counter_sha256', 'passage_total_tokens')"
        )
        conn.commit()
    finally:
        conn.close()

    with (
        _stub_embedder(),
        patch.object(global_build, "build_index", return_value={"mode": "full"}) as rebuild,
    ):
        result = reembed.reembed_index(config)

    assert result == {"mode": "full"}
    rebuild.assert_called_once_with(config)


def test_delta_does_not_insert_parser_rows_removed_by_canonicalization(
    tmp_path: Path,
    index_and_store_write_authority,
) -> None:
    repo = tmp_path.resolve()
    (repo / "docs").mkdir()
    source = repo / "docs" / "notes.md"
    config = _make_config(repo)
    _seeded_index(config, source, f"## Existing\n\n{BODY_A}\n")
    source.write_text(f"## Filtered\n\n{BODY_A} changed\n", encoding="utf-8")
    base = character_geometry()

    class _EmptyCanonicalGeometry:
        counter = base.counter
        max_total_tokens = base.max_total_tokens

        @staticmethod
        def canonicalize(_chunks):
            return []

        @staticmethod
        def project(_chunks):
            raise AssertionError("an empty canonical set must not be projected")

    with (
        _stub_embedder(),
        patch(
            "daecore.retrieval.build.identity.passage_geometry_for_config",
            return_value=_EmptyCanonicalGeometry(),
        ),
    ):
        delta.delta_update_for_file(config, source)

    conn = connections.open_db(str(config.index_path))
    try:
        count = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE workspace_id = ? AND source_path = ?",
            (_WSID, "docs/notes.md"),
        ).fetchone()[0]
    finally:
        conn.close()
    assert count == 0


def test_delta_refuses_index_without_geometry_version_metadata(
    tmp_path: Path,
    index_and_store_write_authority,
) -> None:
    repo = tmp_path.resolve()
    (repo / "docs").mkdir()
    source = repo / "docs" / "notes.md"
    config = _make_config(repo)
    _seeded_index(config, source, f"## Existing\n\n{BODY_A}\n")
    conn = connections.open_db(str(config.index_path))
    try:
        conn.execute("DELETE FROM daecore_meta WHERE key = 'geometry_version'")
        conn.commit()
    finally:
        conn.close()
    source.write_text("## Changed\n\nchanged body\n", encoding="utf-8")

    with _stub_embedder(), pytest.raises(
        errors.PassageGeometryMismatchError,
        match="geometry_version",
    ):
        delta.delta_update_for_file(config, source)


def test_deletion_delta_refuses_index_without_geometry_version_metadata(
    tmp_path: Path,
    index_and_store_write_authority,
) -> None:
    repo = tmp_path.resolve()
    (repo / "docs").mkdir()
    source = repo / "docs" / "notes.md"
    config = _make_config(repo)
    _seeded_index(config, source, f"## Existing\n\n{BODY_A}\n")
    conn = connections.open_db(str(config.index_path))
    try:
        conn.execute("DELETE FROM daecore_meta WHERE key = 'geometry_version'")
        conn.commit()
    finally:
        conn.close()
    source.unlink()

    with _stub_embedder(), pytest.raises(
        errors.PassageGeometryMismatchError,
        match="geometry_version",
    ):
        delta.delta_update_for_file(config, source)
