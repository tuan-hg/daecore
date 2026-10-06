from __future__ import annotations

from pathlib import Path

import pytest

from daecore.chunking.contract import CHUNKING_CONTRACT_VERSION, GEOMETRY_VERSION
from daecore.retrieval.searcher import SemanticSearcher, embedding_compatibility_evidence
from daecore.storage.index import (
    chunk_projection,
    connections,
    errors,
    metadata,
    model_policy,
    profiles,
)
from daecore.storage.index.schema import stable_qrel_target_id


@pytest.mark.parametrize('table', ['chunks', 'chunk_parents'])
@pytest.mark.parametrize('offset', [None, False, True, '', '3', 0.0, 1.5, [], {}, -1, 100])
def test_invalid_header_boundaries_cannot_enter_storage(tmp_path, table, offset):
    from tests._helpers.chunk_geometry import character_geometry
    from tests._helpers.chunks import projected_chunk

    conn = connections.open_db(tmp_path / 'invalid.db')
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        projection = character_geometry(8).project([projected_chunk('Header\n\nBody words.')])
        if table == 'chunks':
            chunk = dict(projection.passages[0])
            write = chunk_projection.stage_chunk
        else:
            chunk = dict(projection.overflow_parents[0])
            write = chunk_projection.stage_chunk_parent
        chunk['header_length'] = offset
        with pytest.raises(ValueError, match='header length'):
            write(conn, chunk=chunk, now_epoch=1)
        assert conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0] == 0
    finally:
        conn.close()


def test_parent_and_child_header_offsets_survive_storage_and_refresh(tmp_path):
    from daecore.storage.index.payloads import hydrate_text_rows
    from tests._helpers.chunk_geometry import character_geometry
    from tests._helpers.chunks import projected_chunk

    chunk = projected_chunk('HEADbodyhere', header_length=4)
    projection = character_geometry(8).project([chunk])
    conn = connections.open_db(tmp_path / 'headers.db')
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        [parent] = projection.overflow_parents
        chunk_projection.stage_chunk_parent(conn, chunk=parent, now_epoch=1)
        for row in projection.passages:
            chunk_projection.stage_chunk(conn, chunk=row, now_epoch=1)
        assert conn.execute('SELECT header_length FROM chunk_parents').fetchone()[0] == 4
        rows = hydrate_text_rows(conn, conn.execute('SELECT * FROM chunks ORDER BY passage_ordinal').fetchall())
        assert [row['content'][row['header_length']:] for row in rows] == ['body', 'here']
        first = dict(projection.passages[0])
        first.pop('header_length')
        chunk_projection.refresh_chunk_projection(conn, first['id'], chunk=first, now_epoch=2)
        assert conn.execute('SELECT header_length FROM chunks WHERE id=?', (first['id'],)).fetchone()[0] == 0
        chunk_projection.refresh_chunk_projection(conn, first['id'], chunk=projection.passages[0], now_epoch=3)
        assert conn.execute('SELECT header_length FROM chunks WHERE id=?', (first['id'],)).fetchone()[0] == 4
        from daecore_core.sqlcipher.dbapi2 import IntegrityError

        for table in ('chunks', 'chunk_parents'):
            with pytest.raises(IntegrityError, match='CHECK constraint failed'):
                conn.execute(f'UPDATE {table} SET header_length=1.5')
    finally:
        conn.close()


def test_sibling_passage_ordinals_have_distinct_qrel_identities() -> None:
    shared = {
        "source_uid": "a" * 64,
        "revision_occurrence_id": "b" * 64,
        "atom_identity": "c" * 64,
        "passage_hash": "d" * 64,
    }

    assert stable_qrel_target_id(**shared, passage_ordinal=0) != (
        stable_qrel_target_id(**shared, passage_ordinal=1)
    )


def test_current_schema_has_overflow_parent_storage_and_passage_coordinates(
    tmp_path: Path,
) -> None:
    """Without both surfaces, an oversized parent is either lost or embedded whole."""

    conn = connections.open_db(tmp_path / "index.db")
    try:
        chunk_projection.init_schema(conn, embed_dim=3)

        tables = {
            str(row[0])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        chunk_columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(chunks)")}
        parent_columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(chunk_parents)")}

        assert "chunk_parents" in tables
        # The parent identities are stored as digest bytes; their hex names
        # are virtual columns, which table_info does not list.
        assert profiles.PARENT_GEOMETRY_COLUMNS == {
            "geometry_version",
            "parent_content_hash_bytes",
            "parent_id",
            "parent_qrel_target_id_bytes",
            "passage_count",
            "passage_ordinal",
        }
        assert profiles.PARENT_GEOMETRY_COLUMNS <= chunk_columns
        assert parent_columns == chunk_columns
    finally:
        conn.close()


def test_initialization_refuses_a_partial_parent_only_layout(tmp_path: Path) -> None:
    conn = connections.open_db(tmp_path / "partial.db")
    try:
        conn.execute("CREATE TABLE chunk_parents(id TEXT PRIMARY KEY)")
        conn.commit()

        with pytest.raises(errors.SchemaMismatchError):
            chunk_projection.init_schema(conn, embed_dim=3)
    finally:
        conn.close()


def test_current_schema_verification_refuses_a_missing_parent_table(tmp_path: Path) -> None:
    conn = connections.open_db(tmp_path / "verify.db")
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        conn.execute("DROP TABLE chunk_parents")

        with pytest.raises(errors.SchemaMismatchError, match="chunk_parents"):
            profiles.verify_schema(conn)
    finally:
        conn.close()


def test_drift_report_refuses_a_missing_parent_table(tmp_path: Path) -> None:
    conn = connections.open_db(tmp_path / "drift.db")
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        metadata.set_meta(conn, "embedder_dim", "3")
        metadata.set_meta(conn, "embedder_model", "model")
        conn.execute("DROP TABLE chunk_parents")

        report = profiles.check_version_drift(
            conn, embed_dim=3, embedder_model="model",
            compatibility=embedding_compatibility_evidence(),
        )

        assert (report.kind, report.severity) == ("schema-parents", "fail")
        assert report.refuse
        assert not report.dense_usable
        assert not report.bm25_usable
    finally:
        conn.close()


def test_searcher_refuses_a_generation_without_geometry_metadata(tmp_path: Path) -> None:
    index_path = tmp_path / "index.db"
    model = model_policy.EMBED_MODEL
    dim = model_policy.infer_embed_dim(model)
    conn = connections.open_db(index_path)
    try:
        chunk_projection.init_schema(conn, embed_dim=dim)
        metadata.set_meta(conn, "embedder_dim", str(dim))
        metadata.set_meta(conn, "embedder_model", model)
        metadata.set_meta(
            conn,
            "chunking_contract_version",
            str(CHUNKING_CONTRACT_VERSION),
        )
        metadata.set_meta(conn, "geometry_version", GEOMETRY_VERSION)
        metadata.set_meta(conn, "passage_counter_sha256", "a" * 64)
        metadata.set_meta(conn, "passage_total_tokens", "1024")
        conn.execute("DELETE FROM daecore_meta WHERE key = 'geometry_version'")
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(errors.SchemaMismatchError, match="geometry_version"):
        SemanticSearcher(index_path, embedder_model=model, announce_drift=False)
