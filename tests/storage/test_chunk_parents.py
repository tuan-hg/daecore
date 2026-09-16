from __future__ import annotations

from pathlib import Path

import pytest

from daecore import storage
from daecore.chunking import CHUNKING_CONTRACT_VERSION, GEOMETRY_VERSION
from daecore.retrieval.searcher import SemanticSearcher
from daecore.storage.schema import stable_qrel_target_id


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

    conn = storage.open_db(tmp_path / "index.db")
    try:
        storage.init_schema(conn, embed_dim=3)

        tables = {
            str(row[0])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        chunk_columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(chunks)")}
        parent_columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(chunk_parents)")}

        assert "chunk_parents" in tables
        # The parent identities are stored as digest bytes; their hex names
        # are virtual columns, which table_info does not list.
        assert storage.PARENT_GEOMETRY_COLUMNS == {
            "geometry_version",
            "parent_content_hash_bytes",
            "parent_id",
            "parent_qrel_target_id_bytes",
            "passage_count",
            "passage_ordinal",
        }
        assert storage.PARENT_GEOMETRY_COLUMNS <= chunk_columns
        assert parent_columns == chunk_columns
    finally:
        conn.close()


def test_initialization_refuses_a_partial_parent_only_layout(tmp_path: Path) -> None:
    conn = storage.open_db(tmp_path / "partial.db")
    try:
        conn.execute("CREATE TABLE chunk_parents(id TEXT PRIMARY KEY)")
        conn.commit()

        with pytest.raises(storage.SchemaMismatchError):
            storage.init_schema(conn, embed_dim=3)
    finally:
        conn.close()


def test_current_schema_verification_refuses_a_missing_parent_table(tmp_path: Path) -> None:
    conn = storage.open_db(tmp_path / "verify.db")
    try:
        storage.init_schema(conn, embed_dim=3)
        conn.execute("DROP TABLE chunk_parents")

        with pytest.raises(storage.SchemaMismatchError, match="chunk_parents"):
            storage.verify_schema(conn)
    finally:
        conn.close()


def test_drift_report_refuses_a_missing_parent_table(tmp_path: Path) -> None:
    conn = storage.open_db(tmp_path / "drift.db")
    try:
        storage.init_schema(conn, embed_dim=3)
        storage.set_meta(conn, "embedder_dim", "3")
        storage.set_meta(conn, "embedder_model", "model")
        conn.execute("DROP TABLE chunk_parents")

        report = storage.check_version_drift(conn, embed_dim=3, embedder_model="model")

        assert (report.kind, report.severity) == ("schema-parents", "fail")
        assert report.refuse
        assert not report.dense_usable
        assert not report.bm25_usable
    finally:
        conn.close()


def test_searcher_refuses_a_generation_without_geometry_metadata(tmp_path: Path) -> None:
    index_path = tmp_path / "index.db"
    model = storage.EMBED_MODEL
    dim = storage.infer_embed_dim(model)
    conn = storage.open_db(index_path)
    try:
        storage.init_schema(conn, embed_dim=dim)
        storage.set_meta(conn, "embedder_dim", str(dim))
        storage.set_meta(conn, "embedder_model", model)
        storage.set_meta(
            conn,
            "chunking_contract_version",
            str(CHUNKING_CONTRACT_VERSION),
        )
        storage.set_meta(conn, "geometry_version", GEOMETRY_VERSION)
        storage.set_meta(conn, "passage_counter_sha256", "a" * 64)
        storage.set_meta(conn, "passage_total_tokens", "1024")
        conn.execute("DELETE FROM daecore_meta WHERE key = 'geometry_version'")
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(storage.SchemaMismatchError, match="geometry_version"):
        SemanticSearcher(index_path, embedder_model=model, announce_drift=False)
