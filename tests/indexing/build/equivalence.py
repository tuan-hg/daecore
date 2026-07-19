"""Semantic equivalence assertions for clean and resumed index builds."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from daecore import storage

_CHUNK_COLUMNS = (
    "id",
    "source",
    "source_path",
    "section_path",
    "content",
    "date",
    "type",
    "title",
    "metadata",
    "content_type",
    "content_types",
    "lifecycle_state",
    "authority",
    "facet_confidence",
    "action_vector",
    "facet_posteriors",
    "classifier_version",
    "tau_version",
    "memory_class",
    "memory_id",
    "workspace_id",
    "zone",
    "valid_at",
    "invalid_at",
    "corpus_date",
)


def _rows(conn, query: str):
    return [tuple(row) for row in conn.execute(query).fetchall()]


def _vectors(conn) -> dict[str, bytes]:
    return {
        str(row[0]): bytes(row[1])
        for row in conn.execute(
            "SELECT chunks.id, vec_chunks.embedding FROM chunks "
            "JOIN vec_chunks ON vec_chunks.rowid = chunks.rowid "
            "ORDER BY chunks.id"
        )
    }


def assert_semantic_equivalent(
    actual_path: Path,
    expected_path: Path,
    *,
    exact_vector_ids: frozenset[str] = frozenset(),
    vector_atol: float = 1e-6,
) -> None:
    """Assert that two generations expose the same retrieval semantics.

    Volatile build timestamps, rowids, and checkpoint bookkeeping are excluded.
    Reused vector ids can be pinned byte-for-byte; fresh inference vectors use a
    narrow float tolerance so provider-level arithmetic noise is not mistaken
    for a semantic difference.
    """
    actual = storage.open_db_readonly(actual_path)
    expected = storage.open_db_readonly(expected_path)
    try:
        columns = ", ".join(_CHUNK_COLUMNS)
        assert _rows(actual, f"SELECT {columns} FROM chunks ORDER BY id") == _rows(
            expected,
            f"SELECT {columns} FROM chunks ORDER BY id",
        )
        assert _rows(
            actual,
            "SELECT src_chunk_id, dst_source_path, ref_type, confidence "
            "FROM chunk_references ORDER BY 1, 2, 3",
        ) == _rows(
            expected,
            "SELECT src_chunk_id, dst_source_path, ref_type, confidence "
            "FROM chunk_references ORDER BY 1, 2, 3",
        )

        actual_vectors = _vectors(actual)
        expected_vectors = _vectors(expected)
        assert actual_vectors.keys() == expected_vectors.keys()
        for chunk_id, actual_blob in actual_vectors.items():
            expected_blob = expected_vectors[chunk_id]
            if chunk_id in exact_vector_ids:
                assert actual_blob == expected_blob
                continue
            np.testing.assert_allclose(
                np.frombuffer(actual_blob, dtype="<f4"),
                np.frombuffer(expected_blob, dtype="<f4"),
                rtol=0.0,
                atol=vector_atol,
            )

        for key in (
            "schema_version",
            "embedder_model",
            "embedder_dim",
            "embedder_max_seq",
            "config_hash",
        ):
            assert storage.get_meta(actual, key) == storage.get_meta(expected, key)
    finally:
        actual.close()
        expected.close()


__all__ = ["assert_semantic_equivalent"]
