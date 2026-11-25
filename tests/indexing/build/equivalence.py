"""Semantic equivalence assertions for clean and resumed index builds."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from daecore.storage.index import connections, metadata, vector_encoding
from daecore.storage.index.schema import CHUNK_COLUMNS, digest_column
from daecore.storage.index.search_atoms import chunk_vector_relation

# Columns that legitimately differ between two independent builds of the same
# content: occurrence identities fold the revision's first-seen time into
# their hashes (stored as digest bytes), the temporal stamps read the build
# clock, and the row epochs are write times. Everything else on the current
# chunks schema must match.
_VOLATILE_COLUMNS = frozenset({
    digest_column("qrel_target_id"),
    digest_column("parent_qrel_target_id"),
    digest_column("revision_occurrence_id"),
    "updated_at",
    "created_at",
    "written_at",
})

_CHUNK_COLUMNS = tuple(
    column for column in CHUNK_COLUMNS if column not in _VOLATILE_COLUMNS
)
assert _VOLATILE_COLUMNS < set(CHUNK_COLUMNS), "volatile columns must name stored chunk columns"


def _rows(conn, query: str):
    return [tuple(row) for row in conn.execute(query).fetchall()]


def _vectors(conn) -> dict[str, bytes]:
    relation = chunk_vector_relation(conn)
    rows = conn.execute(
            "SELECT chunks.id, v.embedding_ref FROM chunks "
            f"JOIN {relation} v ON v.rowid = chunks.rowid "
            "ORDER BY chunks.id"
        ).fetchall()
    return dict(zip((str(row[0]) for row in rows), conn.payloads.read(row[1] for row in rows), strict=True))


def assert_semantic_equivalent(
    actual_path: Path,
    expected_path: Path,
    *,
    exact_vector_ids: frozenset[str] = frozenset(),
    vector_atol: float = 1e-6,
    source_renamed: frozenset[str] = frozenset(),
) -> None:
    """Assert that two generations expose the same retrieval semantics.

    Volatile build timestamps, occurrence identities, rowids, and checkpoint
    bookkeeping are excluded. Reused vector ids can be pinned byte-for-byte;
    fresh inference vectors use a narrow float tolerance so provider-level
    arithmetic noise is not mistaken for a semantic difference.

    ``source_renamed`` names passages whose ``source`` alone may differ: the
    full build gives a discovered file a generated source name, which the file
    ledger's route replaces with its lane's name until the cutover retires
    generated names. Every other column of those passages must still match.
    """
    actual = connections.open_db_readonly(actual_path)
    expected = connections.open_db_readonly(expected_path)
    columns = ", ".join(_CHUNK_COLUMNS)
    source_at = _CHUNK_COLUMNS.index("source")

    def chunk_rows(conn):
        return [
            (*row[:source_at], None, *row[source_at + 1:]) if row[0] in source_renamed else row
            for row in _rows(conn, f"SELECT {columns} FROM chunks ORDER BY id")
        ]

    try:
        assert chunk_rows(actual) == chunk_rows(expected)
        assert _rows(
            actual,
            f"SELECT {columns} FROM chunk_parents ORDER BY id",
        ) == _rows(
            expected,
            f"SELECT {columns} FROM chunk_parents ORDER BY id",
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
                vector_encoding.unpack_embedding(actual_blob),
                vector_encoding.unpack_embedding(expected_blob),
                rtol=0.0,
                atol=vector_atol,
            )

        for key in (
            "schema_version",
            "embedder_model",
            "embedder_fingerprint",
            "embedder_dim",
            "embedder_max_seq",
            "chunking_contract_version",
            "geometry_version",
            "passage_counter_sha256",
            "passage_total_tokens",
            "config_hash",
        ):
            assert metadata.get_meta(actual, key) == metadata.get_meta(expected, key)
    finally:
        actual.close()
        expected.close()


__all__ = ["assert_semantic_equivalent"]
