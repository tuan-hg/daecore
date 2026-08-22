"""Integration test: real sqlite-vec C extension end-to-end.

Closes a real coverage gap: every other test in this suite stubs
`sqlite_vec` to a no-op (`_stub_sqlite_vec()` in test_storage / test_searcher
/ test_server / test_cli / test_indexer). Without this test, a breaking
change to the sqlite-vec ABI — `vec0` virtual table shape, `MATCH`
operator, distance metric — would ship green.

Embeddings are synthetic, not from fastembed. The goal here is to
exercise the C extension's storage + retrieval path; real-embedder
end-to-end coverage belongs in a separate (slower, network-dependent)
test that is out of scope for v0.1.0 CI.
"""
from __future__ import annotations

import importlib
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path

import pytest


def _ensure_real_sqlite_vec():
    """Force the real sqlite-vec C extension into the active import graph.

    Other test modules in this suite stub `sqlite_vec` via
    `_stub_sqlite_vec()` (replaces `sys.modules['sqlite_vec']` with a fake
    module whose `load` is a no-op). Once that stub is bound into
    `daecore.storage`'s namespace, every subsequent `storage.open_db()`
    silently fails to register the `vec0` virtual table — and the next
    `CREATE VIRTUAL TABLE ... USING vec0` raises `OperationalError`.

    Skip the test module entirely if the real C extension can't be
    loaded; otherwise rebind it into `daecore.storage` so this test sees
    the same `sqlite_vec` it imported.
    """
    sys.modules.pop("sqlite_vec", None)
    try:
        real = importlib.import_module("sqlite_vec")
    except ImportError:
        return None
    # Sanity: the stub's `serialize_float32` is `lambda values: values`.
    # The real one returns bytes.
    if not hasattr(real, "serialize_float32"):
        return None
    sample = real.serialize_float32([0.5])
    if not isinstance(sample, bytes | bytearray):
        return None
    return real


sqlite_vec = _ensure_real_sqlite_vec()
if sqlite_vec is None:
    pytest.skip("sqlite_vec real C extension not available", allow_module_level=True)

# Rely on tests/conftest.py's real-sqlite_vec preload: it loads the C extension
# before any stub module runs, so daecore.storage binds the real vec0 at its first
# import. Do NOT pop daecore.storage / daecore.retrieval.searcher here to force a
# re-import -- that forks the module identity: modules imported earlier (e.g.
# daecore.retrieval.indexer) keep the ORIGINAL storage object, while a later
# `from daecore import storage` would resolve a NEW one. A downstream
# `patch.object(storage, 'set_meta', ...)` then patches a different object than the
# one indexer captured, silently bypassing the mock (regressed ReembedOnlyTests's
# vec-swap-rollback assertion in full-suite collection order).
from daecore import storage  # noqa: E402
from daecore.retrieval.searcher import SemanticSearcher  # noqa: E402

# Defensive: if some other module captured a stale `storage.sqlite_vec`
# earlier, force-rebind to the real one just imported.
storage.sqlite_vec = sqlite_vec


# 768 to match the default embedder's stored dim. The vectors themselves
# are synthetic — labeled `BAAI/bge-base-en-v1.5` only to satisfy
# `verify_schema`'s dim cross-check, NOT to claim they're real embeddings.
EMBED_DIM = 768
EMBEDDER_LABEL = "BAAI/bge-base-en-v1.5"


def _unit_vec(seed: int) -> list[float]:
    """Deterministic unit vector from a small int seed.

    Avoids numpy as a test-time dep. Constructs a vector by spreading
    `seed` over the dimensions, then L2-normalizes. Different seeds
    produce vectors with different cosine similarities to one another;
    the test exploits this to set up a known similarity ordering.
    """
    raw = [((seed * (i + 1)) % 7) - 3 for i in range(EMBED_DIM)]
    norm = (sum(x * x for x in raw)) ** 0.5
    if norm == 0:
        # Fallback: a single nonzero dim. Should not happen given the
        # `% 7 - 3` shift, but bounded so the test stays deterministic.
        return [1.0] + [0.0] * (EMBED_DIM - 1)
    return [x / norm for x in raw]


def _serialize_f32(v: list[float]) -> bytes:
    """sqlite-vec accepts the canonical little-endian float32 packing."""
    return struct.pack(f"{len(v)}f", *v)


class SqliteVecIntegrationTests(unittest.TestCase):
    """End-to-end: init_schema → insert_chunk → SemanticSearcher.search."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_index.db"

    def tearDown(self):
        self._tmp.cleanup()

    def _build_corpus(self) -> None:
        """Build a 5-chunk corpus with deterministic synthetic embeddings."""
        from tests._helpers.chunk_geometry import (
            character_geometry,
            stamp_geometry_meta,
        )
        from tests._helpers.execution_profile import stamp_embedding_execution
        conn = storage.open_db(str(self.db_path))
        try:
            storage.init_schema(conn, embed_dim=EMBED_DIM)
            storage.set_meta(conn, "embedder_model", EMBEDDER_LABEL)
            storage.set_meta(conn, "embedder_dim", str(EMBED_DIM))
            storage.set_meta(conn, "schema_version", str(storage.SCHEMA_VERSION))
            storage.set_meta(conn, "indexed_at", str(int(time.time())))
            stamp_geometry_meta(conn, character_geometry())
            stamp_embedding_execution(conn)
            now = int(time.time())
            from tests._helpers.chunks import make_chunk, project_chunks

            for seed in range(1, 6):
                # Projection stamps one source path at a time.
                chunk = project_chunks([
                    make_chunk(
                        f"This is chunk number {seed} content for testing.",
                        source="test_source",
                        source_path=f"docs/chunk_{seed}.md",
                        section_path=f"## Chunk {seed}",
                        type=None,
                        title=f"Chunk {seed}",
                    )
                ], source_name="test_source")[0]
                rowid = storage.insert_chunk(
                    conn,
                    chunk=chunk,
                    embedding=_unit_vec(seed),
                    now_epoch=now,
                )
                self.assertGreater(rowid, 0)
            conn.commit()
        finally:
            conn.close()

    def test_cosine_null_distance_does_not_consume_knn_slot(self):
        """An invalid zero vector cannot displace a valid top-k candidate."""
        conn = storage.open_db(str(self.db_path))
        try:
            storage.init_schema(conn, embed_dim=EMBED_DIM)
            conn.execute(
                'INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)',
                (1, sqlite_vec.serialize_float32([0.0] * EMBED_DIM)),
            )
            conn.execute(
                'INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)',
                (2, sqlite_vec.serialize_float32(_unit_vec(1))),
            )

            searcher = SemanticSearcher.__new__(SemanticSearcher)
            searcher.conn = conn
            searcher._drift = None

            pairs = searcher._dense_retrieve(_unit_vec(1), top_n=1)

            self.assertEqual(pairs, [(2, 1.0)])
        finally:
            conn.close()

    def test_real_sqlite_vec_search_returns_ranked_results(self):
        """The C extension MATCH produces a valid ranked result set."""
        self._build_corpus()

        searcher = SemanticSearcher(
            str(self.db_path),
            embedder_model=EMBEDDER_LABEL,
            reranker_model="test/synthetic-reranker",
        )
        try:
            self.assertEqual(searcher.chunk_count, 5)

            # Query with the exact embedding for seed=3 — that chunk should
            # be the top hit (cosine sim = 1.0 to itself).
            query_emb = _unit_vec(3)
            results = searcher.search(
                query_emb,
                threshold=-1.0,  # accept all; this checks ordering, not filtering
                max_results=5,
            )
            self.assertEqual(len(results), 5)

            # Top result must be the seed=3 chunk: same source_path.
            self.assertEqual(results[0]["source_path"], "docs/chunk_3.md")
            # Score for an exact-match query is monotonic with cosine sim;
            # for a unit vector, that's ~1.0. Allow float tolerance.
            self.assertGreater(results[0]["score"], 0.99)

            # Scores must be monotonically non-increasing.
            for i in range(len(results) - 1):
                self.assertGreaterEqual(
                    results[i]["score"], results[i + 1]["score"],
                    f"results[{i}].score < results[{i+1}].score — ordering broken",
                )
        finally:
            searcher.close()

    def test_source_filter_widens_dense_pool(self):
        """C-1 regression guard: source_filter widens dense retrieval pool.

        Without the widening fix, a small top_n followed by post-filter
        could miss in-source candidates that cross-source dominators
        displaced. Here all chunks share `source='test_source'`, so the
        filter accepts everything — this only confirms the path runs and
        returns a complete result set.
        """
        self._build_corpus()
        searcher = SemanticSearcher(
            str(self.db_path),
            embedder_model=EMBEDDER_LABEL,
            reranker_model="test/synthetic-reranker",
        )
        try:
            query_emb = _unit_vec(2)
            results = searcher.search(
                query_emb,
                source_filter="test_source",
                threshold=-1.0,
                max_results=5,
            )
            self.assertEqual(len(results), 5)
            self.assertTrue(
                all(r["source"] == "test_source" for r in results),
                "source_filter let through a foreign-source chunk",
            )
        finally:
            searcher.close()

    def test_serialize_format_matches_sqlite_vec(self):
        """Sanity: `sqlite_vec.serialize_float32` matches local struct.pack."""
        local = _serialize_f32([0.1, 0.2, 0.3])
        upstream = sqlite_vec.serialize_float32([0.1, 0.2, 0.3])
        self.assertEqual(local, upstream)


if __name__ == "__main__":
    unittest.main()
