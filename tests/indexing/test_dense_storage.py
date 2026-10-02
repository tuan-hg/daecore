"""Encrypted vector storage and exact retrieval with deterministic synthetic inputs."""
from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from daecore.retrieval.searcher import SemanticSearcher
from daecore.storage.index import chunk_projection, connections, metadata, model_policy, schema

# Synthetic vectors exercise storage and ranking; model metadata supplies
# the dimension contract only.
EMBED_DIM = 768
EMBEDDER_LABEL = model_policy.DEFAULT_EMBED_MODEL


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


class DenseStorageIntegrationTests(unittest.TestCase):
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
            stamp_build_contract_meta,
        )
        from tests._helpers.execution_profile import stamp_embedding_execution
        conn = connections.open_db(str(self.db_path))
        try:
            chunk_projection.init_schema(conn, embed_dim=EMBED_DIM)
            metadata.set_meta(conn, "embedder_model", EMBEDDER_LABEL)
            metadata.set_meta(conn, "embedder_dim", str(EMBED_DIM))
            metadata.set_meta(conn, "schema_version", str(schema.SCHEMA_VERSION))
            metadata.set_meta(conn, "indexed_at", str(int(time.time())))
            stamp_build_contract_meta(conn, character_geometry())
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
                rowid = chunk_projection.insert_chunk(
                    conn,
                    chunk=chunk,
                    embedding=_unit_vec(seed),
                    now_epoch=now,
                )
                self.assertGreater(rowid, 0)
            conn.commit()
        finally:
            conn.close()

    def test_vector_search_returns_ranked_results(self):
        """The real dense reader produces a valid ranked result set."""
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

    def test_source_filter_applies_before_the_dense_limit(self):
        """Higher-scoring foreign passages cannot displace eligible evidence."""
        self._build_corpus()
        conn = connections.open_db(self.db_path)
        try:
            conn.execute("UPDATE chunks SET source='foreign' WHERE source_path<>'docs/chunk_4.md'")
            conn.commit()
        finally:
            conn.close()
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
                max_results=1,
            )
            self.assertEqual([r['source_path'] for r in results], ['docs/chunk_4.md'])
        finally:
            searcher.close()



if __name__ == "__main__":
    unittest.main()
