"""Retrieval with no query vector must degrade to BM25, not raise.

When the embedder cannot be loaded there is no query embedding, but the
lexical lane is untouched and the index is intact. Both retrieval entry points
must serve BM25-only results: `hybrid_search` (corpus-only recall) and
`fused_channel_search` — the DEFAULT path, since facet recall federates memory
unless the caller opts out.

Drives a real on-disk index through `storage`, so the None embedding travels
the production candidate-generation code rather than a stub of it.
"""
from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import storage  # noqa: E402
from daecore.retrieval.channel_fusion import RerankChannel  # noqa: E402
from daecore.retrieval.searcher import SemanticSearcher  # noqa: E402
from tests._helpers.chunk_geometry import character_geometry, stamp_geometry_meta  # noqa: E402

EMBED_DIM = 768
EMBEDDER_LABEL = "BAAI/bge-base-en-v1.5"


def _unit_vec(seed: int) -> list[float]:
    raw = [((seed * (i + 1)) % 7) - 3 for i in range(EMBED_DIM)]
    norm = sum(x * x for x in raw) ** 0.5
    if norm == 0:
        return [1.0] + [0.0] * (EMBED_DIM - 1)
    return [x / norm for x in raw]


class LexicalOnlyLaneTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = Path(self._tmp.name) / "index.db"
        self._build_corpus()
        self.searcher = SemanticSearcher(
            str(self.db_path),
            embedder_model=EMBEDDER_LABEL,
            reranker_model="test/synthetic-reranker",
        )
        # LIFO: the searcher's connection must close before the directory goes.
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(self.searcher.close)

    def _build_corpus(self) -> None:
        from tests._helpers.chunks import make_chunk, project_chunks

        conn = storage.open_db(str(self.db_path))
        try:
            storage.init_schema(conn, embed_dim=EMBED_DIM)
            storage.set_meta(conn, "embedder_model", EMBEDDER_LABEL)
            storage.set_meta(conn, "embedder_dim", str(EMBED_DIM))
            storage.set_meta(conn, "schema_version", str(storage.SCHEMA_VERSION))
            storage.set_meta(conn, "indexed_at", str(int(time.time())))
            stamp_geometry_meta(conn, character_geometry())
            now = int(time.time())
            for seed in range(1, 4):
                chunk = project_chunks([
                    make_chunk(
                        f"deployment rollback runbook number {seed}",
                        source="test_source",
                        source_path=f"docs/runbook_{seed}.md",
                        section_path=f"## Runbook {seed}",
                        type=None,
                        title=f"Runbook {seed}",
                    )
                ], source_name="test_source")[0]
                storage.insert_chunk(
                    conn, chunk=chunk, embedding=_unit_vec(seed), now_epoch=now,
                )
            conn.commit()
        finally:
            conn.close()

    def test_dense_lane_skips_a_missing_query_vector(self):
        # The vector lane cannot run without a vector; it must return nothing
        # rather than fail on serializing None.
        self.assertEqual(self.searcher._dense_retrieve(None, top_n=10), [])

    def test_hybrid_search_serves_bm25_without_an_embedding(self):
        with_dense = self.searcher.hybrid_search(
            "rollback runbook", _unit_vec(1), top_k=5, top_n=20,
            dense_threshold=0.20,
        )
        self.assertTrue(with_dense, "sanity: the corpus answers with an embedding")
        lexical_only = self.searcher.hybrid_search(
            "rollback runbook", None, top_k=5, top_n=20, dense_threshold=0.20,
        )
        self.assertTrue(
            lexical_only,
            "a vocabulary-matching query must still answer from BM25 alone",
        )

    def test_fused_channel_search_serves_bm25_without_an_embedding(self):
        # The default facet recall federates memory, so this — not
        # hybrid_search — is the path an ordinary recall takes.
        corpus_rowids = self.searcher._rowids_for_facets(None, corpus_state='live')
        self.assertTrue(corpus_rowids, "sanity: the corpus has live rows")
        ranked = self.searcher.fused_channel_search(
            "rollback runbook",
            None,
            channels=[
                RerankChannel(
                    name='corpus',
                    rowids=corpus_rowids,
                    top_k=5,
                    dense_threshold=0.20,
                ),
            ],
            budget=5,
            top_n=20,
        )
        self.assertTrue(
            ranked.get('corpus'),
            "the fused pass must deliver BM25 rows when dense is unavailable",
        )

    def test_dense_threshold_does_not_cut_rows_that_have_no_dense_score(self):
        # A BM25-only row carries no cosine. Treating a missing score as zero
        # would let the dense floor silently empty every degraded recall.
        results = self.searcher.hybrid_search(
            "rollback runbook", None, top_k=5, top_n=20, dense_threshold=0.99,
        )
        self.assertTrue(results, "a missing cosine is not a failing cosine")

    def test_pre_geometry_generation_refuses_to_serve(self):
        # Only the current schema serves. A pre-geometry generation (schema 14)
        # gets no read lane: the searcher must refuse loudly with the
        # `refresh --all` recovery, never degrade onto an unverified layout.
        self.searcher.close()
        conn = storage.open_db(str(self.db_path))
        try:
            storage.set_meta(conn, "schema_version", "14")
            conn.commit()
        finally:
            conn.close()

        with self.assertRaises(storage.SchemaMismatchError) as ctx:
            SemanticSearcher(
                str(self.db_path),
                embedder_model=EMBEDDER_LABEL,
                reranker_model="test/synthetic-reranker",
                announce_drift=False,
            ).close()
        self.assertIn("refresh --all", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
