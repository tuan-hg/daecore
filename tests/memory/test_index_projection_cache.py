"""Memory-embed warm cache: project_all_records reuses cached vectors and only
embeds genuine content misses (the symmetric fix to the corpus embed cache)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from daecore import storage
from daecore.memory import index_projection
from daecore.memory.coordinates import Attention
from daecore.memory.schema import MemoryRecord, MemoryTier, memory_id

_DIM = 8


def _rec(content: str) -> MemoryRecord:
    rid = memory_id(content)
    return MemoryRecord(
        id=rid,
        content=content,
        tier=MemoryTier.SHORT,
        attention=Attention.ESTABLISHED,
        content_types=["observation"],
    )


def _vec(seed: float) -> list[float]:
    return [seed] * _DIM


class ProjectAllRecordsCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self._tmp.name) / "index.db")
        self.conn = storage.open_db(self.db)
        storage.init_schema(self.conn, embed_dim=_DIM)

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def test_cached_content_is_not_re_embedded(self) -> None:
        r1, r2 = _rec("alpha note"), _rec("bravo note")
        calls = {"texts": []}

        def _embed(texts):
            calls["texts"].extend(texts)
            return [_vec(0.5) for _ in texts]

        # r1 cached, r2 a miss → only r2 reaches the embedder.
        n = index_projection.project_all_records(
            self.conn, [r1, r2], _embed,
            embedding_cache={"alpha note": _vec(0.1)},
        )
        self.conn.commit()
        self.assertEqual(n, 2)
        self.assertEqual(calls["texts"], ["bravo note"], "only the miss is embedded")

    def test_all_cached_never_calls_embedder(self) -> None:
        r1, r2 = _rec("alpha note"), _rec("bravo note")
        calls = {"n": 0}

        def _embed(texts):
            calls["n"] += 1
            return [_vec(0.5) for _ in texts]

        n = index_projection.project_all_records(
            self.conn, [r1, r2], _embed,
            embedding_cache={"alpha note": _vec(0.1), "bravo note": _vec(0.2)},
        )
        self.conn.commit()
        self.assertEqual(n, 2)
        self.assertEqual(calls["n"], 0, "fully-cached projection must not call the embedder")

    def test_cached_vector_is_the_one_persisted(self) -> None:
        r1 = _rec("alpha note")
        index_projection.project_all_records(
            self.conn, [r1], lambda t: [_vec(0.9) for _ in t],
            embedding_cache={"alpha note": _vec(0.1)},
        )
        self.conn.commit()
        row = self.conn.execute(
            "SELECT vec_chunks.embedding FROM chunks "
            "JOIN vec_chunks ON chunks.rowid = vec_chunks.rowid "
            "WHERE chunks.id = ?", (storage.memory_chunk_id(r1.id),),
        ).fetchone()
        got = np.frombuffer(row["embedding"], dtype=np.float32).tolist()
        # float32 round-trip: compare approximately. The cached 0.1 — not the
        # fresh-embed 0.9 — must be what landed.
        self.assertAlmostEqual(got[0], 0.1, places=5)
        self.assertNotAlmostEqual(got[0], 0.9, places=5)

    def test_embed_miss_is_packed_without_materializing_a_python_float_list(self) -> None:
        class _NoListArray(np.ndarray):
            def tolist(self):  # pragma: no cover - failure sentinel
                raise AssertionError("embedding must remain packed")

        vector = np.asarray(_vec(0.4), dtype=np.float32).view(_NoListArray)
        record = _rec("packed miss")

        index_projection.project_all_records(
            self.conn,
            [record],
            lambda _texts: [vector],
        )
        self.conn.commit()

        row = self.conn.execute(
            "SELECT vec_chunks.embedding FROM chunks "
            "JOIN vec_chunks ON chunks.rowid = vec_chunks.rowid "
            "WHERE chunks.id = ?",
            (storage.memory_chunk_id(record.id),),
        ).fetchone()
        self.assertEqual(bytes(row["embedding"]), storage.pack_float32(vector))

    def test_stranded_recovery_preserves_include_dormant(self) -> None:
        """The live-store recovery scan must keep the caller's attention scope."""

        class _LaggingSearcher:
            def _rowids_for_memory(
                self,
                *,
                include_candidates=True,
                include_dormant=False,
            ):
                self.include_candidates = include_candidates
                self.include_dormant = include_dormant
                return {1}

            def hybrid_search(self, *_args, **_kwargs):
                return [{"memory_id": "mem_missing", "score": 0.9}]

        searcher = _LaggingSearcher()
        store = SimpleNamespace(get=lambda _record_id: None)
        with patch(
            "daecore.memory.search.search_memory",
            return_value=[],
        ) as fallback:
            hits = index_projection.hybrid_memory_hits(
                searcher,
                store,
                "dormant recovery",
                None,
                limit=2,
                include_candidates=False,
                include_dormant=True,
            )

        self.assertEqual(hits, [])
        self.assertFalse(searcher.include_candidates)
        self.assertTrue(searcher.include_dormant)
        fallback.assert_called_once_with(
            store,
            "dormant recovery",
            limit=None,
            include_dormant=True,
        )

    def test_memory_rowids_apply_candidate_and_dormant_posture_before_search(self) -> None:
        from daecore.retrieval.searcher import SemanticSearcher

        records = []
        for attention in (
            Attention.CANDIDATE,
            Attention.ESTABLISHED,
            Attention.DORMANT,
        ):
            records.append(
                MemoryRecord(
                    id=memory_id(f"{attention.value} projected memory"),
                    content=f"{attention.value} projected memory",
                    tier=MemoryTier.SHORT,
                    attention=attention,
                    content_types=["observation"],
                )
            )
        index_projection.project_all_records(
            self.conn,
            records,
            lambda texts: [_vec(0.5) for _ in texts],
        )
        self.conn.commit()
        searcher = SemanticSearcher.__new__(SemanticSearcher)
        searcher.conn = self.conn
        searcher._facet_rowids_cache = {}

        self.assertEqual(len(searcher._rowids_for_memory()), 2)
        self.assertEqual(
            len(searcher._rowids_for_memory(include_candidates=False)),
            1,
        )
        self.assertEqual(
            len(
                searcher._rowids_for_memory(
                    include_candidates=False,
                    include_dormant=True,
                )
            ),
            2,
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
