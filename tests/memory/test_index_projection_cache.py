"""Memory-embed warm cache: project_all_records reuses cached vectors and only
embeds genuine content misses (the symmetric fix to the corpus embed cache)."""
from __future__ import annotations

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import numpy as np

from daecore import storage
from daecore.memory import TierMode, index_projection
from daecore.memory.coordinates import Attention
from daecore.memory.schema import MemoryRecord, memory_id
from daecore.retrieval.selection import ChunkSelection
from daecore.time_utils import utc_now as _utc_now
from tests._helpers.evidence_ids import mem_ref

_DIM = 8


def _rec(content: str) -> MemoryRecord:
    rid = memory_id(content)
    return MemoryRecord(
        id=mem_ref(rid),
        content=content,
        tier_mode=TierMode.AUTO,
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
        from daecore.storage.vector_encoding import pack_embedding, unpack_embedding

        r1 = _rec("alpha note")
        cached = np.zeros(_DIM, dtype=np.float32)
        cached[1], cached[7] = 0.1, -0.05
        index_projection.project_all_records(
            self.conn, [r1], lambda t: [_vec(0.9) for _ in t],
            embedding_cache={"alpha note": cached},
        )
        self.conn.commit()
        row = self.conn.execute(
            "SELECT chunk_vectors.embedding_ref FROM chunks "
            "JOIN chunk_vectors ON chunks.rowid = chunk_vectors.rowid "
            "WHERE chunks.id = ?", (storage.memory_chunk_id(r1.id),),
        ).fetchone()
        self.assertEqual(self.conn.payloads.read([row['embedding_ref']])[0], pack_embedding(cached))
        decoded = unpack_embedding(self.conn.payloads.read([row['embedding_ref']])[0])
        assert np.flatnonzero(decoded).tolist() == [1, 7]
        np.testing.assert_allclose(decoded[[1, 7]], cached[[1, 7]], atol=0.1 / 127)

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
            "SELECT chunk_vectors.embedding_ref FROM chunks "
            "JOIN chunk_vectors ON chunks.rowid = chunk_vectors.rowid "
            "WHERE chunks.id = ?",
            (storage.memory_chunk_id(record.id),),
        ).fetchone()
        self.assertEqual(self.conn.payloads.read([row["embedding_ref"]])[0], storage.pack_embedding(vector))


    def test_every_current_projected_row_is_index_eligible(self) -> None:
        """Membership is structural: dormancy never narrows the prefilter.

        A dormant revision that vanished from the index would make "outside
        the working set" mean "not searchable", which is exactly the
        conflation the two-state lifecycle removes.
        """
        from daecore.retrieval.searcher import SemanticSearcher

        now = _utc_now()
        records = [
            MemoryRecord(
                id=memory_id("an active projected memory"),
                content="an active projected memory",
                tier_mode=TierMode.AUTO,
                content_types=["observation"],
                dormant_at=now + timedelta(days=30),
            ),
            MemoryRecord(
                id=memory_id("a dormant projected memory"),
                content="a dormant projected memory",
                tier_mode=TierMode.AUTO,
                content_types=["observation"],
                dormant_at=now - timedelta(days=1),
            ),
        ]
        self.assertEqual(
            [record.attention_state(now) for record in records],
            [Attention.ACTIVE, Attention.DORMANT],
        )
        index_projection.project_all_records(
            self.conn,
            records,
            lambda texts: [_vec(0.5) for _ in texts],
        )
        self.conn.commit()
        searcher = SemanticSearcher.__new__(SemanticSearcher)
        searcher.conn = self.conn

        self.assertEqual(ChunkSelection.memory().count(searcher.conn), 2)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
