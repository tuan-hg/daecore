"""End-to-end serving contract for a PARTIAL / stale-schema index (canon C4).

Executes REAL retrieval (not DriftReport-field assertions) against a real
sqlite-vec index whose `chunks` table is missing a column the reader SELECTs.
The classifier degrade-serves such an index (schema_version drift or
partial-schema — never refuse), so the reader must CONTAIN the resulting
`OperationalError: no such column` into an empty degraded result plus a loud
notice rather than crashing recall. This drives the code path, not the report —
the assertion the three prior passes lacked.
"""
from __future__ import annotations

import importlib
import io
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import pytest


def _ensure_real_sqlite_vec():
    sys.modules.pop("sqlite_vec", None)
    try:
        real = importlib.import_module("sqlite_vec")
    except ImportError:
        return None
    if not hasattr(real, "serialize_float32"):
        return None
    sample = real.serialize_float32([0.5])
    if not isinstance(sample, bytes | bytearray):
        return None
    return real


sqlite_vec = _ensure_real_sqlite_vec()
if sqlite_vec is None:
    pytest.skip("sqlite_vec real C extension not available", allow_module_level=True)

from daecore import storage  # noqa: E402
from daecore.retrieval.searcher import SemanticSearcher  # noqa: E402

storage.sqlite_vec = sqlite_vec

EMBED_DIM = 768
EMBEDDER_LABEL = "BAAI/bge-base-en-v1.5"


def _unit_vec(seed: int) -> list[float]:
    raw = [((seed * (i + 1)) % 7) - 3 for i in range(EMBED_DIM)]
    norm = (sum(x * x for x in raw)) ** 0.5
    if norm == 0:
        return [1.0] + [0.0] * (EMBED_DIM - 1)
    return [x / norm for x in raw]


class PartialSchemaServingTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "index.db"

    def tearDown(self):
        self._tmp.cleanup()

    def _build_corpus(self) -> None:
        conn = storage.open_db(str(self.db_path))
        try:
            storage.init_schema(conn, embed_dim=EMBED_DIM)
            storage.set_meta(conn, "embedder_model", EMBEDDER_LABEL)
            storage.set_meta(conn, "embedder_dim", str(EMBED_DIM))
            storage.set_meta(conn, "schema_version", str(storage.SCHEMA_VERSION))
            storage.set_meta(conn, "indexed_at", str(int(time.time())))
            now = int(time.time())
            for seed in range(1, 4):
                storage.insert_chunk(
                    conn,
                    chunk={
                        "source": "test_source",
                        "source_path": f"docs/chunk_{seed}.md",
                        "section_path": f"## Chunk {seed}",
                        "content": f"chunk number {seed} content for testing recall",
                        "date": None, "type": None, "title": f"Chunk {seed}",
                    },
                    embedding=_unit_vec(seed),
                    now_epoch=now,
                )
            conn.commit()
        finally:
            conn.close()

    def _drop_column(self, column: str) -> None:
        """Make the index PARTIAL: drop a column the reader SELECTs, simulating
        an interrupted migration / older layout at the current schema_version."""
        conn = storage.open_db(str(self.db_path))
        try:
            conn.execute(f"ALTER TABLE chunks DROP COLUMN {column}")
            conn.commit()
        finally:
            conn.close()

    def _searcher(self) -> SemanticSearcher:
        return SemanticSearcher(
            str(self.db_path),
            embedder_model=EMBEDDER_LABEL,
            reranker_model="test/synthetic-reranker",
        )

    def test_healthy_index_returns_results(self):
        # Masking guard: containment must NOT silently empty a HEALTHY index —
        # only a genuine `no such column` fault degrades.
        self._build_corpus()
        s = self._searcher()
        try:
            results = s.search(_unit_vec(2), threshold=-1.0, max_results=5)
            self.assertTrue(len(results) > 0)
        finally:
            s.close()

    def test_partial_index_classified_partial_schema_not_refused(self):
        # The classifier degrade-serves (does NOT refuse) a partial current
        # layout, so the searcher OPENS rather than raising SchemaMismatchError.
        self._build_corpus()
        self._drop_column("source_path")
        s = self._searcher()
        try:
            self.assertIsNotNone(s.conn)
            self.assertEqual(s.drift_report.kind, "partial-schema")
        finally:
            s.close()

    def test_partial_index_degrades_to_empty_not_crash(self):
        # Canon C4: a column the reader SELECTs is missing (partial layout).
        # Retrieval must NOT crash with OperationalError — it degrades to an
        # empty result and says so loudly, naming the fix.
        self._build_corpus()
        self._drop_column("source_path")
        s = self._searcher()
        try:
            buf = io.StringIO()
            with redirect_stderr(buf):
                results = s.search(_unit_vec(2), threshold=-1.0, max_results=5)
            self.assertEqual(list(results), [])
            self.assertIn("refresh", buf.getvalue().lower())
        finally:
            s.close()


if __name__ == "__main__":
    unittest.main()
