"""Encrypted-index recall must survive the fts5vocab preflight (regression).

sqlcipher3's exception hierarchy does NOT subclass stdlib ``sqlite3.Error``, so
the searcher's vocab-preflight fail-open (``except sqlite3.Error``) silently
stopped catching ``no such table: chunks_fts_vocab`` once the index became
encrypted -- taking down every recall/brief/search. These drive the REAL
sqlcipher open path (``storage.open_db`` -> sqlcipher3), not stdlib ``sqlite3``,
so they reproduce the outage the plaintext tests could not.
"""
from __future__ import annotations

import importlib
import sqlite3
import sys
import tempfile
import time
import unittest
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

try:
    import sqlcipher3 as _sqlcipher
except ImportError:
    _sqlcipher = None
if _sqlcipher is None:
    pytest.skip("sqlcipher3 not available", allow_module_level=True)

from daecore import storage  # noqa: E402
from daecore.retrieval.searcher import SemanticSearcher  # noqa: E402
from daecore.storage import index_key as _index_key  # noqa: E402

storage.sqlite_vec = sqlite_vec

EMBED_DIM = 768
EMBEDDER_LABEL = "BAAI/bge-base-en-v1.5"
TEST_KEY = b"\x11" * 32


def _unit_vec(seed: int) -> list[float]:
    raw = [((seed * (i + 1)) % 7) - 3 for i in range(EMBED_DIM)]
    norm = (sum(x * x for x in raw)) ** 0.5
    if norm == 0:
        return [1.0] + [0.0] * (EMBED_DIM - 1)
    return [x / norm for x in raw]


class EncryptedVocabPreflightTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "index.db"
        # Route the searcher's own key resolution to the test key so it reopens
        # the SAME encrypted index through the production sqlcipher path.
        self._orig_key_for_open = _index_key.key_for_open
        _index_key.key_for_open = lambda **kw: TEST_KEY

    def tearDown(self):
        _index_key.key_for_open = self._orig_key_for_open
        self._tmp.cleanup()

    def _build_encrypted_corpus(self) -> None:
        from tests._helpers.chunk_geometry import (
            character_geometry,
            stamp_geometry_meta,
        )

        conn = storage.open_db(str(self.db_path), encryption_key=TEST_KEY)
        try:
            storage.init_schema(conn, embed_dim=EMBED_DIM)
            storage.set_meta(conn, "embedder_model", EMBEDDER_LABEL)
            storage.set_meta(conn, "embedder_dim", str(EMBED_DIM))
            storage.set_meta(conn, "schema_version", str(storage.SCHEMA_VERSION))
            storage.set_meta(conn, "indexed_at", str(int(time.time())))
            stamp_geometry_meta(conn, character_geometry())
            now = int(time.time())
            from tests._helpers.chunks import make_chunk, project_chunks

            # Projection stamps one source path at a time.
            chunks = [
                project_chunks([
                    make_chunk(
                        f"chunk number {seed} content for testing recall",
                        source="test_source",
                        source_path=f"docs/chunk_{seed}.md",
                        section_path=f"## Chunk {seed}",
                        type=None,
                        title=f"Chunk {seed}",
                    )
                ], source_name="test_source")[0]
                for seed in range(1, 4)
            ]
            for seed, chunk in zip(range(1, 4), chunks, strict=True):
                storage.insert_chunk(
                    conn,
                    chunk=chunk,
                    embedding=_unit_vec(seed),
                    now_epoch=now,
                )
            conn.commit()
        finally:
            conn.close()

    def _drop_vocab(self) -> None:
        conn = storage.open_db(str(self.db_path), encryption_key=TEST_KEY)
        try:
            conn.execute("DROP TABLE chunks_fts_vocab")
            conn.commit()
        finally:
            conn.close()

    def _searcher(self) -> SemanticSearcher:
        return SemanticSearcher(
            str(self.db_path),
            embedder_model=EMBEDDER_LABEL,
            reranker_model="test/synthetic-reranker",
        )

    def test_sqlcipher_operationalerror_is_not_a_stdlib_sqlite3_error(self):
        # The SQLCipher error boundary cannot rely on stdlib sqlite3.Error.
        self.assertFalse(issubclass(_sqlcipher.OperationalError, sqlite3.Error))
        self.assertFalse(issubclass(_sqlcipher.Error, sqlite3.Error))

    def test_fresh_encrypted_build_has_populated_vocab(self):
        # Wiring: init_schema now builds chunks_fts_vocab, so the lexical-lane
        # preflight optimization is actually live on a fresh encrypted index.
        self._build_encrypted_corpus()
        s = self._searcher()
        try:
            self.assertIsNotNone(s.conn)
            present = {
                r[0]
                for r in s.conn.execute(
                    "SELECT name FROM sqlite_master WHERE name = 'chunks_fts_vocab'"
                ).fetchall()
            }
            self.assertIn("chunks_fts_vocab", present)
            self.assertIn("chunk", s._vocab)  # indexed content term surfaces
        finally:
            s.close()

    def test_encrypted_recall_fails_open_when_vocab_table_missing(self):
        # Regression: an index built before the vocab wiring (or mid-rebuild)
        # lacks chunks_fts_vocab. On an encrypted (sqlcipher) connection the
        # "no such table" error must fail OPEN, not escape and kill recall.
        # With the pre-fix `except sqlite3.Error`, accessing s._vocab RAISES a
        # sqlcipher3.OperationalError here instead of returning an empty set.
        self._build_encrypted_corpus()
        self._drop_vocab()
        s = self._searcher()
        try:
            self.assertEqual(s._vocab, set())  # fail-open, no raise
            # And the preflight stays inert (both lanes run) rather than crashing.
            self.assertFalse(s._query_definitely_misses("chunk"))
        finally:
            s.close()


if __name__ == "__main__":
    unittest.main()
