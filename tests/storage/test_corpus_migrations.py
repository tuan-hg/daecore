"""In-place corpus-schema migration (storage.corpus_migrations).

The live index rebuilds to 13.1 on the running upgrade, so only a synthetic v13
index ever exercises the 13 -> 13.1 path. These tests stand that fixture up and
assert both the write side (column / value / index / version) AND the read side
(the real recall scoping predicate returns the migrated rows) — an ALTER that
runs but produces an unqueryable corpus would pass a write-only test and break
silently on the next decimal bump.
"""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from daecore import storage
from daecore.storage.corpus_migrations import (
    CorpusMigration,
    NoMigrationPathError,
    migrate_corpus_schema,
)
from daecore.storage.migrations import MigrationError


def _build_v13_index(path: Path):
    """A minimal but faithful v13 index: chunks carries `project_id`, the
    `idx_chunks_project_id` partial index exists, schema_version='13', and
    vec_chunks holds embeddings keyed by chunk rowid."""
    conn = storage.open_db(path)
    conn.executescript(
        """
        CREATE TABLE chunks (
            id          TEXT PRIMARY KEY,
            source      TEXT NOT NULL,
            content     TEXT NOT NULL,
            project_id  TEXT,
            created_at  INTEGER NOT NULL,
            updated_at  INTEGER NOT NULL
        );
        CREATE INDEX idx_chunks_project_id ON chunks(project_id)
            WHERE project_id IS NOT NULL;
        """
    )
    conn.execute(
        "CREATE VIRTUAL TABLE vec_chunks USING vec0("
        "embedding float[4] distance_metric=cosine)"
    )
    # One workspace-scoped row (proj- value) and one workspace-agnostic row
    # (NULL — legacy/single-repo corpus or a memory projection).
    conn.execute(
        "INSERT INTO chunks(id, source, content, project_id, created_at, updated_at) "
        "VALUES ('c1','docs','alpha','proj-aaa111',0,0)"
    )
    conn.execute(
        "INSERT INTO chunks(id, source, content, project_id, created_at, updated_at) "
        "VALUES ('c2','docs','beta',NULL,0,0)"
    )
    r1 = conn.execute("SELECT rowid FROM chunks WHERE id='c1'").fetchone()["rowid"]
    r2 = conn.execute("SELECT rowid FROM chunks WHERE id='c2'").fetchone()["rowid"]
    conn.execute("INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
                 (r1, "[0.1, 0.2, 0.3, 0.4]"))
    conn.execute("INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
                 (r2, "[0.5, 0.6, 0.7, 0.8]"))
    storage.set_meta(conn, "schema_version", "13")
    conn.commit()
    return conn, r1, r2


class CorpusMigration13To131Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = Path(self.tmp) / "index.db"
        self.conn, self.r1, self.r2 = _build_v13_index(self.path)

    def tearDown(self):
        self.conn.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_renames_column_swaps_values_index_and_version(self):
        applied = migrate_corpus_schema(self.conn, target="13.1")
        self.assertEqual([m.to_version for m in applied], ["13.1"])

        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(chunks)")}
        self.assertIn("workspace_id", cols)
        self.assertNotIn("project_id", cols)

        # proj-<b32> -> ws-<b32> is a pure prefix swap (identical hash material);
        # NULL stays NULL.
        v1 = self.conn.execute("SELECT workspace_id FROM chunks WHERE id='c1'").fetchone()["workspace_id"]
        v2 = self.conn.execute("SELECT workspace_id FROM chunks WHERE id='c2'").fetchone()["workspace_id"]
        self.assertEqual(v1, "ws-aaa111")
        self.assertIsNone(v2)

        idx = {r[0] for r in self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='chunks'")}
        self.assertIn("idx_chunks_workspace_id", idx)
        self.assertNotIn("idx_chunks_project_id", idx)

        self.assertEqual(storage.get_meta(self.conn, "schema_version"), "13.1")

        # The whole point: embeddings are untouched (no re-embed).
        n = self.conn.execute("SELECT count(*) AS n FROM vec_chunks").fetchone()["n"]
        self.assertEqual(n, 2)

    def test_read_side_scoping_returns_migrated_rows(self):
        # Exercise the REAL recall scoping predicate against the migrated index,
        # not just the ALTER — a write-only assertion is the tautology the gate
        # forbids.
        migrate_corpus_schema(self.conn, target="13.1")
        from daecore.retrieval.searcher import SemanticSearcher

        stub = SimpleNamespace(conn=self.conn, _workspace_rowids_cache={})
        scoped = SemanticSearcher._rowids_for_workspace(stub, ["ws-aaa111"])
        # the scoped corpus row AND the NULL workspace-agnostic row are visible
        self.assertIn(self.r1, scoped)
        self.assertIn(self.r2, scoped)

        other = SemanticSearcher._rowids_for_workspace(
            SimpleNamespace(conn=self.conn, _workspace_rowids_cache={}), ["ws-zzz999"])
        # a different workspace sees only the NULL row, never c1's migrated value
        self.assertNotIn(self.r1, other)
        self.assertIn(self.r2, other)

    def test_idempotent_when_already_current(self):
        migrate_corpus_schema(self.conn, target="13.1")
        self.assertEqual(migrate_corpus_schema(self.conn, target="13.1"), [])

    def test_no_path_raises_rather_than_silently_rebuilding(self):
        # An integer/structural bump has no in-place path: fail loud so the
        # caller rebuilds, never silently treat "can't migrate" as "migrated".
        with self.assertRaises(NoMigrationPathError):
            migrate_corpus_schema(self.conn, target="14")
        # registry untouched: still v13
        self.assertEqual(storage.get_meta(self.conn, "schema_version"), "13")

    def test_v12_adds_nullable_workspace_column_without_reembed(self):
        # A v12 index predates the scope column entirely: 12 -> 13.1 is a pure
        # nullable ADD COLUMN, so embeddings are preserved and recall still works
        # (every row scoped NULL = workspace-agnostic, correct for single-repo).
        tmp2 = tempfile.mkdtemp()
        try:
            path = Path(tmp2) / "v12.db"
            conn = storage.open_db(path)
            conn.executescript(
                "CREATE TABLE chunks (id TEXT PRIMARY KEY, source TEXT NOT NULL, "
                "content TEXT NOT NULL, created_at INTEGER NOT NULL, "
                "updated_at INTEGER NOT NULL);"
            )
            conn.execute(
                "CREATE VIRTUAL TABLE vec_chunks USING vec0("
                "embedding float[4] distance_metric=cosine)"
            )
            conn.execute("INSERT INTO chunks(id, source, content, created_at, updated_at) "
                         "VALUES ('c1','docs','alpha',0,0)")
            r1 = conn.execute("SELECT rowid FROM chunks WHERE id='c1'").fetchone()["rowid"]
            conn.execute("INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)",
                         (r1, "[0.1, 0.2, 0.3, 0.4]"))
            storage.set_meta(conn, "schema_version", "12")
            conn.commit()

            applied = migrate_corpus_schema(conn, target="13.1")
            self.assertEqual([m.to_version for m in applied], ["13.1"])
            cols = {r[1] for r in conn.execute("PRAGMA table_info(chunks)")}
            self.assertIn("workspace_id", cols)
            self.assertIsNone(
                conn.execute("SELECT workspace_id FROM chunks WHERE id='c1'").fetchone()["workspace_id"])
            self.assertEqual(storage.get_meta(conn, "schema_version"), "13.1")
            # embeddings preserved
            self.assertEqual(conn.execute("SELECT count(*) AS n FROM vec_chunks").fetchone()["n"], 1)
            # read-side: the NULL-scoped row is visible under any workspace filter
            from daecore.retrieval.searcher import SemanticSearcher
            scoped = SemanticSearcher._rowids_for_workspace(
                SimpleNamespace(conn=conn, _workspace_rowids_cache={}), ["ws-anything"])
            self.assertIn(r1, scoped)
            conn.close()
        finally:
            shutil.rmtree(tmp2, ignore_errors=True)

    def test_failed_statement_rolls_back_and_keeps_version(self):
        bad = [CorpusMigration(
            "13", "13.1",
            [
                "ALTER TABLE chunks RENAME COLUMN project_id TO workspace_id",
                "UPDATE chunks SET nonexistent_column = 1",  # fails mid-step
            ],
            "deliberately broken",
        )]
        with self.assertRaises(MigrationError):
            migrate_corpus_schema(self.conn, target="13.1", migrations=bad)
        # transactional: the rename is rolled back and the version is unchanged
        self.assertEqual(storage.get_meta(self.conn, "schema_version"), "13")
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(chunks)")}
        self.assertIn("project_id", cols)
        self.assertNotIn("workspace_id", cols)


if __name__ == "__main__":
    unittest.main()
