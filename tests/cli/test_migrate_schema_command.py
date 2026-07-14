"""`daecore migrate-schema` verb — exit-code contract the updater depends on."""
from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from daecore import storage
from daecore.cli import schema_commands as sc


def _build_index(path: Path, version: str) -> None:
    conn = storage.open_db(path)
    conn.executescript(
        "CREATE TABLE chunks (id TEXT PRIMARY KEY, source TEXT NOT NULL, "
        "content TEXT NOT NULL, project_id TEXT, created_at INTEGER NOT NULL, "
        "updated_at INTEGER NOT NULL);"
        "CREATE INDEX idx_chunks_project_id ON chunks(project_id) "
        "WHERE project_id IS NOT NULL;"
    )
    conn.execute(
        "INSERT INTO chunks(id, source, content, project_id, created_at, updated_at) "
        "VALUES ('c1','docs','alpha','proj-xyz',0,0)"
    )
    storage.set_meta(conn, "schema_version", version)
    conn.commit()
    conn.close()


class MigrateSchemaVerbTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = Path(self.tmp) / "index.db"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self):
        with mock.patch.object(
            sc, "_load_config",
            return_value=SimpleNamespace(index_path=str(self.path)),
        ):
            return sc.cmd_migrate_schema(Namespace(config=None))

    def test_contract_needs_rebuild_is_three(self):
        # The updater (update_commands + the handoff string) hardcodes 3; keep
        # it distinct from argparse's usage exit (2).
        self.assertEqual(sc.NEEDS_REBUILD, 3)
        self.assertNotEqual(sc.NEEDS_REBUILD, 2)

    def test_no_index_needs_build(self):
        # A missing index must signal needs-build (3), not "current" (0) —
        # otherwise `daecore update` skips refresh and leaves no searchable index.
        self.assertEqual(self._run(), sc.NEEDS_REBUILD)

    def test_v13_index_migrates_in_place(self):
        _build_index(self.path, "13")
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(self._run(), 0)
        rendered = out.getvalue()
        self.assertEqual(rendered.count("lifecycle: daecore migrate-schema"), 1)
        self.assertEqual(rendered.count("  Success! --"), 1)
        conn = storage.open_db(self.path)
        try:
            self.assertEqual(
                storage.get_meta(conn, "schema_version"), str(storage.SCHEMA_VERSION))
            cols = {r[1] for r in conn.execute("PRAGMA table_info(chunks)")}
            self.assertIn("workspace_id", cols)
        finally:
            conn.close()

    def test_already_current_is_zero(self):
        _build_index(self.path, str(storage.SCHEMA_VERSION))
        self.assertEqual(self._run(), 0)

    def test_no_in_place_path_returns_needs_rebuild(self):
        _build_index(self.path, "11")  # no registered 11 -> current path
        self.assertEqual(self._run(), sc.NEEDS_REBUILD)


if __name__ == "__main__":
    unittest.main()
