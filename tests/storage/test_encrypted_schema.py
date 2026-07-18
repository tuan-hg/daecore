"""Tests for encrypted_schema.init_encrypted_schema."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class EncryptedSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        import shutil
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _open(self) -> tuple:
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_schema import init_encrypted_schema
        key = b'k' * 32
        conn = open_encrypted_db(self._tmp / 's.enc', key)
        init_encrypted_schema(conn)
        return conn

    def test_init_encrypted_schema_idempotent(self) -> None:
        from daecore.storage.encrypted_schema import init_encrypted_schema
        conn = self._open()
        try:
            # Second call must NOT raise — every CREATE is IF NOT EXISTS,
            # and the schema_version meta uses INSERT OR IGNORE.
            init_encrypted_schema(conn)
            init_encrypted_schema(conn)
            # All tables still present + readable.
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            for expected in {
                'records',
                'events',
                'edges',
                'memory_source_bindings',
                'conversations',
                'archon_per_project',
                'daecore_meta',
            }:
                self.assertIn(expected, tables, f'missing table {expected}')
        finally:
            conn.close()

    def test_records_table_columns_match_schema_v2(self) -> None:
        conn = self._open()
        try:
            cols = {
                row[1]
                for row in conn.execute(
                    'PRAGMA table_info(records)'
                ).fetchall()
            }
            # Multi-axis schema-v2 coordinates per memory/schema.py
            required = {
                'id',
                'content',
                'tier',
                'state',
                'content_type',
                'epistemic_class',
                'lifecycle_state',
                'validation_status',
                'action_vector',
                'memory_kind',
                'zone',
                'valid_at',
                'invalid_at',
                'observed_at',
                'superseded_at',
                'schema_version',
                'payload',
            }
            missing = required - cols
            self.assertFalse(missing, f'records table missing columns {missing}')
        finally:
            conn.close()

    def test_schema_version_metadata_written(self) -> None:
        from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION
        conn = self._open()
        try:
            row = conn.execute(
                "SELECT value FROM daecore_meta WHERE key='encrypted_schema_version'"
            ).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row[0], str(ENCRYPTED_SCHEMA_VERSION))
        finally:
            conn.close()

    def test_indexes_created(self) -> None:
        conn = self._open()
        try:
            indexes = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index'"
                ).fetchall()
            }
            # Spot-check the explicit indexes the engine + forget query.
            self.assertIn('idx_records_lifecycle_state', indexes)
            self.assertIn('idx_events_record_id', indexes)
            self.assertIn('idx_events_created_at', indexes)
            self.assertIn('idx_edges_source_id', indexes)
        finally:
            conn.close()


    def test_schema_version_not_downgraded_on_reinit(self) -> None:
        """INSERT OR IGNORE must preserve a higher on-disk version stamp.

        Simulate a store written by a newer runtime: manually set the meta
        row to a higher version number, then call init_encrypted_schema()
        again. The row must retain the manually-set higher value — it must
        NOT be overwritten by the running ENCRYPTED_SCHEMA_VERSION.
        """
        from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION, init_encrypted_schema
        conn = self._open()
        try:
            future_version = ENCRYPTED_SCHEMA_VERSION + 1
            conn.execute(
                "UPDATE daecore_meta SET value = ? WHERE key = 'encrypted_schema_version'",
                (str(future_version),),
            )
            conn.commit()
            # Re-run schema init — must not downgrade.
            init_encrypted_schema(conn)
            row = conn.execute(
                "SELECT value FROM daecore_meta WHERE key='encrypted_schema_version'"
            ).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(
                row[0],
                str(future_version),
                'INSERT OR IGNORE must preserve the higher on-disk version; '
                'downgrade detected',
            )
        finally:
            conn.close()


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
