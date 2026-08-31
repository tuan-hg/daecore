"""Contract + property tests for the storage module.

Defect class 2 — IDEMPOTENT OPEN (property):
  Opening an existing DB twice is a no-op — no duplicate schema, no
  version bump, no error.

Defect class 3 — SCHEMA VERSION CONTRACT (contract):
  The SCHEMA_VERSION constant is an integer that identifies the current
  schema shape; verify_schema raises SchemaMismatchError when the stored
  version does not match.

Defect class 4 — ROW-SHAPE PARITY (contract):
  The row dict shape returned by MetaStore read methods matches the key
  set consumers index.  Keys are enumerated from the producer and
  asserted to be exactly the documented set — replacing the call with
  ``return []`` would fail every assertion.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


# ---------------------------------------------------------------------------
# Stub sqlite_vec so open_db() works without the C extension installed
# ---------------------------------------------------------------------------

def _stub_sqlite_vec() -> None:
    if 'sqlite_vec' not in sys.modules:
        mod = types.ModuleType('sqlite_vec')
        mod.load = lambda _conn: None
        mod.serialize_float32 = lambda values: values
        sys.modules['sqlite_vec'] = mod


_stub_sqlite_vec()


# ---------------------------------------------------------------------------
# Defect class 2 — IDEMPOTENT OPEN (property)
# ---------------------------------------------------------------------------

@pytest.mark.property
class IdempotentOpenTests(unittest.TestCase):
    """Opening the same database twice and reinitializing it are no-ops."""

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-idempotent-'))

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_open_db_twice_no_error(self) -> None:
        """open_db on an existing file succeeds without error on second open."""
        from daecore import storage
        from tests._helpers.crypto import TEST_KEY

        db = self._tmp / 'twice.db'
        conn1 = storage.open_db(db, encryption_key=TEST_KEY)
        try:
            conn1.execute('CREATE TABLE IF NOT EXISTS t (x INTEGER)')
            conn1.commit()
        finally:
            conn1.close()

        conn2 = storage.open_db(db, encryption_key=TEST_KEY)
        try:
            # File-level schema is intact — table created in first open survives.
            rows = conn2.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='t'"
            ).fetchall()
            self.assertTrue(rows, 'table created in first open must persist')
        finally:
            conn2.close()

    def test_open_db_preserves_sqlite_in_memory_target(self) -> None:
        """The SQLite memory sentinel never enters file-generation routing."""
        from daecore import storage
        from tests._helpers.crypto import TEST_KEY

        conn = storage.open_db(':memory:', encryption_key=TEST_KEY)
        try:
            database = conn.execute('PRAGMA database_list').fetchone()
            self.assertEqual(database[2], '')
        finally:
            conn.close()

    def test_init_schema_twice_no_duplicate_tables(self) -> None:
        """init_schema called twice must not duplicate any table or raise."""
        from daecore import storage
        from tests._helpers.crypto import TEST_KEY

        db = self._tmp / 'schema2x.db'
        conn = storage.open_db(db, encryption_key=TEST_KEY)
        try:
            storage.init_schema(conn)
            # Count tables before second call.
            tables_before = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            storage.init_schema(conn)
            tables_after = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            self.assertEqual(tables_before, tables_after, 'init_schema must not add tables on re-run')
        finally:
            conn.close()

    def test_schema_version_meta_stable_after_second_init(self) -> None:
        """schema_version meta written by init_schema reads back SCHEMA_VERSION after second call."""
        from daecore import storage
        from tests._helpers.crypto import TEST_KEY

        db = self._tmp / 'ver_stable.db'
        conn = storage.open_db(db, encryption_key=TEST_KEY)
        try:
            storage.init_schema(conn)
            storage.init_schema(conn)
            stored = storage.get_meta(conn, 'schema_version')
            self.assertEqual(stored, str(storage.SCHEMA_VERSION))
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Defect class 3 — SCHEMA VERSION CONTRACT (contract)
# ---------------------------------------------------------------------------

@pytest.mark.contract
class SchemaVersionContractTests(unittest.TestCase):
    """SCHEMA_VERSION constant and verify_schema/SchemaMismatchError contract."""

    def test_schema_version_is_positive_number(self) -> None:
        """SCHEMA_VERSION must be a positive number (not None, str, or 0).

        Schema versions are opaque positive integer equality tokens.
        """
        from daecore import storage

        self.assertIsInstance(storage.SCHEMA_VERSION, int)
        self.assertGreater(storage.SCHEMA_VERSION, 0)

    def test_verify_schema_raises_on_version_below_current(self) -> None:
        """A DB stamped with SCHEMA_VERSION - 1 must raise SchemaMismatchError."""
        import sqlite3

        from daecore import storage

        conn = sqlite3.connect(':memory:')
        conn.row_factory = sqlite3.Row
        try:
            conn.executescript('''
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY, source TEXT NOT NULL,
                    content TEXT NOT NULL, created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                CREATE TABLE vec_chunks (rowid INTEGER PRIMARY KEY, embedding BLOB);
                CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE VIRTUAL TABLE chunks_fts USING fts5(content, section_path);
            ''')
            old_version = str(storage.SCHEMA_VERSION - 1)
            storage.set_meta(conn, 'schema_version', old_version)
            conn.commit()

            with self.assertRaises(storage.SchemaMismatchError) as ctx:
                storage.verify_schema(conn)
            msg = str(ctx.exception)
            self.assertIn('daecore refresh', msg)
        finally:
            conn.close()

    def test_verify_schema_raises_on_version_above_current(self) -> None:
        """A DB stamped with SCHEMA_VERSION + 1 must also raise (forward-compat guard)."""
        import sqlite3

        from daecore import storage

        conn = sqlite3.connect(':memory:')
        conn.row_factory = sqlite3.Row
        try:
            conn.executescript('''
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY, source TEXT NOT NULL,
                    content TEXT NOT NULL, created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                CREATE TABLE vec_chunks (rowid INTEGER PRIMARY KEY, embedding BLOB);
                CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE VIRTUAL TABLE chunks_fts USING fts5(content, section_path);
            ''')
            future_version = str(storage.SCHEMA_VERSION + 1)
            storage.set_meta(conn, 'schema_version', future_version)
            conn.commit()

            with self.assertRaises(storage.SchemaMismatchError):
                storage.verify_schema(conn)
        finally:
            conn.close()

    def test_verify_schema_raises_on_negative_like_version_string(self) -> None:
        """Garbage version string (e.g. '-1') still raises SchemaMismatchError."""
        import sqlite3

        from daecore import storage

        conn = sqlite3.connect(':memory:')
        conn.row_factory = sqlite3.Row
        try:
            conn.executescript('''
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY, source TEXT NOT NULL,
                    content TEXT NOT NULL, created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                CREATE TABLE vec_chunks (rowid INTEGER PRIMARY KEY, embedding BLOB);
                CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE VIRTUAL TABLE chunks_fts USING fts5(content, section_path);
            ''')
            storage.set_meta(conn, 'schema_version', '-1')
            conn.commit()

            with self.assertRaises(storage.SchemaMismatchError):
                storage.verify_schema(conn)
        finally:
            conn.close()

    def test_encrypted_meta_schema_version_constant_is_positive_int(self) -> None:
        """ENCRYPTED_META_SCHEMA_VERSION must be a positive integer."""
        from daecore.storage.encrypted_meta_schema import ENCRYPTED_META_SCHEMA_VERSION

        self.assertIsInstance(ENCRYPTED_META_SCHEMA_VERSION, int)
        self.assertGreater(ENCRYPTED_META_SCHEMA_VERSION, 0)

    def test_encrypted_schema_version_constant_is_positive_int(self) -> None:
        """ENCRYPTED_SCHEMA_VERSION must be a positive integer."""
        from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION

        self.assertIsInstance(ENCRYPTED_SCHEMA_VERSION, int)
        self.assertGreater(ENCRYPTED_SCHEMA_VERSION, 0)


# ---------------------------------------------------------------------------
# Defect class 4 — ROW-SHAPE PARITY (contract)
# ---------------------------------------------------------------------------

@pytest.mark.contract
class RowShapeParityTests(unittest.TestCase):
    """MetaStore read method row shapes match the documented consumer key set.

    The expected key sets are cross-validated against MetaStore.append_*
    callers and the MetaStore.read_* method bodies — any mismatch between
    what the writer stores and what the reader deserialises would be a
    contract break even if both sides are consistent internally.

    Mutation-lite: replacing assurance-ledger events or read_merkle_root with
    empty results would fail
    all non-None / len assertions immediately.
    """

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-rowshape-'))
        self._master = b'\xbb' * 32

    def tearDown(self) -> None:
        # Ensure no open handles remain before rmtree on Windows.
        shutil.rmtree(self._tmp, ignore_errors=True)

    # Expected fields are derived from the public read models and
    # cross-checked against their writers.
    _ASSURANCE_EVENT_FIELDS = frozenset({
        'sequence',
        'event_id',
        'schema_version',
        'event_type',
        'timestamp',
        'correlation_id',
        'scope_ref',
        'payload',
        'prev_hash',
        'event_hash',
    })

    _MERKLE_ROOT_KEYS = frozenset({
        'segment_id',
        'source_table',
        'project_id',
        'row_count',
        'timestamp',
        'merkle_root',
        'leaf_strategy',
    })

    def test_assurance_event_has_exactly_documented_fields(self) -> None:
        from dataclasses import fields

        from daecore.assurance.events import AssuranceEventType
        from daecore.storage.meta_store import open_meta_store

        store = open_meta_store(self._tmp, self._master)
        try:
            store.assurance_ledger().append(
                AssuranceEventType.DECISION_COMMITTED,
                {'decision_kind': 'shape_test', 'outcome': 'accepted'},
                correlation_id='corr-shape',
            )
            rows = store.assurance_ledger().events()
            self.assertEqual(len(rows), 1)
            actual_keys = frozenset(field.name for field in fields(rows[0]))
            self.assertEqual(
                actual_keys,
                self._ASSURANCE_EVENT_FIELDS,
                f'Extra fields: {actual_keys - self._ASSURANCE_EVENT_FIELDS}; '
                f'Missing fields: {self._ASSURANCE_EVENT_FIELDS - actual_keys}',
            )
        finally:
            store.close()

    def test_assurance_event_payload_is_deserialized_dict(self) -> None:
        """payload field is a dict (deserialized JSON), not a raw string."""
        from daecore.assurance.events import AssuranceEventType
        from daecore.storage.meta_store import open_meta_store

        store = open_meta_store(self._tmp, self._master)
        try:
            store.assurance_ledger().append(
                AssuranceEventType.DECISION_COMMITTED,
                {'decision_kind': 'payload_test', 'outcome': 'accepted'},
                correlation_id='corr-payload',
            )
            rows = store.assurance_ledger().events()
            self.assertIsInstance(rows[0].payload, dict,
                                   'payload must be deserialized dict, not JSON string')
            self.assertEqual(rows[0].payload['decision_kind'], 'payload_test')
        finally:
            store.close()

    def test_merkle_root_missing_returns_none(self) -> None:
        """read_merkle_root for a non-existent segment_id returns None, not an exception."""
        from daecore.storage.meta_store import open_meta_store

        store = open_meta_store(self._tmp, self._master)
        try:
            result = store.read_merkle_root('does-not-exist-at-all')
            self.assertIsNone(result)
        finally:
            store.close()

    def test_signed_boundary_has_exactly_documented_keys(self) -> None:
        from daecore.assurance.events import AssuranceEventType
        from daecore.assurance.integrity.transparency import (
            derive_signing_seed,
            write_signed_checkpoint,
        )
        from daecore.storage.meta_store import open_meta_store

        store = open_meta_store(self._tmp, self._master)
        try:
            ledger = store.assurance_ledger()
            ledger.append(
                AssuranceEventType.DECISION_COMMITTED,
                {'decision_kind': 'shape-test', 'outcome': 'accepted'},
                correlation_id='shape-test',
            )
            write_signed_checkpoint(
                meta_store=store,
                ledger=ledger,
                signing_seed=derive_signing_seed(self._master),
                checkpoint_id='ckpt-shape-001',
            )
            root = store.read_merkle_root('assurance_ledger')
            self.assertIsNotNone(root)
            self.assertEqual(frozenset(root), self._MERKLE_ROOT_KEYS)
            checkpoint = store.latest_checkpoint()
            self.assertEqual(
                frozenset(checkpoint),
                frozenset({
                    'checkpoint_id', 'timestamp', 'segment_hashes',
                    'previous_checkpoint_hash', 'signature',
                }),
            )
            self.assertIsInstance(checkpoint['segment_hashes'], dict)
            self.assertIn('assurance_ledger', checkpoint['segment_hashes'])
        finally:
            store.close()

    def test_encrypted_meta_schema_version_written_to_daecore_meta(self) -> None:
        """init_encrypted_meta_schema stamps encrypted_meta_schema_version in daecore_meta."""
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_meta_schema import (
            ENCRYPTED_META_SCHEMA_VERSION,
            init_encrypted_meta_schema,
        )

        tmp = Path(tempfile.mkdtemp(prefix='daecore-metaschema-'))
        key = b'\xcc' * 32
        path = tmp / 'meta.enc'
        try:
            conn = open_encrypted_db(path, key)
            try:
                init_encrypted_meta_schema(conn)
                row = conn.execute(
                    "SELECT value FROM daecore_meta WHERE key='encrypted_meta_schema_version'"
                ).fetchone()
                self.assertIsNotNone(row)
                self.assertEqual(row[0], str(ENCRYPTED_META_SCHEMA_VERSION))
            finally:
                conn.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
