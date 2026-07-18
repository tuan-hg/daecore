"""Contract + property tests for the storage module.

Defect class 2 — IDEMPOTENT OPEN/MIGRATE (property):
  Opening an existing DB twice, or running migrations twice, is a
  no-op — no duplicate schema, no version bump, no error.

Defect class 3 — SCHEMA/MIGRATION VERSION CONTRACT (contract):
  The SCHEMA_VERSION constant is an integer that identifies the current
  schema shape; verify_schema raises SchemaMismatchError when the stored
  version does not match.  The migration runner (PRAGMA user_version) is
  a *separate* tracking surface — this contract pins both.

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
# Defect class 2 — IDEMPOTENT OPEN/MIGRATE (property)
# ---------------------------------------------------------------------------

@pytest.mark.property
class IdempotentOpenMigrateTests(unittest.TestCase):
    """Opening the same DB file twice and running migrations twice is a no-op."""

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-idempotent-'))

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_open_db_twice_no_error(self) -> None:
        """open_db on an existing file succeeds without error on second open."""
        from daecore import storage

        db = self._tmp / 'twice.db'
        conn1 = storage.open_db(db)
        try:
            conn1.execute('CREATE TABLE IF NOT EXISTS t (x INTEGER)')
            conn1.commit()
        finally:
            conn1.close()

        conn2 = storage.open_db(db)
        try:
            # File-level schema is intact — table created in first open survives.
            rows = conn2.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='t'"
            ).fetchall()
            self.assertTrue(rows, 'table created in first open must persist')
        finally:
            conn2.close()

    def test_run_migrations_twice_is_noop(self) -> None:
        """Applying the same migration list twice leaves user_version unchanged."""
        import sqlite3

        from daecore.storage.migrations import Migration, get_user_version, run_migrations

        db = self._tmp / 'migrate.db'
        conn = sqlite3.connect(str(db))
        try:
            migrations = [
                Migration(
                    from_version=0,
                    to_version=1,
                    statements=['CREATE TABLE IF NOT EXISTS log (msg TEXT)'],
                    description='create log',
                ),
            ]
            applied1 = run_migrations(conn, migrations)
            self.assertEqual(len(applied1), 1)
            v_after_first = get_user_version(conn)
            self.assertEqual(v_after_first, 1)

            # Second run: from_version=0 no longer matches current=1.
            applied2 = run_migrations(conn, migrations)
            self.assertEqual(applied2, [], 'second run must apply nothing')
            self.assertEqual(get_user_version(conn), 1, 'version must not change')

            # Schema is unchanged: no duplicate table, still exactly one row
            # after one insert.
            conn.execute("INSERT INTO log VALUES ('check')")
            conn.commit()
            n = conn.execute('SELECT COUNT(*) FROM log').fetchone()[0]
            self.assertEqual(n, 1)
        finally:
            conn.close()

    def test_user_version_persists_across_reopen(self) -> None:
        """user_version set by run_migrations persists after connection close+reopen."""
        import sqlite3

        from daecore.storage.migrations import Migration, get_user_version, run_migrations

        db = self._tmp / 'persist_ver.db'
        conn = sqlite3.connect(str(db))
        migrations = [
            Migration(
                from_version=0, to_version=3,
                statements=['CREATE TABLE IF NOT EXISTS x (id INTEGER)'],
                description='v3',
            ),
        ]
        run_migrations(conn, migrations)
        conn.close()

        # Re-open a brand-new connection.
        conn2 = sqlite3.connect(str(db))
        try:
            # user_version is a DB-level PRAGMA, not connection-level; it persists.
            self.assertEqual(get_user_version(conn2), 3)
        finally:
            conn2.close()

    def test_init_schema_twice_no_duplicate_tables(self) -> None:
        """init_schema called twice must not duplicate any table or raise."""
        from daecore import storage

        db = self._tmp / 'schema2x.db'
        conn = storage.open_db(db)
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

        db = self._tmp / 'ver_stable.db'
        conn = storage.open_db(db)
        try:
            storage.init_schema(conn)
            storage.init_schema(conn)
            stored = storage.get_meta(conn, 'schema_version')
            self.assertEqual(stored, str(storage.SCHEMA_VERSION))
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Defect class 3 — SCHEMA/MIGRATION VERSION CONTRACT (contract)
# ---------------------------------------------------------------------------

@pytest.mark.contract
class SchemaVersionContractTests(unittest.TestCase):
    """SCHEMA_VERSION constant and verify_schema/SchemaMismatchError contract."""

    def test_schema_version_is_positive_number(self) -> None:
        """SCHEMA_VERSION must be a positive number (not None, str, or 0).

        Convention: a major/structural change bumps the integer (12 -> 13); a
        minor rename/relabel bumps the decimal (13 -> 13.1). So the constant is
        an int or a float.
        """
        from daecore import storage

        self.assertIsInstance(storage.SCHEMA_VERSION, (int, float))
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

    def test_migration_to_version_lte_from_version_raises_at_construction(self) -> None:
        """A Migration with to_version <= from_version must raise ValueError at build time."""
        from daecore.storage.migrations import Migration

        with self.assertRaises(ValueError):
            Migration(from_version=5, to_version=5, description='no-op bad')

        with self.assertRaises(ValueError):
            Migration(from_version=5, to_version=3, description='regression bad')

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

    Mutation-lite: replacing read_archon_global / read_chain_anchors /
    read_merkle_root with ``return []`` / ``return None`` would fail
    all non-None / len assertions immediately.
    """

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-rowshape-'))
        self._master = b'\xbb' * 32

    def tearDown(self) -> None:
        # Ensure no open handles remain before rmtree on Windows.
        shutil.rmtree(self._tmp, ignore_errors=True)

    # Expected key sets — derived from reading read_archon_global,
    # read_chain_anchors, read_merkle_root source and crosschecked against
    # append_* callers.
    _ARCHON_GLOBAL_KEYS = frozenset({
        'decision_id',
        'timestamp',
        'kind',
        'severity',
        'correlation_id',
        'causality_parent_event_id',
        'trigger_event_ids',
        'project_id',
        'payload',
        'prev_hash',
        'row_hash',
    })

    _CHAIN_ANCHOR_KEYS = frozenset({
        'anchor_id',
        'timestamp',
        'reason',
        'prev_segment_id',
        'new_segment_id',
        'operator_note',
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

    def test_archon_global_row_has_exactly_documented_keys(self) -> None:
        from daecore.storage.meta_store import open_meta_store

        store = open_meta_store(self._tmp, self._master)
        try:
            store.append_archon_global(
                decision_id='AD-shape-001',
                kind='archon.decision.committed',
                severity='info',
                payload={'k': 'v'},
                correlation_id='corr-x',
                trigger_event_ids=['e1'],
                project_id='proj-test',
            )
            rows = store.read_archon_global()
            self.assertEqual(len(rows), 1)
            actual_keys = frozenset(rows[0].keys())
            self.assertEqual(
                actual_keys,
                self._ARCHON_GLOBAL_KEYS,
                f'Extra keys: {actual_keys - self._ARCHON_GLOBAL_KEYS}; '
                f'Missing keys: {self._ARCHON_GLOBAL_KEYS - actual_keys}',
            )
        finally:
            store.close()

    def test_archon_global_payload_is_deserialized_dict(self) -> None:
        """payload field is a dict (deserialized JSON), not a raw string."""
        from daecore.storage.meta_store import open_meta_store

        store = open_meta_store(self._tmp, self._master)
        try:
            store.append_archon_global(
                decision_id='AD-payload-001',
                kind='archon.repair.started',
                severity='warn',
                payload={'action': 'repair', 'layer': 'conv_specialist'},
            )
            rows = store.read_archon_global()
            self.assertIsInstance(rows[0]['payload'], dict,
                                  'payload must be deserialized dict, not JSON string')
            self.assertEqual(rows[0]['payload']['action'], 'repair')
        finally:
            store.close()

    def test_chain_anchor_row_has_exactly_documented_keys(self) -> None:
        """read_chain_anchors returns dicts with exactly the anchor payload keys."""
        from daecore.storage.meta_store import open_meta_store

        store = open_meta_store(self._tmp, self._master)
        try:
            store.append_chain_anchor(
                anchor_id='anch-shape-001',
                reason='post-forget-all-recovery',
                new_segment_id='seg-002',
                prev_segment_id='seg-001',
                operator_note='test note',
            )
            anchors = store.read_chain_anchors()
            self.assertEqual(len(anchors), 1)
            actual_keys = frozenset(anchors[0].keys())
            self.assertEqual(
                actual_keys,
                self._CHAIN_ANCHOR_KEYS,
                f'Extra: {actual_keys - self._CHAIN_ANCHOR_KEYS}; '
                f'Missing: {self._CHAIN_ANCHOR_KEYS - actual_keys}',
            )
        finally:
            store.close()

    def test_chain_anchor_since_filter_returns_subset(self) -> None:
        """read_chain_anchors(since=...) filters by timestamp, not a no-op."""
        from daecore.storage.meta_store import open_meta_store

        store = open_meta_store(self._tmp, self._master)
        try:
            store.append_chain_anchor(
                anchor_id='anch-early',
                reason='first',
                new_segment_id='seg-001',
                timestamp='2024-01-01T00:00:00Z',
            )
            store.append_chain_anchor(
                anchor_id='anch-late',
                reason='second',
                new_segment_id='seg-002',
                timestamp='2025-01-01T00:00:00Z',
            )
            # All
            all_anchors = store.read_chain_anchors()
            self.assertEqual(len(all_anchors), 2)
            # Filtered: only after 2024-06-01 → should return only the late one
            recent = store.read_chain_anchors(since='2024-06-01T00:00:00Z')
            self.assertEqual(len(recent), 1)
            self.assertEqual(recent[0]['anchor_id'], 'anch-late')
        finally:
            store.close()

    def test_merkle_root_row_has_exactly_documented_keys(self) -> None:
        """read_merkle_root returns a dict with exactly the documented key set."""
        from daecore.storage.meta_store import open_meta_store

        store = open_meta_store(self._tmp, self._master)
        try:
            store.append_merkle_root(
                segment_id='records.proj-x.seg-001',
                source_table='records',
                project_id='proj-x',
                row_count=77,
                merkle_root='ab' * 32,
            )
            result = store.read_merkle_root('records.proj-x.seg-001')
            self.assertIsNotNone(result)
            actual_keys = frozenset(result.keys())
            self.assertEqual(
                actual_keys,
                self._MERKLE_ROOT_KEYS,
                f'Extra: {actual_keys - self._MERKLE_ROOT_KEYS}; '
                f'Missing: {self._MERKLE_ROOT_KEYS - actual_keys}',
            )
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

    def test_list_merkle_roots_row_keys_match(self) -> None:
        """list_merkle_roots rows have the same key set as read_merkle_root."""
        from daecore.storage.meta_store import open_meta_store

        store = open_meta_store(self._tmp, self._master)
        try:
            store.append_merkle_root(
                segment_id='events.proj-y.seg-001',
                source_table='events',
                project_id='proj-y',
                row_count=10,
                merkle_root='cc' * 32,
            )
            rows = store.list_merkle_roots()
            self.assertEqual(len(rows), 1)
            actual_keys = frozenset(rows[0].keys())
            self.assertEqual(actual_keys, self._MERKLE_ROOT_KEYS)
        finally:
            store.close()

    def test_checkpoint_row_has_documented_keys(self) -> None:
        """read_checkpoints rows include segment_hashes as a dict (deserialized)."""
        from daecore.storage.meta_store import open_meta_store

        store = open_meta_store(self._tmp, self._master)
        try:
            store.append_checkpoint(
                checkpoint_id='ckpt-shape-001',
                segment_hashes={'records.seg-001': 'a' * 64},
                signature='ed25519:test-sig',
            )
            rows = store.read_checkpoints()
            self.assertEqual(len(rows), 1)
            row = rows[0]
            # Keys consumers index (from read_checkpoints + latest_checkpoint users)
            expected_keys = frozenset({
                'checkpoint_id',
                'timestamp',
                'segment_hashes',
                'previous_checkpoint_hash',
                'signature',
            })
            actual_keys = frozenset(row.keys())
            self.assertEqual(
                actual_keys, expected_keys,
                f'Extra: {actual_keys - expected_keys}; Missing: {expected_keys - actual_keys}',
            )
            # segment_hashes must be deserialized back to a dict
            self.assertIsInstance(row['segment_hashes'], dict)
            self.assertEqual(row['segment_hashes']['records.seg-001'], 'a' * 64)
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
