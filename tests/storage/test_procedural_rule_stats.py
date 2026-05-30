"""Tests for the procedural_rule_stats table + daemon-only exempt-append channel.

- ENCRYPTED_SCHEMA_VERSION bump to 2 and DDL presence in the encrypted schema.
- Existing stores self-heal the table via init_encrypted_schema-on-open (the
  wired upgrade path; the PRAGMA user_version runner is not invoked on any
  production open), and the version stamp advances without downgrading.
- increment_rule_fire_stats is atomic + readable; MCP tools cannot reach it.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Encrypted schema: procedural_rule_stats DDL + ENCRYPTED_SCHEMA_VERSION == 2
# ---------------------------------------------------------------------------

class EncryptedSchemaV2Tests:
    """ENCRYPTED_SCHEMA_VERSION bumped to 2 and procedural_rule_stats table present."""

    def _open_schema(self) -> tuple:
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_schema import init_encrypted_schema
        tmp = Path(tempfile.mkdtemp(prefix='daecore-rs-test-'))
        key = b'k' * 32
        conn = open_encrypted_db(tmp / 's.enc', key)
        init_encrypted_schema(conn)
        return conn, tmp

    def test_encrypted_schema_version_is_2(self) -> None:
        from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION
        assert ENCRYPTED_SCHEMA_VERSION == 2

    def test_procedural_rule_stats_table_exists_after_init(self) -> None:
        conn, _ = self._open_schema()
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            assert 'procedural_rule_stats' in tables, (
                'procedural_rule_stats table not found after init_encrypted_schema'
            )
        finally:
            conn.close()

    def test_procedural_rule_stats_columns(self) -> None:
        conn, _ = self._open_schema()
        try:
            cols = {
                row[1]
                for row in conn.execute(
                    'PRAGMA table_info(procedural_rule_stats)'
                ).fetchall()
            }
            required = {
                'rule_id',
                'project_id',
                'fire_count_lifetime',
                'grounded_count',
                'ignored_count',
                'corrected_count',
                'last_fired_at',
                'last_grounded_at',
            }
            missing = required - cols
            assert not missing, f'procedural_rule_stats missing columns: {missing}'
        finally:
            conn.close()

    def test_schema_version_meta_written_as_2(self) -> None:
        from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION
        conn, _ = self._open_schema()
        try:
            row = conn.execute(
                "SELECT value FROM daecore_meta WHERE key='encrypted_schema_version'"
            ).fetchone()
            assert row is not None
            assert row[0] == str(ENCRYPTED_SCHEMA_VERSION)
        finally:
            conn.close()

    def test_existing_tables_still_present(self) -> None:
        conn, _ = self._open_schema()
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            for expected in {'records', 'events', 'edges', 'daecore_meta',
                             'archon_per_project', 'procedural_rule_stats'}:
                assert expected in tables, f'missing table {expected}'
        finally:
            conn.close()

    def test_existing_store_self_heals_table_on_reinit(self) -> None:
        """An older store gains the table on next open, advances its version
        stamp, and preserves existing data — the real init-on-open upgrade path.

        init_encrypted_schema runs on every connection open (see
        sqlcipher_backend._connection) and every CREATE uses IF NOT EXISTS.
        """
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_schema import (
            ENCRYPTED_SCHEMA_VERSION,
            init_encrypted_schema,
        )
        tmp = Path(tempfile.mkdtemp(prefix='daecore-rs-heal-'))
        conn = open_encrypted_db(tmp / 's.enc', b'k' * 32)
        try:
            init_encrypted_schema(conn)
            # Simulate an older store: predates the table, stamped at the prior
            # version, holding a row that must survive the self-heal.
            conn.execute('DROP TABLE procedural_rule_stats')
            conn.execute(
                "UPDATE daecore_meta SET value='1' WHERE key='encrypted_schema_version'"
            )
            conn.execute(
                "INSERT OR REPLACE INTO daecore_meta(key, value) "
                "VALUES ('heal_witness', 'keep')"
            )
            conn.commit()
            # Re-open behavior: init re-runs.
            init_encrypted_schema(conn)
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            assert 'procedural_rule_stats' in tables  # table self-healed
            witness = conn.execute(
                "SELECT value FROM daecore_meta WHERE key='heal_witness'"
            ).fetchone()
            assert witness is not None and witness[0] == 'keep'  # data preserved
            version = conn.execute(
                "SELECT value FROM daecore_meta WHERE key='encrypted_schema_version'"
            ).fetchone()[0]
            assert version == str(ENCRYPTED_SCHEMA_VERSION)  # stamp advanced 1 -> 2
        finally:
            conn.close()

    def test_version_stamp_never_downgrades(self) -> None:
        """A store written by a newer runtime keeps its higher version stamp."""
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_schema import init_encrypted_schema
        tmp = Path(tempfile.mkdtemp(prefix='daecore-rs-nodown-'))
        conn = open_encrypted_db(tmp / 's.enc', b'k' * 32)
        try:
            init_encrypted_schema(conn)
            conn.execute(
                "UPDATE daecore_meta SET value='99' WHERE key='encrypted_schema_version'"
            )
            conn.commit()
            init_encrypted_schema(conn)  # re-open behavior must not downgrade
            version = conn.execute(
                "SELECT value FROM daecore_meta WHERE key='encrypted_schema_version'"
            ).fetchone()[0]
            assert version == '99'
        finally:
            conn.close()

    def test_version_stamp_self_repairs_garbage(self) -> None:
        """A non-integer stored stamp self-repairs forward on open.

        CAST('corrupt' AS INTEGER) is 0 in SQLite, so the upgrade-only stamp
        (current > stored) advances a garbage value to the current version
        rather than leaving the store stranded with an unparseable stamp.
        """
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_schema import (
            ENCRYPTED_SCHEMA_VERSION,
            init_encrypted_schema,
        )
        tmp = Path(tempfile.mkdtemp(prefix='daecore-rs-garbage-'))
        conn = open_encrypted_db(tmp / 's.enc', b'k' * 32)
        try:
            init_encrypted_schema(conn)
            conn.execute(
                "UPDATE daecore_meta SET value='corrupt' "
                "WHERE key='encrypted_schema_version'"
            )
            conn.commit()
            init_encrypted_schema(conn)
            version = conn.execute(
                "SELECT value FROM daecore_meta WHERE key='encrypted_schema_version'"
            ).fetchone()[0]
            assert version == str(ENCRYPTED_SCHEMA_VERSION)
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Exempt-append: increment + read; not MCP-reachable
# ---------------------------------------------------------------------------

class ProceduralRuleStatsBackendTests:
    """increment_rule_fire_stats / read_rule_stats / read_all_rule_stats on SqlcipherBackend."""

    def _backend(self, tmp_path: Path):
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        key = b'z' * 32
        return SqlcipherBackend(tmp_path / 'mem', key)

    def test_increment_creates_row_on_first_call(self, tmp_path) -> None:
        be = self._backend(tmp_path)
        try:
            be.increment_rule_fire_stats('rule_001', 'proj_a')
            row = be.read_rule_stats('rule_001')
            assert row is not None
            assert row['rule_id'] == 'rule_001'
            assert row['project_id'] == 'proj_a'
            assert row['fire_count_lifetime'] == 1
            assert row['last_fired_at'] is not None
        finally:
            be.close()

    def test_increment_is_additive(self, tmp_path) -> None:
        be = self._backend(tmp_path)
        try:
            be.increment_rule_fire_stats('rule_002', 'proj_b')
            be.increment_rule_fire_stats('rule_002', 'proj_b')
            be.increment_rule_fire_stats('rule_002', 'proj_b')
            row = be.read_rule_stats('rule_002')
            assert row['fire_count_lifetime'] == 3
        finally:
            be.close()

    def test_read_rule_stats_unknown_rule_returns_none(self, tmp_path) -> None:
        be = self._backend(tmp_path)
        try:
            result = be.read_rule_stats('does_not_exist')
            assert result is None
        finally:
            be.close()

    def test_read_all_rule_stats_empty_store(self, tmp_path) -> None:
        be = self._backend(tmp_path)
        try:
            result = be.read_all_rule_stats()
            assert result == []
        finally:
            be.close()

    def test_read_all_rule_stats_multiple_rules(self, tmp_path) -> None:
        be = self._backend(tmp_path)
        try:
            be.increment_rule_fire_stats('rule_a', 'proj_x')
            be.increment_rule_fire_stats('rule_b', 'proj_x')
            be.increment_rule_fire_stats('rule_a', 'proj_x')
            rows = be.read_all_rule_stats()
            ids = {r['rule_id'] for r in rows}
            assert 'rule_a' in ids
            assert 'rule_b' in ids
            a_row = next(r for r in rows if r['rule_id'] == 'rule_a')
            assert a_row['fire_count_lifetime'] == 2
        finally:
            be.close()

    def test_last_fired_at_is_iso8601_string(self, tmp_path) -> None:
        be = self._backend(tmp_path)
        try:
            be.increment_rule_fire_stats('rule_ts', 'proj_ts')
            row = be.read_rule_stats('rule_ts')
            last_fired = row['last_fired_at']
            assert isinstance(last_fired, str)
            # Must parse as ISO-8601.
            from datetime import datetime
            dt = datetime.fromisoformat(last_fired.replace('Z', '+00:00'))
            assert dt.year >= 2026
        finally:
            be.close()

    def test_delete_rule_stats_removes_rows_for_forget_cascade(self, tmp_path) -> None:
        be = self._backend(tmp_path)
        try:
            be.increment_rule_fire_stats('rule_del', 'proj_a')
            be.increment_rule_fire_stats('rule_keep', 'proj_a')
            assert be.delete_rule_stats(['rule_del']) == 1
            assert be.read_rule_stats('rule_del') is None      # cascade-deleted on forget
            assert be.read_rule_stats('rule_keep') is not None  # unrelated rule untouched
            assert be.delete_rule_stats(['rule_del']) == 0     # idempotent
            assert be.delete_rule_stats([]) == 0               # empty-safe
        finally:
            be.close()

    def test_mcp_tools_do_not_import_increment_rule_fire_stats(self) -> None:
        """No server/tools module may reference increment_rule_fire_stats.

        The exempt-append channel is daemon-internal. MCP tools reach the
        backend through MemoryStore; they must not bypass it to call
        increment_rule_fire_stats directly.
        """
        target_names = {
            'increment_rule_fire_stats',
            'read_rule_stats',
            'read_all_rule_stats',
            'delete_rule_stats',
        }
        tools_dir = (
            Path(__file__).resolve().parents[2]
            / 'src' / 'daecore' / 'server' / 'tools'
        )
        for py_file in sorted(tools_dir.rglob('*.py')):
            source = py_file.read_text(encoding='utf-8')
            for name in target_names:
                assert name not in source, (
                    f'server/tools/{py_file.name} references {name!r} — '
                    f'the exempt-append channel must not be MCP-reachable'
                )

    def test_memory_store_does_not_expose_increment_rule_fire_stats(self) -> None:
        """MemoryStore must not proxy the exempt-append methods to MCP tools."""
        store_path = (
            Path(__file__).resolve().parents[2]
            / 'src' / 'daecore' / 'memory' / 'store.py'
        )
        source = store_path.read_text(encoding='utf-8')
        for name in ('increment_rule_fire_stats', 'read_rule_stats', 'read_all_rule_stats',
                     'delete_rule_stats'):
            assert name not in source, (
                f'memory/store.py exposes {name!r} — this would make the '
                f'exempt-append reachable from MCP tools via MemoryStore'
            )

    def test_mcp_tools_do_not_import_salience_firing_state(self) -> None:
        """The salience-side wrapper of the exempt channel (RuleFireStats) and the
        in-memory firing state must stay out of the MCP tool surface.

        The firing engine is daemon-internal (daemon RPC + host relay); the MCP
        tools are the afferent pull surface. A server/tools module importing the
        exempt wrapper or session state would widen the daemon-only write channel
        back to MCP reach.
        """
        leak_markers = (
            'salience.stats',
            'RuleFireStats',
            'SessionState',
            'SessionStateRegistry',
        )
        tools_dir = (
            Path(__file__).resolve().parents[2]
            / 'src' / 'daecore' / 'server' / 'tools'
        )
        for py_file in sorted(tools_dir.rglob('*.py')):
            source = py_file.read_text(encoding='utf-8')
            for marker in leak_markers:
                assert marker not in source, (
                    f'server/tools/{py_file.name} references {marker!r} — the '
                    f'firing engine exempt channel must not be MCP-reachable'
                )
