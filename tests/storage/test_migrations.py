"""Tests for daecore.storage.migrations — forward-only SQLite migration runner."""
from __future__ import annotations

import sqlite3

import pytest

from daecore.storage.migrations import (
    Migration,
    MigrationError,
    get_user_version,
    run_migrations,
    set_user_version,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def conn(tmp_path):
    """In-memory SQLite connection (no sqlite_vec required)."""
    db = tmp_path / 'test.db'
    c = sqlite3.connect(str(db))
    c.row_factory = sqlite3.Row
    yield c
    c.close()


def _simple_migration(from_v: int, to_v: int, table: str) -> Migration:
    return Migration(
        from_version=from_v,
        to_version=to_v,
        statements=[f'CREATE TABLE IF NOT EXISTS {table} (id INTEGER PRIMARY KEY)'],
        description=f'create {table}',
    )


# ---------------------------------------------------------------------------
# 1. Idempotent: no-op when already at target
# ---------------------------------------------------------------------------

def test_idempotent_no_op(conn):
    """Running migrations when already up-to-date applies nothing."""
    m = _simple_migration(0, 1, 'tbl_a')
    applied = run_migrations(conn, [m])
    assert len(applied) == 1
    assert get_user_version(conn) == 1

    # Re-run: from_version=0 no longer matches current=1 → no-op.
    applied2 = run_migrations(conn, [m])
    assert applied2 == []
    assert get_user_version(conn) == 1


# ---------------------------------------------------------------------------
# 2. Resumable: partial failure leaves user_version at prior tier
# ---------------------------------------------------------------------------

def test_resumable_mid_failure(conn):
    """A failing migration leaves user_version at the last successful version."""
    good = _simple_migration(0, 1, 'good_table')
    bad = Migration(
        from_version=1,
        to_version=2,
        statements=['THIS IS NOT VALID SQL !!!'],
        description='intentionally broken',
    )
    good2 = _simple_migration(2, 3, 'after_bad')

    # First run: good applies, bad fails.
    with pytest.raises(MigrationError):
        run_migrations(conn, [good, bad, good2])

    assert get_user_version(conn) == 1

    # Fix: skip bad, run good2 from version 1→2 (redefine for continuity).
    bridge = _simple_migration(1, 2, 'bridge_table')
    applied = run_migrations(conn, [bridge, good2])
    assert [m.from_version for m in applied] == [1, 2]
    assert get_user_version(conn) == 3


# ---------------------------------------------------------------------------
# 3. Rollback on failure: connection state is clean after a bad migration
# ---------------------------------------------------------------------------

def test_rollback_on_failure(conn):
    """After a failed migration the connection is in a usable state."""
    bad = Migration(
        from_version=0,
        to_version=1,
        statements=['CREATE TABLE ok_pre (x INTEGER)', 'NOT SQL AT ALL'],
        description='partial bad migration',
    )
    with pytest.raises(MigrationError):
        run_migrations(conn, [bad])

    # user_version still 0.
    assert get_user_version(conn) == 0
    # Connection is usable — no dangling transaction.
    conn.execute('CREATE TABLE sanity_check (x INTEGER)')
    conn.commit()
    row = conn.execute("SELECT name FROM sqlite_master WHERE name='sanity_check'").fetchone()
    assert row is not None


# ---------------------------------------------------------------------------
# 4. Version-tracked: PRAGMA user_version correct after each migration
# ---------------------------------------------------------------------------

def test_version_tracked_after_each(conn):
    """user_version advances correctly after each migration in sequence."""
    ms = [
        _simple_migration(0, 1, 'v1_table'),
        _simple_migration(1, 2, 'v2_table'),
        _simple_migration(2, 5, 'v5_table'),
    ]
    run_migrations(conn, ms)
    assert get_user_version(conn) == 5


# ---------------------------------------------------------------------------
# 5. Target-version override
# ---------------------------------------------------------------------------

def test_target_version_override(conn):
    """target_version stops the runner before later migrations."""
    ms = [
        _simple_migration(0, 1, 'step1'),
        _simple_migration(1, 2, 'step2'),
        _simple_migration(2, 3, 'step3'),
    ]
    applied = run_migrations(conn, ms, target_version=2)
    assert len(applied) == 2
    assert get_user_version(conn) == 2

    # step3 not applied.
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert 'step1' in tables
    assert 'step2' in tables
    assert 'step3' not in tables


# ---------------------------------------------------------------------------
# 6. Ordering: migrations applied lowest-from_version first regardless of
#    list order
# ---------------------------------------------------------------------------

def test_ordering_lowest_first(conn):
    """Migrations are applied in from_version ascending order."""
    ms = [
        _simple_migration(2, 3, 'step3'),
        _simple_migration(0, 1, 'step1'),
        _simple_migration(1, 2, 'step2'),
    ]
    applied = run_migrations(conn, ms)
    assert [m.from_version for m in applied] == [0, 1, 2]
    assert get_user_version(conn) == 3


# ---------------------------------------------------------------------------
# 7. Empty migrations list is a no-op
# ---------------------------------------------------------------------------

def test_empty_migrations_noop(conn):
    """An empty migration list returns immediately without touching the DB."""
    set_user_version(conn, 7)
    applied = run_migrations(conn, [])
    assert applied == []
    assert get_user_version(conn) == 7


# ---------------------------------------------------------------------------
# 8. Cross-platform sanity: FTS5 table creation on Windows path
# ---------------------------------------------------------------------------

def test_cross_platform_fts5(tmp_path):
    """A migration that creates an FTS5 table works on the current platform.

    Uses a real file path (not :memory:) to exercise platform path handling.
    The tmp_path fixture handles spaces and Unicode in the path.
    """
    db_path = tmp_path / 'migrated.db'
    conn = sqlite3.connect(str(db_path))
    try:
        fts_migration = Migration(
            from_version=0,
            to_version=1,
            statements=[
                'CREATE VIRTUAL TABLE IF NOT EXISTS search_fts '
                "USING fts5(content, tokenize='unicode61')"
            ],
            description='create FTS5 table',
        )
        applied = run_migrations(conn, [fts_migration])
        assert len(applied) == 1
        assert get_user_version(conn) == 1

        # Verify FTS5 table exists and is queryable.
        conn.execute("INSERT INTO search_fts(content) VALUES ('hello world')")
        conn.commit()
        rows = conn.execute(
            "SELECT content FROM search_fts WHERE search_fts MATCH 'hello'"
        ).fetchall()
        assert len(rows) == 1
    finally:
        conn.close()
