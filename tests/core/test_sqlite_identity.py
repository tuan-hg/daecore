from __future__ import annotations

import sqlite3

import pytest

from daecore.sqlite_identity import (
    DatabaseIntegrityError,
    read_snapshot,
    require_database_integrity,
    semantic_database_digest,
    semantic_database_digests,
)

pytestmark = pytest.mark.ci


@pytest.mark.parametrize('read_fails', [False, True])
def test_nested_read_neither_commits_nor_discards_caller_writes(tmp_path, read_fails):
    path = tmp_path / 'snapshot.db'
    writer = sqlite3.connect(path)
    observer = sqlite3.connect(path)
    try:
        writer.execute('PRAGMA journal_mode=WAL')
        writer.execute('CREATE TABLE items (value INTEGER)')
        writer.execute('INSERT INTO items VALUES (1)')
        try:
            with read_snapshot(writer):
                assert writer.execute('SELECT value FROM items').fetchone() == (1,)
                if read_fails:
                    raise ValueError('inspection refused')
        except ValueError as exc:
            assert read_fails and str(exc) == 'inspection refused'
        assert writer.in_transaction
        assert writer.execute('SELECT value FROM items').fetchone() == (1,)
        assert observer.execute('SELECT COUNT(*) FROM items').fetchone() == (0,)
        writer.rollback()
        assert writer.execute('SELECT COUNT(*) FROM items').fetchone() == (0,)
    finally:
        observer.close()
        writer.close()


def _database(rows: list[tuple[str, int]]) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE items (name TEXT NOT NULL, value INTEGER NOT NULL)")
    conn.executemany("INSERT INTO items(name, value) VALUES (?, ?)", rows)
    return conn


def test_semantic_digest_is_independent_of_insertion_order() -> None:
    first = _database([("beta", 2), ("alpha", 1), ("gamma", 3)])
    second = _database([("gamma", 3), ("alpha", 1), ("beta", 2)])
    try:
        assert semantic_database_digest(first) == semantic_database_digest(second)
    finally:
        first.close()
        second.close()


def test_semantic_digest_changes_with_schema_or_rows() -> None:
    baseline = _database([("alpha", 1)])
    changed_row = _database([("alpha", 2)])
    changed_schema = sqlite3.connect(":memory:")
    changed_schema.execute(
        "CREATE TABLE items (name TEXT NOT NULL, value INTEGER NOT NULL, note TEXT)"
    )
    changed_schema.execute(
        "INSERT INTO items(name, value, note) VALUES ('alpha', 1, NULL)"
    )
    try:
        digest = semantic_database_digest(baseline)
        assert digest != semantic_database_digest(changed_row)
        assert digest != semantic_database_digest(changed_schema)
    finally:
        baseline.close()
        changed_row.close()
        changed_schema.close()


def test_digests_of_one_read_match_a_separate_read_of_each_view() -> None:
    from hashlib import sha256

    from daecore.sqlite_identity import DigestView, framed, update_with_rowset

    conn = _database([("alpha", 1), ("beta", 2)])
    conn.execute("CREATE TABLE notes (body TEXT)")
    conn.execute("INSERT INTO notes VALUES ('kept'), (NULL)")
    conn.execute("CREATE TABLE skipped (body TEXT)")
    conn.execute("INSERT INTO skipped VALUES ('left out')")
    try:
        whole, partial, rows_only = semantic_database_digests(conn, (
            DigestView(),
            DigestView(("skipped",)),
            DigestView(("skipped", "notes"), schemas=False),
        ))
        assert whole == semantic_database_digest(conn)
        assert partial == semantic_database_digest(conn, exclude_tables=("skipped",))
        expected = sha256()
        expected.update(framed(b"items"))
        update_with_rowset(expected, conn.execute("SELECT * FROM items"))
        assert rows_only == expected.hexdigest()
        assert len({whole, partial, rows_only}) == 3
    finally:
        conn.close()


def test_digests_read_each_table_once_and_skip_one_no_view_covers() -> None:
    from daecore.sqlite_identity import DigestView

    conn = _database([("alpha", 1)])
    conn.execute("CREATE TABLE skipped (body TEXT)")
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        semantic_database_digests(conn, (DigestView(("skipped",)), DigestView(("skipped",), schemas=False)))
        assert [sql for sql in statements if sql.startswith("SELECT *")] == ['SELECT * FROM "items"']
    finally:
        conn.close()


def test_require_database_integrity_rejects_non_ok_result() -> None:
    conn = sqlite3.connect(':memory:')
    try:
        conn.execute('CREATE TABLE items(value INTEGER CHECK(value > 0))')
        conn.execute('PRAGMA ignore_check_constraints=ON')
        conn.execute('INSERT INTO items VALUES (-1)')
        conn.commit()
        conn.execute('PRAGMA ignore_check_constraints=OFF')
        with pytest.raises(DatabaseIntegrityError, match='quick_check failed'):
            require_database_integrity(conn)
        assert not conn.in_transaction
    finally:
        conn.close()


@pytest.mark.parametrize('invalid', [False, True])
def test_readonly_integrity_checks_saved_expressions_without_editing_file(tmp_path, invalid):
    from daecore.storage.database import open_encrypted_db

    path = tmp_path / 'checks.enc'
    key = b'c' * 32
    conn = open_encrypted_db(path, key)
    try:
        conn.execute('''CREATE TABLE "checked table" (
            value INTEGER CHECK /* ignored ) CHECK ( */ (value > 0 AND (abs(value) < 10)),
            note TEXT DEFAULT 'CHECK (1=0)' CHECK (note IS NULL OR instr(note, ')') > 0)
        )''')
        conn.execute('PRAGMA ignore_check_constraints=ON')
        conn.executemany('INSERT INTO "checked table" VALUES (?,?)', [
            (None, None), (0 if invalid else 2, 'closing )'),
        ])
        conn.commit()
        conn.execute('PRAGMA journal_mode=DELETE')
    finally:
        conn.close()
    before = path.read_bytes()
    reader = open_encrypted_db(path, key, mode='recovery-ro')
    try:
        if invalid:
            with pytest.raises(DatabaseIntegrityError, match='CHECK constraint failed in checked table'):
                require_database_integrity(reader)
        else:
            require_database_integrity(reader)
        assert not reader.in_transaction
    finally:
        reader.close()
    assert path.read_bytes() == before
