from __future__ import annotations

import sqlite3

import pytest

from daecore.sqlite_identity import (
    DatabaseIntegrityError,
    require_database_integrity,
    semantic_database_digest,
)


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


def test_require_database_integrity_rejects_non_ok_result() -> None:
    class _Connection:
        def execute(self, _query):
            return (("database disk image is malformed",),)

    with pytest.raises(DatabaseIntegrityError, match="malformed"):
        require_database_integrity(_Connection())
