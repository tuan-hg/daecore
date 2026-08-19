from __future__ import annotations

import sqlite3

import pytest

from daecore.schema_versions import MEMORY_SCHEMA_VERSION
from daecore.storage.encrypted_schema import (
    ENCRYPTED_SCHEMA_VERSION,
    EXPECTED_ENCRYPTED_INDEXES,
    EXPECTED_ENCRYPTED_TABLES,
    RECORD_COLUMNS,
    EncryptedSchemaMismatchError,
    init_encrypted_schema,
    validate_encrypted_schema,
)

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def _connection() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    return conn


def _names(conn: sqlite3.Connection, kind: str) -> set[str]:
    return {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = ?", (kind,)
        ).fetchall()
    }


def test_fresh_schema_is_exact_and_idempotent() -> None:
    conn = _connection()
    init_encrypted_schema(conn)
    before = set(conn.iterdump())

    init_encrypted_schema(conn)

    assert EXPECTED_ENCRYPTED_TABLES <= _names(conn, "table")
    assert EXPECTED_ENCRYPTED_INDEXES <= _names(conn, "index")
    assert "edges" not in _names(conn, "table")
    assert "coactivation_edges" in _names(conn, "table")
    assert set(conn.iterdump()) == before
    validate_encrypted_schema(conn)


def test_records_table_matches_the_single_current_coordinate_schema() -> None:
    conn = _connection()
    init_encrypted_schema(conn)

    columns = tuple(
        str(row[1]) for row in conn.execute("PRAGMA table_info(records)").fetchall()
    )

    assert columns == RECORD_COLUMNS
    assert {
        "state",
        "source",
        "confidence",
        "epistemic_class",
        "lifecycle_state",
        "validation_status",
        "action_vector",
        "memory_kind",
    }.isdisjoint(columns)


def test_fresh_schema_writes_current_versions_and_disabled_future_seams() -> None:
    conn = _connection()
    init_encrypted_schema(conn)

    metadata = dict(conn.execute("SELECT key, value FROM daecore_meta"))
    runtime = dict(conn.execute("SELECT key, value FROM runtime_state"))

    assert metadata == {
        "encrypted_schema_version": str(ENCRYPTED_SCHEMA_VERSION),
        "memory_schema_version": str(MEMORY_SCHEMA_VERSION),
    }
    # A fresh store arms exactly one thing: the delivery-receipt epoch, which
    # every issued receipt is bound to. The two "disabled" seams that used to
    # sit beside it were seeded but never read by anything, so they recorded a
    # mechanism the code no longer has — the equality below is what keeps a
    # future placeholder from accumulating the same way.
    assert runtime == {"delivery_receipt_epoch": "1"}


@pytest.mark.parametrize("damage", ["old_version", "missing_table", "wrong_records"])
def test_existing_noncurrent_store_is_refused_without_self_migration(damage: str) -> None:
    conn = _connection()
    init_encrypted_schema(conn)
    if damage == "old_version":
        conn.execute(
            "UPDATE daecore_meta SET value = '3' WHERE key = 'encrypted_schema_version'"
        )
    elif damage == "missing_table":
        conn.execute("DROP TABLE coactivation_edges")
    else:
        conn.execute("ALTER TABLE records RENAME TO records_current")
        conn.execute("CREATE TABLE records (id TEXT PRIMARY KEY)")
    conn.commit()

    before = "\n".join(conn.iterdump())
    with pytest.raises(EncryptedSchemaMismatchError):
        init_encrypted_schema(conn)

    assert "\n".join(conn.iterdump()) == before


def test_coactivation_and_typed_relations_are_distinct_storage_families() -> None:
    conn = _connection()
    init_encrypted_schema(conn)

    coactivation_columns = {
        str(row[1]) for row in conn.execute("PRAGMA table_info(coactivation_edges)")
    }
    relation_columns = {
        str(row[1]) for row in conn.execute("PRAGMA table_info(relations)")
    }

    assert {"activation_count", "weight", "payload"} <= coactivation_columns
    assert {"relation_type", "provenance", "traversable"} <= relation_columns
    assert "traversable" not in coactivation_columns
    assert "activation_count" not in relation_columns
