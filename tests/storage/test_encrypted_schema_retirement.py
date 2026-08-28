from __future__ import annotations

import sqlite3

import pytest

from daecore.storage.encrypted_schema import (
    ENCRYPTED_SCHEMA_VERSION,
    EncryptedSchemaMismatchError,
    init_encrypted_schema,
    validate_encrypted_schema,
)

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def test_a_retired_auxiliary_table_is_outside_the_current_store_contract() -> None:
    conn = sqlite3.connect(":memory:")
    init_encrypted_schema(conn)
    conn.execute(
        "CREATE TABLE archon_per_project ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, "
        "kind TEXT NOT NULL, payload TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE INDEX idx_archon_per_project_timestamp "
        "ON archon_per_project(timestamp)"
    )
    conn.commit()

    assert ENCRYPTED_SCHEMA_VERSION == 8
    with pytest.raises(EncryptedSchemaMismatchError, match="archon_per_project"):
        validate_encrypted_schema(conn)
