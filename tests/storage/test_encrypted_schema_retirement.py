from __future__ import annotations

import sqlite3

import pytest

from daecore.storage.encrypted_schema import (
    ENCRYPTED_SCHEMA_VERSION,
    init_encrypted_schema,
    validate_encrypted_schema,
)

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def test_retired_auxiliary_table_does_not_bump_store_schema() -> None:
    """A current store stays current when only the unused controller table remains."""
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

    # Pinned so that "still current" is asserted against a known version rather
    # than against whatever the code happens to declare — if the constant moves,
    # this test must be re-read, not silently carried forward.
    assert ENCRYPTED_SCHEMA_VERSION == 7
    validate_encrypted_schema(conn)
