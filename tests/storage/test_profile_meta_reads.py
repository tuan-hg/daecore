"""Metadata reads stay observational when the table is absent."""
import sqlite3

from daecore.storage.index.profiles import get_meta


def test_get_meta_does_not_create_the_metadata_table() -> None:
    connection = sqlite3.connect(":memory:")
    try:
        assert get_meta(connection, "indexed_at") is None
        assert connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='daecore_meta'"
        ).fetchone() is None
    finally:
        connection.close()
