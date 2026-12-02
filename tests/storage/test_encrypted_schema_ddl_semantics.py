from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from daecore.memory.canonical.store_schema import (
    FACET_LABEL_ATTEMPTS_DDL,
    FACET_LABELS_DDL,
    EncryptedSchemaMismatchError,
    init_encrypted_schema,
    records_ddl,
    validate_encrypted_schema,
)
from daecore.storage.database import open_encrypted_db

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _stdlib_connection(_tmp_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(':memory:')
    connection.row_factory = sqlite3.Row
    return connection


def _sqlcipher_connection(tmp_path: Path) -> Any:
    return open_encrypted_db(tmp_path / 'store.enc', b'k' * 32)


@pytest.mark.parametrize(
    'open_connection',
    [_stdlib_connection, _sqlcipher_connection],
    ids=['sqlite', 'sqlcipher'],
)
def test_create_copy_rename_keeps_the_checked_records_contract(
    tmp_path: Path,
    open_connection: Callable[[Path], Any],
) -> None:
    connection = open_connection(tmp_path)
    try:
        init_encrypted_schema(connection)
        connection.execute('DROP INDEX idx_records_origin')
        connection.execute('DROP INDEX idx_records_superseded_by')
        connection.execute('DROP INDEX idx_records_classifier_input')
        connection.execute('ALTER TABLE records RENAME TO records_previous')
        connection.execute(records_ddl('records_candidate', if_not_exists=False))
        connection.execute('ALTER TABLE records_candidate RENAME TO records')
        connection.execute('DROP TABLE records_previous')
        connection.execute(
            'CREATE INDEX idx_records_origin '
            'ON records(origin, origin_subtype)'
        )
        connection.execute(
            'CREATE INDEX idx_records_superseded_by '
            'ON records(superseded_by, id)'
        )
        connection.execute(
            'CREATE INDEX idx_records_classifier_input '
            'ON records(classifier_input_digest)'
        )
        from daecore.memory.canonical.query_projection import QUERY_TRIGGERS

        for statement in QUERY_TRIGGERS:
            connection.execute(statement)
        connection.commit()

        stored = connection.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type = 'table' AND name = 'records'"
        ).fetchone()[0]
        assert '"records"' in str(stored)
        validate_encrypted_schema(connection)
    finally:
        connection.close()


def test_constraint_changes_remain_a_schema_mismatch() -> None:
    connection = _stdlib_connection(Path('.'))
    try:
        init_encrypted_schema(connection)
        connection.execute('DROP INDEX idx_records_origin')
        connection.execute('DROP INDEX idx_records_superseded_by')
        connection.execute('DROP INDEX idx_records_classifier_input')
        connection.execute('ALTER TABLE records RENAME TO records_previous')
        weakened = records_ddl(
            'records_candidate',
            if_not_exists=False,
        ).replace(
            "route_state IN ('terminal','successor','unavailable')",
            "route_state IN ('terminal','successor','unavailable','legacy')",
        )
        connection.execute(weakened)
        connection.execute('ALTER TABLE records_candidate RENAME TO records')
        connection.execute('DROP TABLE records_previous')
        connection.execute(
            'CREATE INDEX idx_records_origin '
            'ON records(origin, origin_subtype)'
        )
        connection.execute(
            'CREATE INDEX idx_records_superseded_by '
            'ON records(superseded_by, id)'
        )
        connection.execute(
            'CREATE INDEX idx_records_classifier_input '
            'ON records(classifier_input_digest)'
        )
        from daecore.memory.canonical.query_projection import QUERY_TRIGGERS

        for statement in QUERY_TRIGGERS:
            connection.execute(statement)
        connection.commit()

        with pytest.raises(EncryptedSchemaMismatchError, match='checked contract'):
            validate_encrypted_schema(connection)
    finally:
        connection.close()


@pytest.mark.parametrize(('table', 'weakened'), [
    # A label that names no role.
    ('facet_labels', FACET_LABELS_DDL.replace('content_types       TEXT NOT NULL', 'content_types       TEXT')),
    # A retry that was never attempted.
    ('facet_label_attempts', FACET_LABEL_ATTEMPTS_DDL.replace(' CHECK (attempts >= 1)', '')),
])
def test_a_weakened_label_table_is_a_schema_mismatch(table: str, weakened: str) -> None:
    connection = _stdlib_connection(Path('.'))
    try:
        init_encrypted_schema(connection)
        validate_encrypted_schema(connection)
        connection.execute(f'DROP TABLE {table}')
        connection.execute(weakened)
        connection.commit()

        with pytest.raises(EncryptedSchemaMismatchError, match=f'encrypted {table} table'):
            validate_encrypted_schema(connection)
    finally:
        connection.close()
