from __future__ import annotations

import sqlite3

import pytest

from daecore.memory.canonical.store_schema import (
    EncryptedSchemaMismatchError,
    init_encrypted_schema,
    validate_encrypted_schema,
)
from daecore.schema_versions import MEMORY_SCHEMA_VERSION
from tests._helpers.evidence_ids import evt_ref, mem_ref

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _connection() -> sqlite3.Connection:
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    return conn


def test_records_table_accepts_only_current_tier_modes() -> None:
    conn = _connection()
    init_encrypted_schema(conn)
    columns = (
        'id', 'incarnation_id', 'content', 'origin', 'origin_subtype',
        'created_at', 'updated_at',
        'superseded_by', 'correction_revision_identity', 'classifier_input_digest',
        'invalid_at', 'pending_winner_for', 'tier_mode', 'dormant_at',
        'auto_long_until', 'schema_version', 'payload',
    )

    def insert(mode: str, suffix: str) -> None:
        values = (
            mem_ref(str(suffix)), str(suffix).encode().hex().ljust(64, '0')[:64],
            'content', 'authored', 'test',
            '2026-08-25T00:00:00+00:00', '2026-08-25T00:00:00+00:00',
            None, 'a' * 64, bytes(32),
            None, None, mode,
            '2026-08-25T00:00:00+00:00', None, MEMORY_SCHEMA_VERSION, '{}',
        )
        placeholders = ', '.join('?' for _ in columns)
        conn.execute(
            f'INSERT INTO records ({", ".join(columns)}) '
            f'VALUES ({placeholders})',
            values,
        )

    insert('auto', 'auto')
    insert('pinned_long', 'long')
    with pytest.raises(sqlite3.IntegrityError):
        insert('pinned_short', 'short')


def test_same_columns_with_an_obsolete_constraint_are_refused() -> None:
    conn = _connection()
    init_encrypted_schema(conn)
    current = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'records'"
    ).fetchone()[0]
    obsolete = str(current).replace(
        "OR tier_mode IN ('auto', 'pinned_long')",
        "OR tier_mode IN ('auto', 'pinned_short', 'pinned_long')",
    )
    assert obsolete != current

    conn.execute('DROP INDEX idx_records_origin')
    conn.execute('DROP INDEX idx_records_superseded_by')
    conn.execute('ALTER TABLE records RENAME TO records_current')
    conn.execute(obsolete)
    conn.execute('DROP TABLE records_current')
    conn.execute(
        'CREATE INDEX idx_records_origin ON records(origin, origin_subtype)'
    )
    conn.execute(
        'CREATE INDEX idx_records_superseded_by ON records(superseded_by, id)'
    )
    from daecore.memory.canonical.query_projection import QUERY_TRIGGERS

    for statement in QUERY_TRIGGERS:
        conn.execute(statement)
    conn.commit()

    with pytest.raises(
        EncryptedSchemaMismatchError,
        match='current checked contract',
    ):
        validate_encrypted_schema(conn)


@pytest.mark.parametrize(
    ('owner_kind', 'owner_id'),
    [
        ('record', evt_ref('wrong record owner')),
        ('event', mem_ref('wrong event owner')),
    ],
)
def test_reverse_reference_index_checks_owner_identity(
    owner_kind: str, owner_id: str,
) -> None:
    conn = _connection()
    init_encrypted_schema(conn)

    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            'INSERT INTO durable_reference_index('
            'owner_kind, owner_id, owner, target_id) VALUES (?, ?, ?, ?)',
            (owner_kind, owner_id, 'body', mem_ref('target')),
        )


@pytest.mark.parametrize(('owner', 'target', 'accepted'), [
    ('body', 'mem_' + 'a' * 64, True),
    ('body', 'doc_' + 'a' * 64, False),
    ('structure', 'imp_' + 'b' * 64, True),
    ('structure', 'corp_' + 'c' * 64, False),
    # Notes and correction reasons cite nothing, so neither owns a reference.
    ('note', 'imp_' + 'b' * 64, False),
    ('correction', 'mem_' + 'd' * 64, False),
    ('reader', 'mem_' + 'd' * 64, False),
])
def test_reverse_reference_index_admits_its_owners_and_memory_targets(
    owner: str, target: str, accepted: bool,
) -> None:
    # Cleanup follows memory identities; document handles do not name memories.
    conn = _connection()
    init_encrypted_schema(conn)
    insert = (
        'INSERT INTO durable_reference_index(owner_kind, owner_id, owner, target_id) '
        'VALUES (?, ?, ?, ?)'
    )
    if accepted:
        conn.execute(insert, ('record', mem_ref('owner'), owner, target))
        return
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(insert, ('record', mem_ref('owner'), owner, target))
