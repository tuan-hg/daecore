from __future__ import annotations

import sqlite3

import pytest

from daecore.memory.canonical.store_schema import (
    EncryptedSchemaMismatchError,
    init_encrypted_schema,
    validate_encrypted_schema,
)
from tests._helpers.evidence_ids import evt_ref, mem_ref

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _connection() -> sqlite3.Connection:
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    return conn


def test_same_columns_with_an_obsolete_constraint_are_refused() -> None:
    conn = _connection()
    init_encrypted_schema(conn)
    current = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'records'"
    ).fetchone()[0]
    obsolete = str(current).replace(
        "route_state IN ('terminal','successor','unavailable')",
        "route_state IN ('terminal','successor','unavailable','legacy')",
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
