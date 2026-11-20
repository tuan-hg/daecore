"""Exact erasure-ledger SQL layout, provisioning and integrity validation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from daecore.memory.records.exclusion_identity import (
    comparison_family_id,
)
from daecore.memory.records.succession import (
    SuccessionEndpoint,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.sqlite_identity import require_database_integrity, sql_contract_tokens

from ._erasure_proofs import raw_exclusions, validate_request_markers
from ._erasure_records import (
    MARKER_IDENTITY,
    MARKER_INCARNATION,
    ErasureAuthorityError,
    request_from_row,
    strict_time,
)

ERASURE_LEDGER_SCHEMA_VERSION = 8


_META_DDL = """
CREATE TABLE erasure_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
)
"""


_REQUESTS_DDL = """
CREATE TABLE erasure_requests (
    request_id                TEXT PRIMARY KEY CHECK (
        length(request_id) = 35
        AND substr(request_id, 1, 3) = 'fg_'
        AND substr(request_id, 4) NOT GLOB '*[^0-9a-f]*'
    ),
    comparison_family_id TEXT NOT NULL REFERENCES erasure_comparison_families(family_id),
    scope_kind                TEXT NOT NULL CHECK (
        scope_kind IN ('record', 'workspace', 'filter', 'all')
    ),
    scope_label               TEXT,
    record_count              INTEGER NOT NULL CHECK (record_count > 0),
    direct_match_count        INTEGER NOT NULL CHECK (
        direct_match_count > 0 AND direct_match_count <= record_count
    ),
    shared_origin_count       INTEGER CHECK (
        shared_origin_count IS NULL OR (shared_origin_count >= 0 AND shared_origin_count <= record_count)
    ),
    quarantined_count         INTEGER NOT NULL CHECK (quarantined_count >= 0),
    unattributable_held_count INTEGER NOT NULL CHECK (
        unattributable_held_count >= 0
    ),
    status                    TEXT NOT NULL CHECK (
        status IN ('pending', 'undone', 'executing', 'completed')
    ),
    created_at                TEXT NOT NULL,
    execute_after             TEXT NOT NULL,
    started_at                TEXT,
    completed_at              TEXT,
    undone_at                 TEXT,
    generation                INTEGER CHECK (generation IS NULL OR generation > 0),
    last_error                TEXT,
    early_approved_at         TEXT CHECK (early_approved_at IS NULL OR status IN ('executing', 'completed')),
    CHECK (
        (status = 'pending' AND started_at IS NULL AND completed_at IS NULL
            AND undone_at IS NULL AND generation IS NULL)
        OR (status = 'undone' AND started_at IS NULL AND completed_at IS NULL
            AND undone_at IS NOT NULL AND generation IS NULL)
        OR (status = 'executing' AND started_at IS NOT NULL
            AND completed_at IS NULL AND undone_at IS NULL
            AND generation IS NOT NULL)
        OR (status = 'completed' AND started_at IS NOT NULL
            AND completed_at IS NOT NULL AND undone_at IS NULL
            AND generation IS NOT NULL)
    )
)
"""


_ITEMS_DDL = """
CREATE TABLE erasure_request_items (
    request_id     TEXT NOT NULL,
    ordinal        INTEGER NOT NULL CHECK (ordinal >= 0),
    record_id      TEXT NOT NULL CHECK (
        length(record_id) = 68
        AND substr(record_id, 1, 4) = 'mem_'
        AND substr(record_id, 5) NOT GLOB '*[^0-9a-f]*'
    ),
    incarnation_id TEXT NOT NULL CHECK (
        length(incarnation_id) = 64
        AND incarnation_id NOT GLOB '*[^0-9a-f]*'
    ),
    PRIMARY KEY (request_id, record_id),
    UNIQUE (request_id, ordinal)
)
"""


_MARKERS_DDL = """
CREATE TABLE erasure_markers (
    fingerprint TEXT PRIMARY KEY CHECK (
        length(fingerprint) = 64
        AND fingerprint NOT GLOB '*[^0-9a-f]*'
    ),
    comparison_family_id TEXT REFERENCES erasure_comparison_families(family_id),
    origin TEXT NOT NULL DEFAULT 'forget' CHECK (origin IN ('forget', 'correction_cancel')),
    instance_commitment TEXT CHECK (instance_commitment IS NULL OR (
        length(instance_commitment) = 64 AND instance_commitment NOT GLOB '*[^0-9a-f]*'
    )),
    marker_kind   TEXT NOT NULL CHECK (
        marker_kind IN ('incarnation', 'identity')
    ),
    generation   INTEGER NOT NULL CHECK (generation > 0),
    committed_at TEXT,
    request_id   TEXT NOT NULL CHECK (
        (origin = 'forget' AND committed_at IS NOT NULL AND comparison_family_id IS NOT NULL AND length(request_id) = 35
        AND substr(request_id, 1, 3) = 'fg_'
        AND substr(request_id, 4) NOT GLOB '*[^0-9a-f]*')
        OR (origin = 'correction_cancel' AND committed_at IS NULL AND comparison_family_id IS NULL
            AND marker_kind = 'incarnation' AND fingerprint = instance_commitment)
    )
)
"""


_FAMILIES_DDL = """
CREATE TABLE erasure_comparison_families (
    family_id TEXT PRIMARY KEY CHECK (
        length(family_id) = 64 AND family_id NOT GLOB '*[^0-9a-f]*'
    ),
    comparison_key BLOB NOT NULL CHECK (typeof(comparison_key) = 'blob' AND length(comparison_key) = 32)
)
"""


_CANCELLATIONS_DDL = """
CREATE TABLE correction_cancellations (
    correction_id TEXT PRIMARY KEY,
    commitment TEXT NOT NULL,
    descriptor TEXT NOT NULL,
    generation INTEGER NOT NULL CHECK (generation > 0),
    updated_generation INTEGER NOT NULL CHECK (updated_generation >= generation),
    completed_at TEXT
)
"""


_SUCCESSIONS_DDL = """
CREATE TABLE erasure_successions (
    fingerprint TEXT PRIMARY KEY REFERENCES erasure_markers(fingerprint),
    state TEXT NOT NULL CHECK (state IN ('successor', 'terminal', 'unavailable', 'derived')),
    target_id TEXT,
    target_incarnation_id TEXT,
    generation INTEGER NOT NULL CHECK (generation > 0),
    dependencies TEXT NOT NULL,
    CHECK ((state = 'successor' AND target_id IS NOT NULL AND target_incarnation_id IS NOT NULL)
        OR (state != 'successor' AND target_id IS NULL AND target_incarnation_id IS NULL))
)
"""


_INDEX_DDL = (
    'CREATE INDEX idx_erasure_requests_due '
    'ON erasure_requests(status, execute_after, request_id)',
    'CREATE UNIQUE INDEX idx_erasure_requests_generation '
    'ON erasure_requests(generation)',
    'CREATE INDEX idx_erasure_items_request '
    'ON erasure_request_items(request_id, ordinal)',
    'CREATE INDEX idx_erasure_items_target '
    'ON erasure_request_items(record_id, incarnation_id, request_id)',
    'CREATE INDEX idx_erasure_markers_generation '
    'ON erasure_markers(generation, marker_kind, fingerprint)',
    'CREATE INDEX idx_erasure_successions_target '
    'ON erasure_successions(target_id, target_incarnation_id)',
)


_TABLE_DDL = {
    'erasure_meta': _META_DDL,
    'erasure_requests': _REQUESTS_DDL,
    'erasure_request_items': _ITEMS_DDL,
    'erasure_comparison_families': _FAMILIES_DDL,
    'erasure_markers': _MARKERS_DDL,
    'erasure_successions': _SUCCESSIONS_DDL,
    'correction_cancellations': _CANCELLATIONS_DDL,
}


_INDEX_NAMES = frozenset(
    statement.split(' ON ', 1)[0].rsplit(' ', 1)[-1]
    for statement in _INDEX_DDL
)


def provision(conn: Any) -> None:
    require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
    conn.execute('BEGIN IMMEDIATE')
    try:
        if conn.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone():
            validate(conn)
            conn.commit()
            return
        from daecore.testing.crashpoints import crashpoint

        crashpoint('erasure-before-initial-schema')
        for ddl in _TABLE_DDL.values():
            conn.execute(ddl)
        for ddl in _INDEX_DDL:
            conn.execute(ddl)
        conn.executemany(
            'INSERT INTO erasure_meta(key, value) VALUES (?, ?)',
            (
                ('schema_version', str(ERASURE_LEDGER_SCHEMA_VERSION)),
                ('generation', '0'),
                ('marker_count', '0'),
                ('incarnation_marker_count', '0'),
                ('identity_marker_count', '0'),
                ('comparison_family_count', '0'),
                ('cancellation_count', '0'),
            ),
        )
        validate(conn)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


@dataclass(frozen=True)
class _Inventory:
    generation: int
    markers: int
    incarnations: int
    identities: int
    families: int
    cancellations: int


def _validate_layout(conn):
    objects = conn.execute(
        "SELECT type, name, sql FROM sqlite_master "
        "WHERE name NOT LIKE 'sqlite_%'"
    ).fetchall()
    tables = {str(row[1]): row[2] for row in objects if row[0] == 'table'}
    indexes = {str(row[1]) for row in objects if row[0] == 'index'}
    triggers = {str(row[1]) for row in objects if row[0] == 'trigger'}
    views = {str(row[1]) for row in objects if row[0] == 'view'}
    if 'erasure_meta' not in tables:
        raise ErasureAuthorityError(
            'the erasure ledger table inventory does not match the current '
            'contract'
        )
    # Read the stamp before comparing DDL so an exact-version refusal is
    # actionable instead of surfacing as an opaque table-contract mismatch.
    # This runtime never interprets predecessor or future rows.
    try:
        schema_row = conn.execute(
            "SELECT value FROM erasure_meta WHERE key = 'schema_version'"
        ).fetchone()
    except Exception as exc:
        raise ErasureAuthorityError(
            'the erasure ledger schema version cannot be read'
        ) from exc
    if schema_row is None:
        raise ErasureAuthorityError(
            'the erasure ledger schema version is missing'
        )
    schema_stamp = str(schema_row[0])
    if schema_stamp != str(ERASURE_LEDGER_SCHEMA_VERSION):
        raise ErasureAuthorityError(
            f'the erasure ledger schema version {schema_stamp!r} is not '
            f'the supported version {ERASURE_LEDGER_SCHEMA_VERSION}.'
            ' This runtime does not convert or interpret predecessor '
            'ledgers. This pre-release state cannot be upgraded by this '
            'build; continue with the runtime that owns this ledger and '
            'do not delete or edit it. The ledger was left unchanged.'
        )
    if set(tables) != set(_TABLE_DDL):
        raise ErasureAuthorityError('the erasure ledger table inventory does not match the current contract')
    if indexes != _INDEX_NAMES:
        raise ErasureAuthorityError(
            'the erasure ledger index inventory does not match the current '
            'contract'
        )
    if triggers or views:
        raise ErasureAuthorityError(
            'the erasure ledger contains unsupported triggers or views'
        )
    for name, expected in _TABLE_DDL.items():
        actual = str(tables[name] or '')
        try:
            matches = sql_contract_tokens(actual) == sql_contract_tokens(expected)
        except ValueError:
            matches = False
        if not matches:
            raise ErasureAuthorityError(
                f'the erasure ledger table {name!r} does not match the '
                'current checked contract'
            )


def _read_inventory(conn):
    meta = {
        str(row[0]): str(row[1])
        for row in conn.execute('SELECT key, value FROM erasure_meta')
    }
    if set(meta) != {
        'schema_version',
        'generation',
        'marker_count',
        'incarnation_marker_count',
        'identity_marker_count',
        'comparison_family_count',
        'cancellation_count',
    }:
        raise ErasureAuthorityError(
            'the erasure ledger metadata inventory is incomplete or unknown'
        )
    if meta['schema_version'] != str(ERASURE_LEDGER_SCHEMA_VERSION):
        raise ErasureAuthorityError(
            f'the erasure ledger schema version {meta["schema_version"]!r} '
            f'is not the supported version {ERASURE_LEDGER_SCHEMA_VERSION}'
        )
    try:
        generation = int(meta['generation'])
        declared_count = int(meta['marker_count'])
        declared_incarnations = int(meta['incarnation_marker_count'])
        declared_identities = int(meta['identity_marker_count'])
        declared_families = int(meta['comparison_family_count'])
        declared_cancellations = int(meta['cancellation_count'])
    except ValueError as exc:
        raise ErasureAuthorityError(
            'the erasure ledger generation metadata is malformed'
        ) from exc
    if any(
        value < 0
        for value in (
            generation,
            declared_count,
            declared_incarnations,
            declared_identities,
            declared_families,
            declared_cancellations,
        )
    ):
        raise ErasureAuthorityError(
            'the erasure ledger generation metadata cannot be negative'
        )
    return _Inventory(generation, declared_count, declared_incarnations,
                      declared_identities, declared_families, declared_cancellations)


def _validate_marker_total(conn, inventory: _Inventory):
    actual_count = int(
        conn.execute('SELECT COUNT(*) FROM erasure_markers').fetchone()[0]
    )
    if actual_count != inventory.markers:
        raise ErasureAuthorityError(
            'the erasure ledger marker count does not match its sealed '
            'high-water value'
        )


def _validate_families(conn, inventory: _Inventory):
    families = {str(row[0]): bytes(row[1]) for row in conn.execute(
        'SELECT family_id, comparison_key FROM erasure_comparison_families',
    )}
    if len(families) != inventory.families or any(
        identity != comparison_family_id(key) for identity, key in families.items()
    ):
        raise ErasureAuthorityError('the exclusion comparison families do not match their sealed inventory')
    referenced_families = {str(row[0]) for row in conn.execute(
        'SELECT comparison_family_id FROM erasure_markers WHERE comparison_family_id IS NOT NULL '
        'UNION SELECT comparison_family_id FROM erasure_requests',
    )}
    if referenced_families != families.keys():
        raise ErasureAuthorityError('exclusion markers and comparison families do not match')


def _validate_marker_kinds(conn, inventory: _Inventory):
    actual_by_kind = {
        str(row[0]): int(row[1])
        for row in conn.execute(
            'SELECT marker_kind, COUNT(*) FROM erasure_markers '
            'GROUP BY marker_kind'
        )
    }
    if (
        actual_by_kind.get(MARKER_INCARNATION, 0) != inventory.incarnations
        or actual_by_kind.get(MARKER_IDENTITY, 0) != inventory.identities
        or inventory.incarnations + inventory.identities != inventory.markers
    ):
        raise ErasureAuthorityError(
            'the erasure ledger marker-kind counts do not match their '
            'sealed high-water values'
        )


def _validate_generation(conn, inventory: _Inventory):
    max_marker_generation = conn.execute(
        'SELECT MAX(value) FROM (SELECT COALESCE(MAX(generation), 0) AS value FROM erasure_markers '
        'UNION ALL SELECT COALESCE(MAX(generation), 0) FROM erasure_successions '
        'UNION ALL SELECT COALESCE(MAX(updated_generation), 0) FROM correction_cancellations)'
    ).fetchone()[0]
    if int(max_marker_generation) != inventory.generation:
        raise ErasureAuthorityError(
            'the erasure ledger marker generation does not match its '
            'sealed high-water value'
        )


def _validate_requests(conn):
    requests = {
        request.request_id: request
        for request in (
            request_from_row(row)
            for row in conn.execute('SELECT * FROM erasure_requests')
        )
    }
    orphan_items = int(conn.execute(
        'SELECT COUNT(*) FROM erasure_request_items AS item '
        'LEFT JOIN erasure_requests AS request '
        'ON request.request_id = item.request_id '
        'WHERE request.request_id IS NULL'
    ).fetchone()[0])
    if orphan_items:
        raise ErasureAuthorityError(
            'the erasure ledger contains request items without a request'
        )
    item_counts = {
        str(row[0]): int(row[1])
        for row in conn.execute(
            'SELECT request_id, COUNT(*) FROM erasure_request_items '
            'GROUP BY request_id'
        )
    }
    request_families = {str(row[0]): str(row[1]) for row in conn.execute(
        'SELECT request_id, comparison_family_id FROM erasure_requests',
    )}
    validate_request_markers(
        ((request, request_families[request.request_id]) for request in requests.values()),
        ((str(row[0]), str(row[1]), int(row[2]), str(row[3])) for row in conn.execute(
            'SELECT comparison_family_id,request_id,generation,marker_kind FROM erasure_markers',
        )),
    )
    for request in requests.values():
        items = item_counts.get(request.request_id, 0)
        if request.status in {'pending', 'executing'}:
            if items != request.record_count:
                raise ErasureAuthorityError(
                    f'forget request {request.request_id} does not retain '
                    'its exact approved target set'
                )
        elif items:
            raise ErasureAuthorityError(
                f'closed forget request {request.request_id} still carries '
                'raw target identities'
            )


def _validate_routes(conn, inventory: _Inventory):
    routes = conn.execute(
        'SELECT r.state, r.target_id, r.target_incarnation_id, r.generation, m.marker_kind, m.generation '
        'FROM erasure_successions r LEFT JOIN erasure_markers m ON m.fingerprint=r.fingerprint',
    ).fetchall()
    if len(routes) != inventory.incarnations:
        raise ErasureAuthorityError('permanent erasure is missing its surviving succession proof')
    for state, target_id, incarnation, route_generation, kind, marker_generation in routes:
        try:
            if state != 'derived':
                SuccessionEndpoint(state, target_id, incarnation)
        except (TypeError, ValueError) as exc:
            raise ErasureAuthorityError('a permanent succession proof is invalid') from exc
        if kind != MARKER_INCARNATION or not marker_generation <= route_generation <= inventory.generation:
            raise ErasureAuthorityError('a surviving succession proof has invalid authority ownership')


def _validate_commit_times(conn):
    for row in conn.execute(
        'SELECT committed_at FROM erasure_markers WHERE committed_at IS NOT NULL'
    ):
        strict_time(row[0], field='marker committed_at')


def _validate_exclusion_dependencies(conn, inventory: _Inventory):
    try:
        exclusions = raw_exclusions(conn)
        normalized = exclusions.normalized()
        if exclusions.proofs != normalized.proofs or exclusions.cancellations != normalized.cancellations:
            raise ValueError('an erased raw route has not been minimized')
        if len(exclusions.cancellations) != inventory.cancellations:
            raise ValueError('the cancellation count disagrees with its sealed inventory')
        for row in conn.execute('SELECT correction_id,generation,updated_generation,completed_at FROM correction_cancellations'):
            if not 0 < row[1] <= row[2] <= inventory.generation:
                raise ValueError('a cancellation has invalid authority generation')
            if row[3] is not None:
                strict_time(row[3], field='cancellation completion')
    except (ValueError, TypeError, KeyError) as exc:
        raise ErasureAuthorityError('the retained exclusion dependencies are invalid') from exc


def validate(conn: Any) -> None:
    """Check structure, sealed inventories and dependent rows in refusal order."""
    _validate_layout(conn)
    inventory = _read_inventory(conn)
    _validate_marker_total(conn, inventory)
    _validate_families(conn, inventory)
    _validate_marker_kinds(conn, inventory)
    _validate_generation(conn, inventory)
    _validate_requests(conn)
    _validate_routes(conn, inventory)
    _validate_commit_times(conn)
    _validate_exclusion_dependencies(conn, inventory)
    require_database_integrity(conn)
