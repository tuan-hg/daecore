"""Encrypted authority for delayed requests and permanent memory erasure.

One SQLCipher database owns the whole protocol: pending request targets,
deadlines, execution state, bounded completed receipts, and permanent
markers. No editable plaintext plan or journal participates in a decision.

Owned memory uses a content-derived public reference and a random durable
``incarnation_id``. An incarnation marker fingerprints both. Restoring the
historical row therefore remains refused, while deliberately remembering the
same content again mints a new incarnation and is admitted without comparing
clocks. A second, identity-only marker records that the reference itself was
forgotten, so memory that would be re-derived automatically from a surviving
native mirror -- by a continuity transfer -- is withheld rather than re-owned.

Every execution also advances one installation-wide generation. The canonical
store records the greatest generation it has applied; an older ledger cannot
masquerade as current merely because it happens to contain the same number of
distinct fingerprints.
"""
from __future__ import annotations

import hmac
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import exception_text, file_probe
from daecore.evidence_identity import EvidenceKind, require_canonical_kind
from daecore.memory.records.schema import format_time
from daecore.memory.records.succession import (
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
    compose_successions,
    reconcile_successions,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.paths import home as default_home
from daecore.sqlite_identity import read_snapshot, require_database_integrity, sql_contract_tokens
from daecore.time_utils import parse_time

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryRecord

ERASURE_LEDGER_SCHEMA_VERSION = 5
ERASURE_LEDGER_FILENAME = 'erasure.enc'
ERASURE_GENERATION_FLOOR_META_KEY = 'erasure_generation_floor'
ERASURE_REQUEST_ID_PATTERN = re.compile(r'fg_[0-9a-f]{32}')
CLOSED_REQUEST_RETENTION = 256
FORGET_DELAY = timedelta(hours=24)

# Two marker kinds share one table but remain structurally distinguishable. An
# incarnation marker refuses the exact stored record a restore or import could
# bring back. An identity marker records that this installation permanently
# forgot a content-derived identity at some incarnation; it is consulted only
# where memory would be re-derived automatically, so a deliberate ``remember``
# still mints an admissible new incarnation. Keeping the kind in the checked
# row contract lets validation prove that an identity marker never stands in
# for the exact-incarnation marker every approved target must seal.
_FINGERPRINT_DOMAIN = b'daecore-owned-erasure-incarnation-v1:'
_IDENTITY_DOMAIN = b'daecore-owned-erasure-identity-v1:'
_MARKER_INCARNATION = 'incarnation'
_MARKER_IDENTITY = 'identity'
_REQUEST_STATUSES = frozenset({'pending', 'undone', 'executing', 'completed'})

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
    marker_kind   TEXT NOT NULL CHECK (
        marker_kind IN ('incarnation', 'identity')
    ),
    generation   INTEGER NOT NULL CHECK (generation > 0),
    committed_at TEXT NOT NULL,
    request_id   TEXT NOT NULL CHECK (
        length(request_id) = 35
        AND substr(request_id, 1, 3) = 'fg_'
        AND substr(request_id, 4) NOT GLOB '*[^0-9a-f]*'
    )
)
"""

_SUCCESSIONS_DDL = """
CREATE TABLE erasure_successions (
    fingerprint TEXT PRIMARY KEY REFERENCES erasure_markers(fingerprint),
    state TEXT NOT NULL CHECK (state IN ('successor', 'terminal', 'unavailable')),
    target_id TEXT,
    target_incarnation_id TEXT,
    generation INTEGER NOT NULL CHECK (generation > 0),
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
    'erasure_markers': _MARKERS_DDL,
    'erasure_successions': _SUCCESSIONS_DDL,
}
_INDEX_NAMES = frozenset(
    statement.split(' ON ', 1)[0].rsplit(' ', 1)[-1]
    for statement in _INDEX_DDL
)


class ErasureAuthorityError(RuntimeError):
    """Erasure state cannot be proved; callers must fail closed."""


class ErasureRequestCollisionError(ErasureAuthorityError):
    """A freshly minted request id already exists."""


@dataclass(frozen=True)
class ErasurePermission:
    """Durable authority admitted while the canonical writer still holds its view."""

    generation: int
    successions: tuple[tuple[str, SuccessionEndpoint], ...]
    excluded_successions: tuple[tuple[tuple[str, str], SuccessionEndpoint], ...] = ()

    def routes_for(self, targets: Iterable[tuple[str, str]]) -> dict[tuple[str, str], SuccessionEndpoint]:
        """Bind body cleanup and reference-only exclusions without conflating them."""
        routes = dict(self.excluded_successions)
        observed = dict(self.successions)
        routes.update({instance: observed[instance[0]] for instance in targets})
        return routes


@dataclass(frozen=True)
class ErasureTarget:
    record_id: str
    incarnation_id: str

    def __post_init__(self) -> None:
        require_canonical_kind(
            self.record_id,
            EvidenceKind.MEMORY,
            operation='permanent erasure target',
        )
        if re.fullmatch(r'[0-9a-f]{64}', self.incarnation_id) is None:
            raise ValueError(
                'erasure target incarnation must be 64 lowercase hex characters'
            )


@dataclass(frozen=True)
class ErasureRequest:
    request_id: str
    scope_kind: str
    scope_label: str | None
    record_count: int
    direct_match_count: int
    shared_origin_count: int | None
    quarantined_count: int
    unattributable_held_count: int
    status: str
    created_at: datetime
    execute_after: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    undone_at: datetime | None = None
    generation: int | None = None
    last_error: str | None = None

    @property
    def scope(self) -> dict[str, str]:
        if self.scope_kind == 'all':
            return {'kind': 'all'}
        if self.scope_kind == 'record':
            return {'kind': 'record', 'reference': str(self.scope_label)}
        if self.scope_kind == 'filter':
            return {'kind': 'filter', 'state': str(self.scope_label)}
        return {
            'kind': 'workspace',
            'workspace_label': str(self.scope_label),
        }

    @property
    def historical_count(self) -> int:
        return self.record_count - self.direct_match_count


@dataclass(frozen=True)
class ErasureAdmissionResult:
    admitted: tuple[Any, ...]
    refused: tuple[str, ...]


def daecore_home_for(config) -> Path:
    memory_root = getattr(config, 'memory_root', None)
    if memory_root is not None:
        return Path(memory_root).parent
    return default_home()


def erasure_ledger_path(home: Path) -> Path:
    return Path(home) / ERASURE_LEDGER_FILENAME


def _resolve_master_key(config) -> bytes:
    from daecore.security.key_material import resolve_master

    try:
        return resolve_master(
            config=config,
            home=daecore_home_for(config),
        ).key
    except Exception as exc:
        raise ErasureAuthorityError(
            'the erasure authority cannot resolve the installation key '
            f'({exception_text.reason(exc)}); refusing to treat erasure state '
            'as empty'
        ) from exc


@lru_cache(maxsize=4)
def _fingerprint_key(master_key: bytes) -> bytes:
    from daecore.security.key_material import derive_erasure_fingerprint_key

    return derive_erasure_fingerprint_key(master_key)


def marker_fingerprint(
    master_key: bytes,
    record_id: str,
    incarnation_id: str,
) -> str:
    reference = require_canonical_kind(
        record_id,
        EvidenceKind.MEMORY,
        operation='permanent erasure',
    )
    if re.fullmatch(r'[0-9a-f]{64}', incarnation_id) is None:
        raise ValueError(
            'erasure marker incarnation must be 64 lowercase hex characters'
        )
    framed = (
        _FINGERPRINT_DOMAIN
        + reference.text.encode('ascii')
        + b':'
        + incarnation_id.encode('ascii')
    )
    return hmac.new(_fingerprint_key(master_key), framed, 'sha256').hexdigest()


def identity_fingerprint(master_key: bytes, record_id: str) -> str:
    reference = require_canonical_kind(
        record_id,
        EvidenceKind.MEMORY,
        operation='permanent erasure',
    )
    framed = _IDENTITY_DOMAIN + reference.text.encode('ascii')
    return hmac.new(_fingerprint_key(master_key), framed, 'sha256').hexdigest()


def _strict_time(value: Any, *, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ErasureAuthorityError(
            f'the erasure ledger has an unreadable {field} timestamp'
        )
    try:
        parsed = parse_time(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ErasureAuthorityError(
            f'the erasure ledger has an unreadable {field} timestamp'
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ErasureAuthorityError(
            f'the erasure ledger has a timezone-naive {field} timestamp'
        )
    return parsed


class ErasureAuthority:
    """One validated handle over ``erasure.enc``."""

    def __init__(self, *, conn: Any | None, master_key: bytes, path: Path) -> None:
        self._conn = conn
        self._master_key = master_key
        self._path = path

    @classmethod
    def open(
        cls,
        home: Path,
        *,
        master_key: bytes | None = None,
        key_config: Any | None = None,
        create: bool = False,
        read_only: bool = False,
        deadline: float | None = None,
    ) -> ErasureAuthority:
        if create and read_only:
            raise ValueError('a read-only erasure authority cannot be created')
        if deadline is not None and not read_only:
            raise ValueError('deadline requires a read-only erasure authority')
        path = erasure_ledger_path(home)
        if master_key is not None:
            key = master_key
        elif key_config is not None:
            key = _resolve_master_key(key_config)
        else:
            raise ErasureAuthorityError(
                'the erasure authority needs the master key or a key-resolving '
                'config'
            )
        exists = file_probe.path_exists(path)
        if not exists and not create:
            return cls(conn=None, master_key=key, path=path)
        if not exists:
            require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        from daecore.security.key_material import derive_erasure_ledger_key
        from daecore.storage.database import open_encrypted_db

        provision = False

        def admit_existing(connection):
            nonlocal provision
            provision = create and not connection.execute(
                'SELECT 1 FROM sqlite_master LIMIT 1',
            ).fetchone()
            if not provision:
                cls._validate(connection)

        try:
            if not read_only:
                path.parent.mkdir(parents=True, exist_ok=True)
            conn = open_encrypted_db(
                path,
                derive_erasure_ledger_key(key),
                mode='recovery-ro' if read_only else 'active',
                durability='full',
                before_write=None if read_only else admit_existing,
                deadline=deadline,
            )
        except Exception as exc:
            if isinstance(exc, ErasureAuthorityError):
                raise
            raise ErasureAuthorityError(
                f'the erasure ledger at {path} cannot be opened '
                f'({exception_text.reason(exc)}); refusing to treat erasure '
                'state as empty'
            ) from exc
        try:
            if provision:
                cls._provision(conn)
            elif read_only:
                with read_snapshot(conn):
                    cls._validate(conn)
        except BaseException as exc:
            conn.close()
            if not isinstance(exc, Exception) or isinstance(exc, ErasureAuthorityError):
                raise
            raise ErasureAuthorityError(
                f'the erasure ledger at {path} is unreadable '
                f'({exception_text.reason(exc)}); refusing to treat erasure '
                'state as empty'
            ) from exc
        return cls(conn=conn, master_key=key, path=path)

    @staticmethod
    def _provision(conn: Any) -> None:
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        conn.execute('BEGIN IMMEDIATE')
        try:
            if conn.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone():
                ErasureAuthority._validate(conn)
                conn.commit()
                return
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
                ),
            )
            ErasureAuthority._validate(conn)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    @staticmethod
    def _validate(conn: Any) -> None:
        objects = conn.execute(
            "SELECT type, name, sql FROM sqlite_master "
            "WHERE name NOT LIKE 'sqlite_%'"
        ).fetchall()
        tables = {str(row[1]): row[2] for row in objects if row[0] == 'table'}
        indexes = {str(row[1]) for row in objects if row[0] == 'index'}
        triggers = {str(row[1]) for row in objects if row[0] == 'trigger'}
        views = {str(row[1]) for row in objects if row[0] == 'view'}
        if set(tables) != set(_TABLE_DDL):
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
            )
        ):
            raise ErasureAuthorityError(
                'the erasure ledger generation metadata cannot be negative'
            )
        actual_count = int(
            conn.execute('SELECT COUNT(*) FROM erasure_markers').fetchone()[0]
        )
        if actual_count != declared_count:
            raise ErasureAuthorityError(
                'the erasure ledger marker count does not match its sealed '
                'high-water value'
            )
        actual_by_kind = {
            str(row[0]): int(row[1])
            for row in conn.execute(
                'SELECT marker_kind, COUNT(*) FROM erasure_markers '
                'GROUP BY marker_kind'
            )
        }
        if (
            actual_by_kind.get(_MARKER_INCARNATION, 0) != declared_incarnations
            or actual_by_kind.get(_MARKER_IDENTITY, 0) != declared_identities
            or declared_incarnations + declared_identities != declared_count
        ):
            raise ErasureAuthorityError(
                'the erasure ledger marker-kind counts do not match their '
                'sealed high-water values'
            )
        max_marker_generation = conn.execute(
            'SELECT MAX(value) FROM (SELECT COALESCE(MAX(generation), 0) AS value FROM erasure_markers '
            'UNION ALL SELECT COALESCE(MAX(generation), 0) FROM erasure_successions)'
        ).fetchone()[0]
        if int(max_marker_generation) != generation:
            raise ErasureAuthorityError(
                'the erasure ledger marker generation does not match its '
                'sealed high-water value'
            )
        requests = {
            request.request_id: request
            for request in (
                _request_from_row(row)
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
        marker_counts = {
            (str(row[0]), int(row[1]), str(row[2])): int(row[3])
            for row in conn.execute(
                'SELECT request_id, generation, marker_kind, COUNT(*) '
                'FROM erasure_markers GROUP BY request_id, generation, marker_kind'
            )
        }
        marker_generations: dict[str, set[int]] = {}
        for request_id, marker_generation, _marker_kind in marker_counts:
            marker_generations.setdefault(request_id, set()).add(marker_generation)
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
            if request.status in {'executing', 'completed'}:
                marker_generation = int(request.generation or 0)
                incarnation_count = marker_counts.get(
                    (request.request_id, marker_generation, _MARKER_INCARNATION),
                    0,
                )
                identity_count = marker_counts.get(
                    (request.request_id, marker_generation, _MARKER_IDENTITY),
                    0,
                )
                if incarnation_count != request.record_count:
                    raise ErasureAuthorityError(
                        f'forget request {request.request_id} does not own one '
                        'exact-incarnation marker per approved target'
                    )
                if not 0 <= identity_count <= request.record_count:
                    raise ErasureAuthorityError(
                        f'forget request {request.request_id} owns an invalid '
                        'number of identity markers'
                    )
                if marker_generations.get(request.request_id, set()) - {marker_generation}:
                    raise ErasureAuthorityError(
                        f'forget request {request.request_id} owns markers at '
                        'another generation'
                    )
            elif request.request_id in marker_generations:
                raise ErasureAuthorityError(
                    f'non-executing forget request {request.request_id} owns '
                    'permanent markers'
                )
        routes = conn.execute(
            'SELECT r.state, r.target_id, r.target_incarnation_id, r.generation, m.marker_kind, m.generation '
            'FROM erasure_successions r LEFT JOIN erasure_markers m ON m.fingerprint=r.fingerprint',
        ).fetchall()
        if len(routes) != declared_incarnations:
            raise ErasureAuthorityError('permanent erasure is missing its surviving succession proof')
        for state, target_id, incarnation, route_generation, kind, marker_generation in routes:
            try:
                SuccessionEndpoint(state, target_id, incarnation)
            except (TypeError, ValueError) as exc:
                raise ErasureAuthorityError('a permanent succession proof is invalid') from exc
            if kind != _MARKER_INCARNATION or not marker_generation <= route_generation <= generation:
                raise ErasureAuthorityError('a surviving succession proof has invalid authority ownership')
        for row in conn.execute(
            'SELECT committed_at FROM erasure_markers'
        ):
            _strict_time(row[0], field='marker committed_at')
        require_database_integrity(conn)

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def __enter__(self) -> ErasureAuthority:
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()

    @property
    def ledger_exists(self) -> bool:
        return self._conn is not None

    def generation(self) -> int:
        if self._conn is None:
            return 0
        return int(self._meta_value('generation'))

    def marker_count(self) -> int:
        """Total opaque marker rows, not the number of forgotten records.

        One completed target owns an exact-incarnation row and may also own an
        identity-only conversion fence. Backup and uninstall use this value as
        a byte-state/preimage proof, so counting both kinds is intentional.
        """
        if self._conn is None:
            return 0
        return int(self._meta_value('marker_count'))

    def _meta_value(self, key: str) -> str:
        row = self._conn.execute(
            'SELECT value FROM erasure_meta WHERE key = ?', (key,),
        ).fetchone()
        if row is None:
            raise ErasureAuthorityError(
                f'the erasure ledger metadata key {key!r} is missing'
            )
        return str(row[0])

    def markers(self) -> dict[str, int]:
        if self._conn is None:
            return {}
        return {
            str(row[0]): int(row[1])
            for row in self._conn.execute(
                'SELECT fingerprint, generation FROM erasure_markers'
            )
        }

    def _read_successions(self) -> dict[str, SuccessionEndpoint]:
        if self._conn is None:
            return {}
        return {
            str(row[0]): SuccessionEndpoint(row[1], row[2], row[3])
            for row in self._conn.execute(
                'SELECT fingerprint, state, target_id, target_incarnation_id FROM erasure_successions',
            )
        }

    def succession_routes(self) -> dict[str, SuccessionEndpoint]:
        routes = self._read_successions()
        if routes != compose_successions(routes, lambda identity, incarnation: marker_fingerprint(
            self._master_key, identity, incarnation,
        )):
            raise ErasureAuthorityError('surviving succession still references an excluded instance')
        return routes

    def successions_for(self, targets: Iterable[ErasureTarget]) -> dict[str, SuccessionEndpoint]:
        routes = self.succession_routes()
        return {target.record_id: routes[key] for target in targets
                if (key := marker_fingerprint(self._master_key, target.record_id, target.incarnation_id)) in routes}

    def _write_successions(self, targets, successions, *, generation):
        for target in targets:
            endpoint = successions.get(target.record_id, UNAVAILABLE_SUCCESSION).as_proof()
            self._conn.execute(
                'INSERT INTO erasure_successions(fingerprint,state,target_id,target_incarnation_id,generation) '
                'VALUES (?,?,?,?,?)',
                (marker_fingerprint(self._master_key, target.record_id, target.incarnation_id),
                 endpoint.state, endpoint.target_id, endpoint.target_incarnation_id, generation),
            )
        self._compose_successions(generation=generation)

    def _compose_successions(self, *, generation):
        routes = self._read_successions()
        composed = compose_successions(routes, lambda identity, incarnation: marker_fingerprint(
            self._master_key, identity, incarnation,
        ))
        for fingerprint, endpoint in composed.items():
            if endpoint != routes[fingerprint]:
                self._conn.execute(
                    'UPDATE erasure_successions SET state=?,target_id=?,target_incarnation_id=?,generation=? '
                    'WHERE fingerprint=?',
                    (endpoint.state, endpoint.target_id, endpoint.target_incarnation_id, generation, fingerprint),
                )

    def permission_for(
        self, targets: Iterable[ErasureTarget], observed: dict[str, SuccessionEndpoint],
        *, referenced_instances: Iterable[tuple[str, str]] = (),
    ) -> ErasurePermission:
        """Seal recovered routing and its generation in one authority transaction."""
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        targets = tuple(targets)
        referenced_instances = tuple(referenced_instances)

        def permission(generation, merged):
            proofs = self.succession_routes()
            excluded = tuple((instance, proofs[key]) for instance in referenced_instances
                             if (key := marker_fingerprint(self._master_key, *instance)) in proofs)
            return ErasurePermission(generation, tuple(merged.items()), excluded)

        self._conn.execute('BEGIN IMMEDIATE')
        try:
            # An older view may still point through another excluded instance.
            # Resolve that endpoint before treating it as a competing route.
            routes = self.succession_routes()
            inputs = {f'observed:{identity}': endpoint for identity, endpoint in observed.items()}
            composed = compose_successions({**routes, **inputs}, lambda identity, incarnation: marker_fingerprint(
                self._master_key, identity, incarnation,
            ))
            observed = {identity: composed[f'observed:{identity}'] for identity in observed}
            retained = self.successions_for(targets)
            merged = reconcile_successions(observed, retained)
            changes = {marker_fingerprint(self._master_key, target.record_id, target.incarnation_id): merged[target.record_id]
                       for target in targets if target.record_id in merged and target.record_id in retained
                       and retained[target.record_id].state == 'terminal'
                       and merged[target.record_id].state == 'successor'}
            generation = self.generation()
            if not changes:
                admitted = permission(generation, merged)
                self._conn.rollback()
                return admitted
            generation += 1
            for fingerprint, endpoint in changes.items():
                self._conn.execute(
                    'UPDATE erasure_successions SET state=?,target_id=?,target_incarnation_id=?,generation=? '
                    'WHERE fingerprint=?',
                    (endpoint.state, endpoint.target_id, endpoint.target_incarnation_id, generation, fingerprint),
                )
            self._compose_successions(generation=generation)
            self._conn.execute("UPDATE erasure_meta SET value=? WHERE key='generation'", (str(generation),))
            merged = reconcile_successions(observed, self.successions_for(targets))
            admitted = permission(generation, merged)
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        return admitted

    def requests(self, *, include_closed: bool = False) -> list[ErasureRequest]:
        if self._conn is None:
            return []
        where = '' if include_closed else "WHERE status IN ('pending', 'executing')"
        return [
            _request_from_row(row)
            for row in self._conn.execute(
                'SELECT * FROM erasure_requests '
                f'{where} ORDER BY created_at, request_id'
            )
        ]

    def request(self, request_id: str) -> ErasureRequest:
        _validate_request_id(request_id)
        if self._conn is None:
            raise ErasureAuthorityError(f'no forget request matches {request_id}')
        row = self._conn.execute(
            'SELECT * FROM erasure_requests WHERE request_id = ?',
            (request_id,),
        ).fetchone()
        if row is None:
            raise ErasureAuthorityError(f'no forget request matches {request_id}')
        return _request_from_row(row)

    def targets(self, request_id: str) -> tuple[ErasureTarget, ...]:
        _validate_request_id(request_id)
        if self._conn is None:
            return ()
        return tuple(
            ErasureTarget(str(row[0]), str(row[1]))
            for row in self._conn.execute(
                'SELECT record_id, incarnation_id FROM erasure_request_items '
                'WHERE request_id = ? ORDER BY ordinal',
                (request_id,),
            )
        )

    def require_available(self, targets: Iterable[ErasureTarget]) -> None:
        """Refuse a second request for any exact incarnation already pending or executing."""
        if self._conn is None:
            return
        ordered = tuple(targets)
        for offset in range(0, len(ordered), 400):
            batch = ordered[offset:offset + 400]
            overlapping = self._conn.execute(
                'SELECT item.record_id, existing.request_id '
                'FROM erasure_request_items AS item '
                'JOIN erasure_requests AS existing '
                'ON existing.request_id = item.request_id '
                "WHERE existing.status IN ('pending', 'executing') "
                'AND ('
                + ' OR '.join(
                    '(item.record_id = ? AND item.incarnation_id = ?)'
                    for _target in batch
                )
                + ') LIMIT 1',
                tuple(
                    value
                    for target in batch
                    for value in (target.record_id, target.incarnation_id)
                ),
            ).fetchone()
            if overlapping is not None:
                raise ErasureAuthorityError(
                    f'forget request {overlapping[1]} already owns the '
                    f'approved target {overlapping[0]}'
                )

    def create_request(
        self,
        request: ErasureRequest,
        targets: Iterable[ErasureTarget],
    ) -> None:
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        if self._conn is None:
            raise ErasureAuthorityError('the erasure ledger is not open for writing')
        _validate_request(request)
        ordered = tuple(targets)
        if len(ordered) != request.record_count or not ordered:
            raise ValueError('forget request count does not match its exact targets')
        if len({target.record_id for target in ordered}) != len(ordered):
            raise ValueError('forget request contains duplicate record targets')
        self._conn.execute('BEGIN IMMEDIATE')
        try:
            if self._conn.execute(
                'SELECT 1 FROM erasure_requests WHERE request_id = ?',
                (request.request_id,),
            ).fetchone() is not None:
                raise ErasureRequestCollisionError(
                    f'forget request id collision: {request.request_id}'
                )
            self.require_available(ordered)
            self._conn.execute(
                'INSERT INTO erasure_requests('
                'request_id, scope_kind, scope_label, record_count, direct_match_count, shared_origin_count, '
                'quarantined_count, unattributable_held_count, status, '
                'created_at, execute_after, started_at, completed_at, undone_at, '
                'generation, last_error) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                _request_row(request),
            )
            self._conn.executemany(
                'INSERT INTO erasure_request_items('
                'request_id, ordinal, record_id, incarnation_id) '
                'VALUES (?, ?, ?, ?)',
                [
                    (request.request_id, ordinal, target.record_id, target.incarnation_id)
                    for ordinal, target in enumerate(ordered)
                ],
            )
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    def undo_request(self, request_id: str, *, at: datetime) -> ErasureRequest:
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        target = self.request(request_id)
        if target.status == 'undone':
            return target
        if target.status == 'executing':
            raise ErasureAuthorityError(
                f'{request_id} can no longer be undone: execution has begun'
            )
        if target.status == 'completed':
            raise ErasureAuthorityError(
                f'{request_id} was already executed and permanent erasure '
                'cannot be undone'
            )
        self._conn.execute('BEGIN IMMEDIATE')
        try:
            cursor = self._conn.execute(
                "UPDATE erasure_requests SET status = 'undone', undone_at = ?, "
                "last_error = NULL WHERE request_id = ? AND status = 'pending'",
                (format_time(at), request_id),
            )
            if cursor.rowcount != 1:
                raise ErasureAuthorityError(
                    f'{request_id} changed while undo was being applied; retry'
                )
            self._conn.execute(
                'DELETE FROM erasure_request_items WHERE request_id = ?',
                (request_id,),
            )
            self._prune_closed_core(protected_request_id=request_id)
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        return self.request(request_id)

    def due_requests(self, *, at: datetime) -> list[ErasureRequest]:
        if self._conn is None:
            return []
        out: list[ErasureRequest] = []
        for request in self.requests():
            if request.status == 'executing' or (
                request.status == 'pending'
                and request.created_at <= at
                and request.execute_after <= at
            ):
                out.append(request)
        return out

    def begin_execution(
        self,
        request_id: str,
        *,
        at: datetime,
        successions: dict[str, SuccessionEndpoint] | None = None,
    ) -> tuple[ErasureRequest, tuple[ErasureTarget, ...]]:
        """Atomically cross the irreversible boundary for one request."""

        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        request = self.request(request_id)
        targets = self.targets(request_id)
        if request.status == 'executing':
            if not targets:
                raise ErasureAuthorityError(
                    f'executing request {request_id} has no durable targets'
                )
            return request, targets
        if request.status != 'pending':
            raise ErasureAuthorityError(
                f'forget request {request_id} is {request.status}, not pending'
            )
        if request.created_at > at or request.execute_after > at:
            raise ErasureAuthorityError(
                f'forget request {request_id} has not reached its fixed deadline'
            )
        if len(targets) != request.record_count:
            raise ErasureAuthorityError(
                f'forget request {request_id} target set is incomplete'
            )
        self._conn.execute('BEGIN IMMEDIATE')
        try:
            generation = int(self._meta_value('generation')) + 1
            cursor = self._conn.execute(
                "UPDATE erasure_requests SET status = 'executing', "
                "started_at = ?, generation = ?, last_error = NULL "
                "WHERE request_id = ? AND status = 'pending'",
                (format_time(at), generation, request_id),
            )
            if cursor.rowcount != 1:
                raise ErasureAuthorityError(
                    f'forget request {request_id} changed before execution; retry'
                )
            inserted = 0
            identities = 0
            for target in targets:
                cursor = self._conn.execute(
                    'INSERT OR IGNORE INTO erasure_markers('
                    'fingerprint, marker_kind, generation, committed_at, request_id) '
                    'VALUES (?, ?, ?, ?, ?)',
                    (
                        marker_fingerprint(
                            self._master_key,
                            target.record_id,
                            target.incarnation_id,
                        ),
                        _MARKER_INCARNATION,
                        generation,
                        format_time(at),
                        request_id,
                    ),
                )
                inserted += max(0, cursor.rowcount)
                # The identity marker is idempotent: forgetting the same
                # content again at a later incarnation seals nothing new.
                cursor = self._conn.execute(
                    'INSERT OR IGNORE INTO erasure_markers('
                    'fingerprint, marker_kind, generation, committed_at, request_id) '
                    'VALUES (?, ?, ?, ?, ?)',
                    (
                        identity_fingerprint(self._master_key, target.record_id),
                        _MARKER_IDENTITY,
                        generation,
                        format_time(at),
                        request_id,
                    ),
                )
                identities += max(0, cursor.rowcount)
            if inserted != len(targets):
                raise ErasureAuthorityError(
                    f'forget request {request_id} could not seal one permanent '
                    'marker per approved target'
                )
            self._write_successions(targets, successions or {}, generation=generation)
            self._conn.execute(
                "UPDATE erasure_meta SET value = ? WHERE key = 'generation'",
                (str(generation),),
            )
            self._conn.execute(
                "UPDATE erasure_meta SET value = CAST(value AS INTEGER) + ? "
                "WHERE key = 'marker_count'",
                (inserted + identities,),
            )
            self._conn.execute(
                "UPDATE erasure_meta SET value = CAST(value AS INTEGER) + ? "
                "WHERE key = 'incarnation_marker_count'",
                (inserted,),
            )
            self._conn.execute(
                "UPDATE erasure_meta SET value = CAST(value AS INTEGER) + ? "
                "WHERE key = 'identity_marker_count'",
                (identities,),
            )
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        return self.request(request_id), targets

    def complete_request(self, request_id: str, *, at: datetime) -> ErasureRequest:
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        self._conn.execute('BEGIN IMMEDIATE')
        try:
            existing = self.request(request_id)
            if existing.status == 'completed':
                self._conn.rollback()
                return existing
            if existing.started_at is not None and at < existing.started_at:
                raise ErasureAuthorityError('forget request completion precedes execution')
            cursor = self._conn.execute(
                "UPDATE erasure_requests SET status = 'completed', "
                "completed_at = ?, last_error = NULL "
                "WHERE request_id = ? AND status = 'executing'",
                (format_time(at), request_id),
            )
            if cursor.rowcount != 1:
                raise ErasureAuthorityError(
                    f'forget request {request_id} is not executing'
                )
            self._conn.execute(
                'DELETE FROM erasure_request_items WHERE request_id = ?',
                (request_id,),
            )
            self._prune_closed_core(protected_request_id=request_id)
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        return self.request(request_id)

    def set_request_error(self, request_id: str, exc: BaseException) -> None:
        if self._conn is None:
            return
        detail = exception_text.reason(exc)[:1000]
        self._conn.execute(
            'UPDATE erasure_requests SET last_error = ? WHERE request_id = ?',
            (detail, request_id),
        )
        self._conn.commit()

    def _prune_closed_core(self, *, protected_request_id: str) -> None:
        self._conn.execute(
            'DELETE FROM erasure_requests WHERE request_id IN ('
            'SELECT request_id FROM erasure_requests '
            "WHERE status IN ('completed', 'undone') "
            'AND request_id <> ? '
            'ORDER BY COALESCE(completed_at, undone_at) DESC, request_id DESC '
            'LIMIT -1 OFFSET ?)',
            (protected_request_id, CLOSED_REQUEST_RETENTION - 1),
        )


def validate_existing_erasure_authority(
    config,
    *,
    master_key: bytes | None = None,
) -> None:
    """Fail before activation when this runtime cannot read durable erasure state.

    An absent ledger is the valid never-erased state and must not resolve key
    material or create a file.  A present ledger is opened read-only through
    the same full validator every erasure consumer trusts.  This is a
    compatibility refusal, not a predecessor reader or conversion path.
    """
    authority_home = daecore_home_for(config)
    path = erasure_ledger_path(authority_home)
    try:
        path.stat()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise ErasureAuthorityError(
            f'the erasure ledger cannot be inspected: {path}: {exc}'
        ) from exc
    key_args = (
        {'master_key': master_key}
        if master_key is not None
        else {'key_config': config}
    )
    with ErasureAuthority.open(authority_home, read_only=True, **key_args):
        return


class ErasureAdmissionSnapshot:
    def __init__(
        self,
        *,
        markers: set[str],
        master_key: bytes,
        generation: int,
        successions: dict[str, SuccessionEndpoint] | None = None,
    ) -> None:
        self._markers = markers
        self._master_key = master_key
        self.generation = generation
        self._successions = dict(successions or {})

    def successions_for(self, targets: dict[str, str]) -> dict[str, SuccessionEndpoint]:
        return {identity: self._successions[key] for identity, incarnation in targets.items()
                if (key := marker_fingerprint(self._master_key, identity, incarnation)) in self._successions}

    @property
    def marker_count(self) -> int:
        """Total marker rows available to the admission predicates below."""
        return len(self._markers)

    def is_refused(self, record_id: str, incarnation_id: str | None) -> bool:
        if not self._markers or not str(record_id).startswith(
            EvidenceKind.MEMORY.prefix
        ):
            return False
        if incarnation_id is None:
            return True
        try:
            fingerprint = marker_fingerprint(
                self._master_key, record_id, incarnation_id,
            )
        except (TypeError, ValueError):
            return True
        return fingerprint in self._markers

    def is_identity_refused(self, record_id: str) -> bool:
        """Whether this installation permanently forgot ``record_id`` at any incarnation.

        Consulted only where memory would be re-derived automatically -- a
        continuity transfer turning a native mirror of forgotten text back into
        owned memory. A deliberate ``remember`` of the same content still mints
        an admissible new incarnation and is never refused here.
        """
        if not self._markers or not str(record_id).startswith(
            EvidenceKind.MEMORY.prefix
        ):
            return False
        try:
            fingerprint = identity_fingerprint(self._master_key, record_id)
        except (TypeError, ValueError):
            return True
        return fingerprint in self._markers

    def filter_records(self, records: Iterable[MemoryRecord]) -> ErasureAdmissionResult:
        admitted: list[Any] = []
        refused: list[str] = []
        for record in records:
            if self.is_refused(record.id, getattr(record, 'incarnation_id', None)):
                refused.append(record.id)
            else:
                admitted.append(record)
        return ErasureAdmissionResult(tuple(admitted), tuple(refused))


def erasure_admission(
    home: Path,
    *,
    generation_floor: int,
    master_key: bytes | None = None,
    key_config: Any | None = None,
) -> ErasureAdmissionSnapshot:
    floor = max(0, int(generation_floor))
    path = erasure_ledger_path(home)
    if floor == 0 and not file_probe.path_exists(path):
        return ErasureAdmissionSnapshot(
            markers=set(), master_key=b'', generation=0,
        )
    with ErasureAuthority.open(
        home, master_key=master_key, key_config=key_config, read_only=True,
    ) as authority:
        if not authority.ledger_exists:
            if floor > 0:
                raise ErasureAuthorityError(
                    f'the canonical store proves erasure generation {floor} '
                    f'but the ledger at {path} is missing'
                )
            return ErasureAdmissionSnapshot(
                markers=set(), master_key=authority._master_key, generation=0,
            )
        with read_snapshot(authority._conn):
            generation = authority.generation()
            if generation < floor:
                raise ErasureAuthorityError(
                    f'the erasure ledger is at generation {generation}, but the '
                    f'canonical store proves generation {floor}; the ledger has '
                    'been rolled back or replaced'
                )
            return ErasureAdmissionSnapshot(
                markers=set(authority.markers()),
                master_key=authority._master_key,
                generation=generation,
                successions=authority.succession_routes(),
            )


def _validate_request_id(request_id: str) -> None:
    if ERASURE_REQUEST_ID_PATTERN.fullmatch(str(request_id)) is None:
        raise ErasureAuthorityError(f'invalid forget request id: {request_id!r}')


def _validate_request(request: ErasureRequest) -> None:
    _validate_request_id(request.request_id)
    if request.scope_kind not in {'record', 'workspace', 'filter', 'all'}:
        raise ErasureAuthorityError('forget request has an unknown scope')
    if request.scope_kind == 'all':
        if request.scope_label is not None:
            raise ErasureAuthorityError('all-memory scope cannot carry a label')
    elif not isinstance(request.scope_label, str) or not request.scope_label:
        raise ErasureAuthorityError('forget request scope label is missing')
    if request.scope_kind == 'filter' and request.scope_label not in {'current', 'retired', 'all'}:
        raise ErasureAuthorityError('filtered forget request has an unknown revision state')
    if request.status not in _REQUEST_STATUSES:
        raise ErasureAuthorityError('forget request has an unknown status')
    if request.record_count <= 0:
        raise ErasureAuthorityError('forget request must contain at least one record')
    if not 0 < request.direct_match_count <= request.record_count:
        raise ErasureAuthorityError('forget direct count does not fit its targets')
    if request.shared_origin_count is not None and not 0 <= request.shared_origin_count <= request.record_count:
        raise ErasureAuthorityError('forget shared count does not fit its targets')
    if request.execute_after - request.created_at != FORGET_DELAY:
        raise ErasureAuthorityError(
            'forget request does not carry the fixed 24-hour delay'
        )
    if request.status == 'pending' and any((
        request.started_at,
        request.completed_at,
        request.undone_at,
        request.generation,
    )):
        raise ErasureAuthorityError('pending forget request has terminal state')
    if request.status == 'undone' and (
        request.undone_at is None
        or request.started_at is not None
        or request.generation is not None
    ):
        raise ErasureAuthorityError('undone forget request state is inconsistent')
    if request.status in {'executing', 'completed'} and (
        request.started_at is None or request.generation is None
    ):
        raise ErasureAuthorityError('executing forget request lacks its generation')
    if (
        request.started_at is not None
        and request.started_at < request.execute_after
    ):
        raise ErasureAuthorityError(
            'forget request execution began before its fixed deadline'
        )
    if request.status == 'completed' and request.completed_at is None:
        raise ErasureAuthorityError('completed forget request lacks completion time')
    if (
        request.completed_at is not None
        and request.started_at is not None
        and request.completed_at < request.started_at
    ):
        raise ErasureAuthorityError(
            'forget request completion precedes execution'
        )


def _request_from_row(row: Any) -> ErasureRequest:
    request = ErasureRequest(
        request_id=str(row['request_id']),
        scope_kind=str(row['scope_kind']),
        scope_label=(None if row['scope_label'] is None else str(row['scope_label'])),
        record_count=int(row['record_count']),
        direct_match_count=int(row['direct_match_count']),
        shared_origin_count=(None if row['shared_origin_count'] is None else int(row['shared_origin_count'])),
        quarantined_count=int(row['quarantined_count']),
        unattributable_held_count=int(row['unattributable_held_count']),
        status=str(row['status']),
        created_at=_strict_time(row['created_at'], field='created_at'),
        execute_after=_strict_time(row['execute_after'], field='execute_after'),
        started_at=(
            None if row['started_at'] is None
            else _strict_time(row['started_at'], field='started_at')
        ),
        completed_at=(
            None if row['completed_at'] is None
            else _strict_time(row['completed_at'], field='completed_at')
        ),
        undone_at=(
            None if row['undone_at'] is None
            else _strict_time(row['undone_at'], field='undone_at')
        ),
        generation=(None if row['generation'] is None else int(row['generation'])),
        last_error=(None if row['last_error'] is None else str(row['last_error'])),
    )
    _validate_request(request)
    return request


def _request_row(request: ErasureRequest) -> tuple[Any, ...]:
    return (
        request.request_id,
        request.scope_kind,
        request.scope_label,
        request.record_count,
        request.direct_match_count,
        request.shared_origin_count,
        request.quarantined_count,
        request.unattributable_held_count,
        request.status,
        format_time(request.created_at),
        format_time(request.execute_after),
        format_time(request.started_at) if request.started_at else None,
        format_time(request.completed_at) if request.completed_at else None,
        format_time(request.undone_at) if request.undone_at else None,
        request.generation,
        request.last_error,
    )


__all__ = [
    'CLOSED_REQUEST_RETENTION',
    'ERASURE_LEDGER_FILENAME',
    'ERASURE_LEDGER_SCHEMA_VERSION',
    'ERASURE_GENERATION_FLOOR_META_KEY',
    'ERASURE_REQUEST_ID_PATTERN',
    'FORGET_DELAY',
    'ErasureAdmissionResult',
    'ErasureAdmissionSnapshot',
    'ErasureAuthority',
    'ErasureAuthorityError',
    'ErasureRequest',
    'ErasureRequestCollisionError',
    'ErasureTarget',
    'daecore_home_for',
    'erasure_admission',
    'erasure_ledger_path',
    'identity_fingerprint',
    'marker_fingerprint',
    'validate_existing_erasure_authority',
]
