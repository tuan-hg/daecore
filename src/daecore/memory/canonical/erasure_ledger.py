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

Explicit transfers retain comparison families for historical keyed markers.
New exact-instance markers also retain portable commitments. Opaque dependency
bindings preserve route uncertainty across later transfers without keeping an
erased intermediate's raw identity or incarnation.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import exception_text, file_probe
from daecore.evidence_identity import EvidenceKind, require_canonical_kind
from daecore.memory.records.cancellation import Cancellation
from daecore.memory.records.exclusion_identity import (
    comparison_family_id,
    instance_commitment,
    legacy_identity_fingerprint,
    legacy_instance_fingerprint,
)
from daecore.memory.records.exclusions import ExclusionBinding, ExclusionProof, Exclusions
from daecore.memory.records.schema import format_time
from daecore.memory.records.succession import (
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.paths import home as default_home
from daecore.sqlite_identity import read_snapshot, require_database_integrity, sql_contract_tokens
from daecore.time_utils import parse_time

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryRecord

ERASURE_LEDGER_SCHEMA_VERSION = 7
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
    return legacy_instance_fingerprint(_fingerprint_key(master_key), record_id, incarnation_id)


def identity_fingerprint(master_key: bytes, record_id: str) -> str:
    return legacy_identity_fingerprint(_fingerprint_key(master_key), record_id)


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


def _read_exclusions(conn) -> Exclusions:
    if conn is None:
        return Exclusions({}, ())
    families = {str(row[0]): bytes(row[1]) for row in conn.execute(
        'SELECT family_id, comparison_key FROM erasure_comparison_families f '
        'WHERE EXISTS (SELECT 1 FROM erasure_markers m WHERE m.comparison_family_id=f.family_id)',
    )}
    proofs = []
    for row in conn.execute(
        'SELECT m.fingerprint,m.comparison_family_id,m.marker_kind,m.request_id,m.committed_at,m.instance_commitment,'
        'r.state,r.target_id,r.target_incarnation_id,r.dependencies,m.origin FROM erasure_markers m '
        'LEFT JOIN erasure_successions r ON r.fingerprint=m.fingerprint',
    ):
        endpoint = SuccessionEndpoint(row[6], row[7], row[8]) if row[6] not in {None, 'derived'} else None
        bindings = json.loads(row[9]) if row[9] is not None else []
        if not isinstance(bindings, list):
            raise ValueError('invalid exclusion dependency set')
        proofs.append(ExclusionProof(str(row[0]), row[1], str(row[2]), str(row[3]), row[4],
                                     endpoint, row[5], tuple(ExclusionBinding.from_dict(item) for item in bindings), row[10]))
    decisions = []
    for row in conn.execute('SELECT correction_id,commitment,descriptor FROM correction_cancellations'):
        decision = Cancellation.from_dict(json.loads(row[2]))
        if decision.correction_id != row[0] or decision.commitment != row[1]:
            raise ValueError('a cancellation does not match its sealed operation identity')
        decisions.append(decision)
    return Exclusions(families, proofs, decisions)


def _validate_request_markers(requests, marker_facts):
    """A decision is owned by its comparison family, not by a global request ID."""
    counts = Counter(marker_facts)
    generations = {}
    for family, request_id, generation, _kind in counts:
        generations.setdefault((family, request_id), set()).add(generation)
    for request, family in requests:
        key = family, request.request_id
        if request.status in {'executing', 'completed'}:
            generation = int(request.generation or 0)
            if counts[(*key, generation, _MARKER_INCARNATION)] != request.record_count:
                raise ErasureAuthorityError(
                    f'forget request {request.request_id} does not own one exact-incarnation marker per approved target'
                )
            if not 0 <= counts[(*key, generation, _MARKER_IDENTITY)] <= request.record_count:
                raise ErasureAuthorityError(f'forget request {request.request_id} owns an invalid number of identity markers')
            if generations.get(key, set()) - {generation}:
                raise ErasureAuthorityError(f'forget request {request.request_id} owns markers at another generation')
        elif key in generations:
            raise ErasureAuthorityError(f'non-executing forget request {request.request_id} owns permanent markers')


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
        actual_count = int(
            conn.execute('SELECT COUNT(*) FROM erasure_markers').fetchone()[0]
        )
        if actual_count != declared_count:
            raise ErasureAuthorityError(
                'the erasure ledger marker count does not match its sealed '
                'high-water value'
            )
        families = {str(row[0]): bytes(row[1]) for row in conn.execute(
            'SELECT family_id, comparison_key FROM erasure_comparison_families',
        )}
        if len(families) != declared_families or any(
            identity != comparison_family_id(key) for identity, key in families.items()
        ):
            raise ErasureAuthorityError('the exclusion comparison families do not match their sealed inventory')
        referenced_families = {str(row[0]) for row in conn.execute(
            'SELECT comparison_family_id FROM erasure_markers WHERE comparison_family_id IS NOT NULL '
            'UNION SELECT comparison_family_id FROM erasure_requests',
        )}
        if referenced_families != families.keys():
            raise ErasureAuthorityError('exclusion markers and comparison families do not match')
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
            'UNION ALL SELECT COALESCE(MAX(generation), 0) FROM erasure_successions '
            'UNION ALL SELECT COALESCE(MAX(updated_generation), 0) FROM correction_cancellations)'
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
        request_families = {str(row[0]): str(row[1]) for row in conn.execute(
            'SELECT request_id, comparison_family_id FROM erasure_requests',
        )}
        _validate_request_markers(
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
        routes = conn.execute(
            'SELECT r.state, r.target_id, r.target_incarnation_id, r.generation, m.marker_kind, m.generation '
            'FROM erasure_successions r LEFT JOIN erasure_markers m ON m.fingerprint=r.fingerprint',
        ).fetchall()
        if len(routes) != declared_incarnations:
            raise ErasureAuthorityError('permanent erasure is missing its surviving succession proof')
        for state, target_id, incarnation, route_generation, kind, marker_generation in routes:
            try:
                if state != 'derived':
                    SuccessionEndpoint(state, target_id, incarnation)
            except (TypeError, ValueError) as exc:
                raise ErasureAuthorityError('a permanent succession proof is invalid') from exc
            if kind != _MARKER_INCARNATION or not marker_generation <= route_generation <= generation:
                raise ErasureAuthorityError('a surviving succession proof has invalid authority ownership')
        for row in conn.execute(
            'SELECT committed_at FROM erasure_markers WHERE committed_at IS NOT NULL'
        ):
            _strict_time(row[0], field='marker committed_at')
        try:
            exclusions = _read_exclusions(conn)
            normalized = exclusions.normalized()
            if exclusions.proofs != normalized.proofs or exclusions.cancellations != normalized.cancellations:
                raise ValueError('an erased raw route has not been minimized')
            if len(exclusions.cancellations) != declared_cancellations:
                raise ValueError('the cancellation count disagrees with its sealed inventory')
            for row in conn.execute('SELECT correction_id,generation,updated_generation,completed_at FROM correction_cancellations'):
                if not 0 < row[1] <= row[2] <= generation:
                    raise ValueError('a cancellation has invalid authority generation')
                if row[3] is not None:
                    _strict_time(row[3], field='cancellation completion')
        except (ValueError, TypeError, KeyError) as exc:
            raise ErasureAuthorityError('the retained exclusion dependencies are invalid') from exc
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

    def exclusions(self) -> Exclusions:
        """Read the same comparison contract used by transfer and restore."""
        try:
            return _read_exclusions(self._conn)
        except (ValueError, TypeError, KeyError) as exc:
            raise ErasureAuthorityError('the exclusion comparison proofs are invalid') from exc

    def preview_exclusions(self, incoming: Exclusions) -> Exclusions:
        """Check the same full authority candidate that the writer will admit."""
        with read_snapshot(self._conn) if self._conn is not None else nullcontext():
            combined = self.exclusions().union(incoming)
            used = {proof.family_id for proof in combined.proofs.values() if proof.family_id is not None}
            if used != combined.families.keys():
                raise ErasureAuthorityError('a transferred comparison family has no exclusion proofs')
            if self._conn is not None:
                generations = self.markers()
                next_generation = self.generation() + 1
                _validate_request_markers(
                    ((_request_from_row(row), str(row['comparison_family_id']))
                     for row in self._conn.execute('SELECT * FROM erasure_requests')),
                    ((proof.family_id, proof.request_id, generations.get(key, next_generation), proof.kind)
                     for key, proof in combined.proofs.items()),
                )
            return combined

    def import_exclusions(self, incoming: Exclusions) -> int:
        """Seal an authenticated transfer's checked union before publishing memory.

        This is irreversible authority admission, not a rollbackable payload
        write. The caller must first validate the complete candidate transfer.
        """
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        if self._conn is None:
            raise ErasureAuthorityError('the erasure ledger is not open for writing')
        self._conn.execute('BEGIN IMMEDIATE')
        try:
            prior = self.exclusions()
            combined = self.preview_exclusions(incoming)
            used = {proof.family_id for proof in combined.proofs.values() if proof.family_id is not None}
            if used != combined.families.keys():
                raise ErasureAuthorityError('a transferred comparison family has no exclusion proofs')
            if combined.proofs == prior.proofs and combined.cancellations == prior.cancellations:
                generation = self.generation()
                self._conn.rollback()
                return generation
            generation = self.generation() + 1
            self._conn.executemany(
                'INSERT OR IGNORE INTO erasure_comparison_families(family_id,comparison_key) VALUES (?,?)',
                sorted(combined.families.items()),
            )
            for identity, proof in combined.proofs.items():
                if proof == prior.proofs.get(identity):
                    continue
                self._conn.execute(
                    'INSERT OR IGNORE INTO erasure_markers('
                    'fingerprint,comparison_family_id,marker_kind,generation,committed_at,request_id,origin) VALUES (?,?,?,?,?,?,?)',
                    (identity, proof.family_id, proof.kind, generation, proof.committed_at, proof.request_id, proof.origin),
                )
                if proof.kind == _MARKER_INCARNATION:
                    self._store_route_proof(proof, generation=generation)
            for identity, decision in combined.cancellations.items():
                if decision != prior.cancellations.get(identity):
                    self._store_cancellation(decision, generation=generation)
            family_count = int(self._conn.execute('SELECT COUNT(*) FROM erasure_comparison_families').fetchone()[0])
            counts = {'generation': generation, 'comparison_family_count': family_count,
                      'marker_count': len(combined.proofs),
                      'incarnation_marker_count': sum(p.kind == 'incarnation' for p in combined.proofs.values()),
                      'identity_marker_count': sum(p.kind == 'identity' for p in combined.proofs.values()),
                      'cancellation_count': len(combined.cancellations)}
            self._conn.executemany('UPDATE erasure_meta SET value=? WHERE key=?',
                                   [(str(value), key) for key, value in counts.items()])
            self._validate(self._conn)
            self._conn.commit()
            return generation
        except BaseException:
            self._conn.rollback()
            raise

    def succession_routes(self) -> dict[str, SuccessionEndpoint]:
        proofs = self.exclusions()
        if proofs.proofs != proofs.normalized().proofs:
            raise ErasureAuthorityError('surviving succession still references an excluded raw instance')
        return proofs.composed_routes()

    def successions_for(self, targets: Iterable[ErasureTarget]) -> dict[str, SuccessionEndpoint]:
        return self.exclusions().successions_for({target.record_id: target.incarnation_id for target in targets})

    def _store_route_proof(self, proof, *, generation):
        endpoint = proof.succession
        self._conn.execute(
            'UPDATE erasure_markers SET instance_commitment=? WHERE fingerprint=?',
            (proof.instance, proof.fingerprint),
        )
        self._conn.execute(
            'INSERT INTO erasure_successions(fingerprint,state,target_id,target_incarnation_id,generation,dependencies) '
            'VALUES (?,?,?,?,?,?) ON CONFLICT(fingerprint) DO UPDATE SET state=excluded.state,'
            'target_id=excluded.target_id,target_incarnation_id=excluded.target_incarnation_id,'
            'generation=excluded.generation,dependencies=excluded.dependencies',
            (proof.fingerprint, endpoint.state if endpoint else 'derived', endpoint.target_id if endpoint else None,
             endpoint.target_incarnation_id if endpoint else None, generation,
             json.dumps([binding.to_dict() for binding in proof.dependencies], sort_keys=True, separators=(',', ':'))),
        )

    def _write_successions(self, targets, successions, *, generation):
        for target in targets:
            endpoint = successions.get(target.record_id, UNAVAILABLE_SUCCESSION).as_proof()
            self._conn.execute(
                'INSERT INTO erasure_successions(fingerprint,state,target_id,target_incarnation_id,generation,dependencies) '
                'VALUES (?,?,?,?,?,?)',
                (marker_fingerprint(self._master_key, target.record_id, target.incarnation_id),
                 endpoint.state, endpoint.target_id, endpoint.target_incarnation_id, generation, '[]'),
            )
        self._compose_successions(generation=generation)

    def _compose_successions(self, *, generation):
        prior = self.exclusions()
        normalized = prior.normalized()
        for key, proof in normalized.proofs.items():
            if proof != prior.proofs[key]:
                self._store_route_proof(proof, generation=generation)
        for identity, decision in normalized.cancellations.items():
            if decision != prior.cancellations[identity]:
                self._store_cancellation(decision, generation=generation)

    def _store_cancellation(self, decision, *, generation):
        self._conn.execute(
            'INSERT INTO correction_cancellations(correction_id,commitment,descriptor,generation,updated_generation) '
            'VALUES (?,?,?,?,?) ON CONFLICT(correction_id) DO UPDATE SET descriptor=excluded.descriptor,'
            'updated_generation=excluded.updated_generation',
            (decision.correction_id, decision.commitment,
             json.dumps(decision.to_dict(), sort_keys=True, separators=(',', ':')), generation, generation),
        )

    def pending_cancellations(self):
        if self._conn is None:
            return ()
        return tuple(str(row[0]) for row in self._conn.execute(
            'SELECT correction_id FROM correction_cancellations WHERE completed_at IS NULL ORDER BY generation,correction_id',
        ))

    def begin_cancellation(self, decision: Cancellation) -> int:
        """Seal one proven inverse and its optional removal, without a forget request."""
        proofs = []
        if decision.winner_disposition.value == 'created':
            commitment = decision.winner.commitment
            proofs.append(ExclusionProof(commitment, None, 'incarnation', decision.correction_id,
                                         None, UNAVAILABLE_SUCCESSION, commitment,
                                         origin='correction_cancel'))
        # Dependencies are existing authenticated cancellation decisions. Keep
        # them in the union used by the shared preflight and admission owner.
        current = self.exclusions()
        incoming = Exclusions(current.families, [*current.proofs.values(), *proofs],
                              [*current.cancellations.values(), decision]).normalized()
        return self.import_exclusions(incoming)

    def complete_cancellation(self, correction_id, *, at):
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        self._conn.execute('BEGIN IMMEDIATE')
        try:
            if correction_id not in self.exclusions().cancellations:
                raise ErasureAuthorityError('cancellation completion requires its durable intent')
            self._conn.execute('UPDATE correction_cancellations SET completed_at=COALESCE(completed_at,?) '
                               'WHERE correction_id=?', (format_time(at), correction_id))
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    def permission_for(
        self, targets: Iterable[ErasureTarget], observed: dict[str, SuccessionEndpoint],
        *, referenced_instances: Iterable[tuple[str, str]] = (),
    ) -> ErasurePermission:
        """Seal recovered routing and its generation in one authority transaction."""
        require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
        targets = tuple(targets)
        referenced_instances = tuple(referenced_instances)

        self._conn.execute('BEGIN IMMEDIATE')
        try:
            self.succession_routes()
            prior = self.exclusions()
            updated, merged = prior.extend_successions(
                {target.record_id: target.incarnation_id for target in targets}, observed,
            )
            generation = self.generation()
            changed = {identity: proof for identity, proof in updated.proofs.items()
                       if proof != prior.proofs[identity]}
            if changed:
                generation += 1
                for proof in changed.values():
                    self._store_route_proof(proof, generation=generation)
                self._conn.execute("UPDATE erasure_meta SET value=? WHERE key='generation'", (str(generation),))
            excluded = tuple((instance, endpoint) for instance in referenced_instances
                             for endpoint in updated.successions_for({instance[0]: instance[1]}).values())
            admitted = ErasurePermission(generation, tuple(merged.items()), excluded)
            self._conn.commit()
            return admitted
        except BaseException:
            self._conn.rollback()
            raise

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

    def _ensure_local_family(self):
        comparison_key = _fingerprint_key(self._master_key)
        family = comparison_family_id(comparison_key)
        self._conn.execute(
            'INSERT OR IGNORE INTO erasure_comparison_families(family_id,comparison_key) VALUES (?,?)',
            (family, comparison_key),
        )
        self._conn.execute(
            "UPDATE erasure_meta SET value=(SELECT COUNT(*) FROM erasure_comparison_families) "
            "WHERE key='comparison_family_count'",
        )
        return family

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
            family = self._ensure_local_family()
            self._conn.execute(
                'INSERT INTO erasure_requests('
                'request_id, scope_kind, scope_label, record_count, direct_match_count, shared_origin_count, '
                'quarantined_count, unattributable_held_count, status, '
                'created_at, execute_after, started_at, completed_at, undone_at, '
                'generation, last_error, comparison_family_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (*_request_row(request), family),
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
            family = self._ensure_local_family()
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
                    'fingerprint, marker_kind, generation, committed_at, request_id, comparison_family_id, instance_commitment) '
                    'VALUES (?, ?, ?, ?, ?, ?, ?)',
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
                        family,
                        instance_commitment(target.record_id, target.incarnation_id),
                    ),
                )
                inserted += max(0, cursor.rowcount)
                # The identity marker is idempotent: forgetting the same
                # content again at a later incarnation seals nothing new.
                cursor = self._conn.execute(
                    'INSERT OR IGNORE INTO erasure_markers('
                    'fingerprint, marker_kind, generation, committed_at, request_id, comparison_family_id) '
                    'VALUES (?, ?, ?, ?, ?, ?)',
                    (
                        identity_fingerprint(self._master_key, target.record_id),
                        _MARKER_IDENTITY,
                        generation,
                        format_time(at),
                        request_id,
                        family,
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
            self._conn.execute(
                "UPDATE erasure_meta SET value=(SELECT COUNT(*) FROM erasure_comparison_families) "
                "WHERE key='comparison_family_count'",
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
        exclusions: Exclusions,
        generation: int,
    ) -> None:
        self.exclusions = exclusions
        self.generation = generation

    def successions_for(self, targets: dict[str, str]) -> dict[str, SuccessionEndpoint]:
        return self.exclusions.successions_for(targets)

    @property
    def marker_count(self) -> int:
        """Total marker rows available to the admission predicates below."""
        return len(self.exclusions.proofs)

    def is_refused(self, record_id: str, incarnation_id: str | None) -> bool:
        if not self.exclusions.proofs or not str(record_id).startswith(
            EvidenceKind.MEMORY.prefix
        ):
            return False
        if incarnation_id is None:
            return True
        try:
            return bool(self.exclusions.matching(record_id, incarnation_id))
        except (TypeError, ValueError):
            return True

    def is_identity_refused(self, record_id: str) -> bool:
        """Whether this installation permanently forgot ``record_id`` at any incarnation.

        Consulted only where memory would be re-derived automatically -- a
        continuity transfer turning a native mirror of forgotten text back into
        owned memory. A deliberate ``remember`` of the same content still mints
        an admissible new incarnation and is never refused here.
        """
        if not self.exclusions.proofs or not str(record_id).startswith(
            EvidenceKind.MEMORY.prefix
        ):
            return False
        try:
            return bool(self.exclusions.matching(record_id))
        except (TypeError, ValueError):
            return True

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
            exclusions=Exclusions({}, ()), generation=0,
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
                exclusions=Exclusions({}, ()), generation=0,
            )
        with read_snapshot(authority._conn):
            generation = authority.generation()
            if generation < floor:
                raise ErasureAuthorityError(
                    f'the erasure ledger is at generation {generation}, but the '
                    f'canonical store proves generation {floor}; the ledger has '
                    'been rolled back or replaced'
                )
            authority.succession_routes()
            return ErasureAdmissionSnapshot(
                exclusions=authority.exclusions(),
                generation=generation,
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
