"""Transactional state stored inside an unserved index generation."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from itertools import chain

from daecore.chunk_identity import canonical_json, sha256_text
from daecore.digests import is_sha256
from daecore.retrieval.build.contract import (
    BUILD_STATE_VERSION,
    BuildSemanticContract,
)
from daecore.storage.index import file_ledger
from daecore.storage.index.document_reads import document_membership, document_payload_membership
from daecore.storage.index.document_schema import document_integrity_faults
from daecore.storage.index.schema import CHUNK_COLUMNS


class BuildStateIntegrityError(ValueError):
    """Candidate checkpoint state is missing, malformed, or internally inconsistent."""


class WalCheckpointCadence:
    """Bound the durable WAL tail without flushing every build batch."""

    def __init__(
        self,
        *,
        interval_seconds: float = 30.0,
        batch_limit: int = 50,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if interval_seconds <= 0 or batch_limit < 1:
            raise ValueError("WAL checkpoint cadence must be positive")
        self._interval_seconds = interval_seconds
        self._batch_limit = batch_limit
        self._clock = clock
        self._last_checkpoint = clock()
        self._batches = 0

    def after_batch(self, conn: sqlite3.Connection) -> bool:
        """Checkpoint when either the elapsed-time or batch budget expires."""
        self._batches += 1
        now = self._clock()
        if (
            self._batches < self._batch_limit
            and now - self._last_checkpoint < self._interval_seconds
        ):
            return False
        conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        self._batches = 0
        self._last_checkpoint = now
        return True


@dataclass(frozen=True)
class BuildManifest:
    build_id: str
    semantic_contract_sha256: str
    semantic_contract_json: str
    source_revision_sha256: str
    phase: str
    started_at: str
    finalized: bool


@dataclass(frozen=True)
class BuildStage:
    stage: str
    item_count: int
    membership_sha256: str
    completed_at: str


FINALIZED_BUILD_RECEIPT_META = "resumable_build_receipt"


@dataclass(frozen=True)
class FinalizedBuildReceipt:
    """Compact proof retained only across a pre-publication failure."""

    build_id: str
    semantic_contract_sha256: str
    source_revision_sha256: str
    started_at: str
    rows_count: int
    rows_sha256: str
    vectors_count: int
    vectors_sha256: str
    ledger_count: int
    ledger_sha256: str
    handoff_sha256: str

    @property
    def canonical_json(self) -> str:
        return json.dumps(
            {
                "build_id": self.build_id,
                "handoff_sha256": self.handoff_sha256,
                "ledger_count": self.ledger_count,
                "ledger_sha256": self.ledger_sha256,
                "rows_count": self.rows_count,
                "rows_sha256": self.rows_sha256,
                "semantic_contract_sha256": self.semantic_contract_sha256,
                "source_revision_sha256": self.source_revision_sha256,
                "started_at": self.started_at,
                "vectors_count": self.vectors_count,
                "vectors_sha256": self.vectors_sha256,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )


_SCHEMA = """
CREATE TABLE IF NOT EXISTS daecore_meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS build_manifest (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    build_id TEXT NOT NULL,
    semantic_contract_sha256 TEXT NOT NULL,
    semantic_contract_json TEXT NOT NULL,
    source_revision_sha256 TEXT NOT NULL,
    phase TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finalized INTEGER NOT NULL CHECK (finalized IN (0, 1))
);

CREATE TABLE IF NOT EXISTS build_stages (
    stage TEXT PRIMARY KEY,
    item_count INTEGER NOT NULL,
    membership_sha256 TEXT NOT NULL,
    completed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS build_ledger (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    basis_json TEXT NOT NULL,
    watermark_epoch INTEGER NOT NULL,
    watermark_micro REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS build_ledger_copied (
    workspace_id TEXT PRIMARY KEY,
    rows_sha256 TEXT NOT NULL,
    record_json TEXT
);

"""


@dataclass(frozen=True)
class LedgerBuildRecord:
    """What a candidate built on the file ledger needs to continue after an interruption: the basis it started
    from, the instant it took before reading any file, and what its copy held of each workspace's file ledger
    before the build wrote to it (a digest of the file rows, and the workspace record as JSON)."""

    basis_json: str
    watermark_epoch: int
    watermark_micro: float
    copied: dict[str, tuple[str, str | None]]


def initialize_ledger_build_state(
    conn: sqlite3.Connection,
    *,
    contract: BuildSemanticContract,
    basis: Mapping,
    build_id: str,
    started_at: str,
    watermark_epoch: int,
    watermark_micro: float,
    copied: Mapping[str, tuple[str, str | None]],
    fork: Mapping,
) -> None:
    """Create the durable state of a candidate built on the file ledger.

    Such a build reads no frozen copy of its sources, so it records no source rows: the manifest's
    ``source_revision_sha256`` binds the digest of the basis it starts from instead (what it copies, how it
    starts, its contract and policies), and its receipt carries that digest. The manifest's phase marks it as a
    ledger build, and its record keeps the basis readable with what a resumed build needs. Its handoff starts
    with ``fork``, the state of the generation it starts from.
    """
    basis_json = canonical_json(dict(basis))
    _begin_manifest(conn, contract=contract, basis_sha256=ledger_basis_sha256(basis), build_id=build_id,
                    started_at=started_at, phase='ledger')
    conn.execute('INSERT INTO build_ledger(singleton, basis_json, watermark_epoch, watermark_micro) '
                 'VALUES (1, ?, ?, ?)', (basis_json, watermark_epoch, watermark_micro))
    conn.executemany('INSERT INTO build_ledger_copied(workspace_id, rows_sha256, record_json) VALUES (?, ?, ?)',
                     ((workspace_id, rows, record) for workspace_id, (rows, record) in sorted(copied.items())))
    # A copy holds the handoff of the build that published the generation it copies: this build's replaces it.
    conn.execute(_BUILD_HANDOFF_SCHEMA)
    conn.execute('DELETE FROM build_handoff')
    conn.execute("INSERT INTO build_handoff(singleton, fork_json, dropped_json, resumed, phase) "
                 "VALUES (1, ?, '[]', 0, ?)", (canonical_json(dict(fork)), HANDOFF_BUILDING))
    conn.commit()


def ledger_basis_sha256(basis: Mapping) -> str:
    """The digest a ledger build's manifest and receipt bind for the basis it starts from."""
    return sha256_text(canonical_json(dict(basis)))


def read_ledger_build_record(conn: sqlite3.Connection) -> LedgerBuildRecord:
    """Read a ledger build's record and check it against its manifest's basis digest."""
    manifest = read_build_manifest(conn)
    row = conn.execute('SELECT basis_json, watermark_epoch, watermark_micro FROM build_ledger '
                       'WHERE singleton = 1').fetchone()
    if manifest.phase != 'ledger' or row is None:
        raise BuildStateIntegrityError('candidate is not a ledger build')
    if sha256_text(str(row[0])) != manifest.source_revision_sha256:
        raise BuildStateIntegrityError('candidate ledger basis does not match its manifest')
    copied = {str(workspace_id): (str(rows), None if record is None else str(record)) for workspace_id, rows, record
              in conn.execute('SELECT workspace_id, rows_sha256, record_json FROM build_ledger_copied')}
    return LedgerBuildRecord(str(row[0]), int(row[1]), float(row[2]), copied)


# build_handoff, like build_publication, is kept through finalization and publication: it is what a ledger build
# hands to the publication of its candidate, and what an interrupted publication is finished from. Singleton row.
_BUILD_HANDOFF_SCHEMA = """
CREATE TABLE IF NOT EXISTS build_handoff (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    basis_json TEXT,
    fork_json TEXT NOT NULL,
    dropped_json TEXT NOT NULL,
    emptied_json TEXT NOT NULL DEFAULT '[]',
    outcomes_json TEXT NOT NULL DEFAULT '{}',
    resumed INTEGER NOT NULL CHECK (resumed IN (0, 1)),
    phase TEXT NOT NULL CHECK (phase IN ('building', 'sealed', 'handed_over', 'complete')),
    operations_sha256 TEXT
)
"""
HANDOFF_BUILDING = 'building'
HANDOFF_SEALED = 'sealed'
HANDOFF_HANDED_OVER = 'handed_over'
HANDOFF_COMPLETE = 'complete'


@dataclass(frozen=True)
class LedgerHandoff:
    """What a ledger build hands to the publication of its candidate.

    Bound by the receipt: the ``basis_json`` the build started from (through the receipt's basis digest), the
    ``fork`` state of the generation it started from (its search revision, and what its file ledger says about
    its files and the work they owe), what an empty start ``dropped`` under the operator's leave, and whether the
    build was ``resumed`` after it stopped. Kept beside them: the publication's ``phase``, and
    ``operations_sha256``, the digest of every ledger field as the build or the publication's handoff left it.
    """

    basis_json: str | None
    fork: dict
    dropped: tuple[str, ...]
    emptied: tuple[str, ...]
    outcomes: dict[str, str]
    resumed: bool
    phase: str
    operations_sha256: str | None

    @property
    def sealed_sha256(self) -> str:
        return sha256_text(canonical_json({'dropped': list(self.dropped), 'emptied': list(self.emptied), 'outcomes': self.outcomes, 'fork': self.fork,
                                           'resumed': self.resumed}))


def record_ledger_dropped(conn: sqlite3.Connection, dropped: Iterable[str], *, emptied: Iterable[str], outcomes: Mapping) -> None:
    """Bind authorized losses and workspaces whose entire former corpus was positively observed empty."""
    conn.execute('UPDATE build_handoff SET dropped_json = ?, emptied_json = ?, outcomes_json = ? WHERE singleton = 1',
                 (canonical_json(sorted(dropped)), canonical_json(sorted(emptied)), canonical_json(outcomes)))


def record_ledger_resumed(conn: sqlite3.Connection, fork: Mapping) -> None:
    """Record that a stopped ledger build is continued from ``fork``, the state of the generation it starts from
    as the continued run finds it. Caller owns the transaction."""
    conn.execute('UPDATE build_handoff SET resumed = 1, fork_json = ? WHERE singleton = 1',
                 (canonical_json(dict(fork)),))


def record_projection_revision(conn, fork: Mapping, revision: str | None) -> None:
    """Advance only the memory writer's proven boundary before the candidate is sealed."""
    conn.execute('UPDATE build_handoff SET fork_json = ? WHERE singleton = 1',
                 (canonical_json({**fork, 'search_revision': revision}),))


def read_ledger_handoff(conn: sqlite3.Connection) -> LedgerHandoff | None:
    """Read a ledger build's handoff, or None when the candidate holds none."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'build_handoff'").fetchone() is None:
        return None
    row = conn.execute('SELECT basis_json, fork_json, dropped_json, resumed, phase, operations_sha256, emptied_json, outcomes_json '
                       'FROM build_handoff WHERE singleton = 1').fetchone()
    if row is None:
        return None
    try:
        fork = json.loads(row[1])
        dropped = tuple(str(item) for item in json.loads(row[2]))
        emptied = tuple(str(item) for item in json.loads(row[6]))
        outcomes = json.loads(row[7])
        if not isinstance(outcomes, dict) or not all(isinstance(value, str) for value in outcomes.values()):
            raise ValueError('expected workspace outcomes')
    except (TypeError, ValueError) as exc:
        raise BuildStateIntegrityError('candidate handoff is malformed') from exc
    return LedgerHandoff(None if row[0] is None else str(row[0]), fork, dropped, emptied, outcomes, bool(row[3]), str(row[4]),
                         None if row[5] is None else str(row[5]))


def _seal_handoff(conn: sqlite3.Connection) -> str:
    """Seal a ledger build's handoff with its basis and the ledger as it stands, and return the digest its receipt
    binds. The basis is copied from the build record, which finalization drops."""
    handoff = read_ledger_handoff(conn)
    if handoff is None or handoff.phase != HANDOFF_BUILDING:
        raise BuildStateIntegrityError('a ledger build cannot finalize without the handoff it began')
    conn.execute('UPDATE build_handoff SET basis_json = (SELECT basis_json FROM build_ledger WHERE singleton = 1), '
                 'phase = ?, operations_sha256 = ? WHERE singleton = 1',
                 (HANDOFF_SEALED, file_ledger.contents_sha256(conn)))
    return handoff.sealed_sha256


def _verify_handoff(conn: sqlite3.Connection, receipt: FinalizedBuildReceipt) -> None:
    handoff = read_ledger_handoff(conn)
    if (handoff is None or handoff.sealed_sha256 != receipt.handoff_sha256 or handoff.basis_json is None
            or sha256_text(handoff.basis_json) != receipt.source_revision_sha256):
        raise BuildStateIntegrityError('finalized build receipt does not match candidate handoff')
    if handoff.operations_sha256 != file_ledger.contents_sha256(conn):
        raise BuildStateIntegrityError("candidate file ledger's operational state does not match its handoff")


def record_ledger_handed_over(conn: sqlite3.Connection) -> None:
    """Mark a sealed candidate's handoff done, with the ledger as the handoff left it, so a publication that stops
    before the switch checks it again. Caller owns the transaction."""
    conn.execute('UPDATE build_handoff SET phase = ?, operations_sha256 = ? WHERE singleton = 1 AND phase IN (?, ?)',
                 (HANDOFF_HANDED_OVER, file_ledger.contents_sha256(conn), HANDOFF_SEALED, HANDOFF_HANDED_OVER))
    if conn.execute('SELECT changes()').fetchone()[0] != 1:
        raise BuildStateIntegrityError('only a sealed candidate is handed over')


def complete_ledger_handoff(conn: sqlite3.Connection) -> None:
    """Mark the publication of a served generation's handoff complete and drop its receipt: from the switch on,
    writers change its ledger and nothing checks the seal again. Caller owns the transaction."""
    conn.execute('UPDATE build_handoff SET phase = ? WHERE singleton = 1 AND phase = ?',
                 (HANDOFF_COMPLETE, HANDOFF_HANDED_OVER))
    if conn.execute('SELECT changes()').fetchone()[0] != 1:
        raise BuildStateIntegrityError('only a handed-over generation completes its publication')
    clear_finalized_build_receipt(conn)


def _begin_manifest(conn: sqlite3.Connection, *, contract: BuildSemanticContract, basis_sha256: str, build_id: str,
                    started_at: str, phase: str) -> None:
    if not build_id or not started_at:
        raise ValueError("build id and started time must not be empty")
    conn.executescript(_SCHEMA)
    conn.execute(
        "DELETE FROM daecore_meta WHERE key = ?",
        (FINALIZED_BUILD_RECEIPT_META,),
    )
    existing = conn.execute("SELECT 1 FROM build_manifest").fetchone()
    if existing is not None:
        raise ValueError("build state is already initialized")
    conn.execute(
        "INSERT INTO build_manifest("
        "singleton, build_id, semantic_contract_sha256, semantic_contract_json, "
        "source_revision_sha256, phase, started_at, finalized"
        ") VALUES (1, ?, ?, ?, ?, ?, ?, 0)",
        (build_id, contract.sha256, contract.canonical_json, basis_sha256, phase, started_at),
    )


def read_build_manifest(conn: sqlite3.Connection) -> BuildManifest:
    row = conn.execute(
        "SELECT build_id, semantic_contract_sha256, semantic_contract_json, "
        "source_revision_sha256, phase, started_at, finalized "
        "FROM build_manifest WHERE singleton = 1"
    ).fetchone()
    if row is None:
        raise BuildStateIntegrityError("candidate has no build manifest")
    manifest = BuildManifest(
        build_id=str(row[0]),
        semantic_contract_sha256=str(row[1]),
        semantic_contract_json=str(row[2]),
        source_revision_sha256=str(row[3]),
        phase=str(row[4]),
        started_at=str(row[5]),
        finalized=bool(row[6]),
    )
    if not manifest.build_id or manifest.phase != "ledger" or not manifest.started_at:
        raise BuildStateIntegrityError("candidate build manifest has empty identity fields")
    if not is_sha256(manifest.semantic_contract_sha256):
        raise BuildStateIntegrityError("candidate semantic contract hash is malformed")
    if not is_sha256(manifest.source_revision_sha256):
        raise BuildStateIntegrityError("candidate source revision hash is malformed")
    observed_contract_hash = hashlib.sha256(
        manifest.semantic_contract_json.encode("utf-8")
    ).hexdigest()
    if observed_contract_hash != manifest.semantic_contract_sha256:
        raise BuildStateIntegrityError(
            "candidate semantic contract hash does not match stored contract bytes"
        )
    try:
        contract_payload = json.loads(manifest.semantic_contract_json)
    except (TypeError, ValueError) as exc:
        raise BuildStateIntegrityError(
            "candidate semantic contract is not valid JSON"
        ) from exc
    if not isinstance(contract_payload, dict):
        raise BuildStateIntegrityError("candidate semantic contract must be an object")
    if contract_payload.get("build_state_version") != BUILD_STATE_VERSION:
        raise BuildStateIntegrityError(
            "candidate semantic contract uses an unsupported build state version"
        )
    return manifest


def _membership(items: Iterable[str]) -> tuple[int, str]:
    normalized = tuple(sorted({str(item) for item in items}))
    payload = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    return len(normalized), hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _ordered_unique_membership(items: Iterable[str]) -> tuple[int, str]:
    """Hash an already sorted unique stream without retaining it in memory."""
    digest = hashlib.sha256()
    digest.update(b"[")
    count = 0
    previous: str | None = None
    for raw in items:
        item = str(raw)
        if previous is not None and item <= previous:
            raise BuildStateIntegrityError(
                "ordered membership input is not strictly increasing"
            )
        if count:
            digest.update(b",")
        digest.update(
            json.dumps(
                item,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        previous = item
        count += 1
    digest.update(b"]")
    return count, digest.hexdigest()


def complete_stage(
    conn: sqlite3.Connection,
    *,
    stage: str,
    item_ids: Iterable[str],
    completed_at: str,
    ordered_unique: bool = False,
) -> None:
    """Seal one stage's complete, order-independent item membership."""
    if not stage or not completed_at:
        raise ValueError("stage and completed time must not be empty")
    membership = _ordered_unique_membership if ordered_unique else _membership
    item_count, membership_sha256 = membership(item_ids)
    existing = read_stage(conn, stage)
    if existing is not None:
        if (
            existing.item_count != item_count
            or existing.membership_sha256 != membership_sha256
        ):
            raise BuildStateIntegrityError(
                f"completed stage {stage!r} was resealed with different membership"
            )
        return
    conn.execute(
        "INSERT INTO build_stages("
        "stage, item_count, membership_sha256, completed_at"
        ") VALUES (?, ?, ?, ?)",
        (stage, item_count, membership_sha256, completed_at),
    )


def read_stage(conn: sqlite3.Connection, stage: str) -> BuildStage | None:
    row = conn.execute(
        "SELECT stage, item_count, membership_sha256, completed_at "
        "FROM build_stages WHERE stage = ?",
        (stage,),
    ).fetchone()
    if row is None:
        return None
    result = BuildStage(
        stage=str(row[0]),
        item_count=int(row[1]),
        membership_sha256=str(row[2]),
        completed_at=str(row[3]),
    )
    if (
        not result.stage
        or not result.completed_at
        or result.item_count < 0
        or not is_sha256(result.membership_sha256)
    ):
        raise BuildStateIntegrityError(f"completed stage {stage!r} is malformed")
    return result


def read_completed_stages(conn: sqlite3.Connection) -> tuple[BuildStage, ...]:
    """Return every completed stage after validating each stored record."""
    names = [
        str(row[0])
        for row in conn.execute(
            "SELECT stage FROM build_stages ORDER BY stage"
        ).fetchall()
    ]
    stages = tuple(read_stage(conn, name) for name in names)
    if any(stage is None for stage in stages):  # pragma: no cover - same query scope
        raise BuildStateIntegrityError("completed stage disappeared while reading")
    return tuple(stage for stage in stages if stage is not None)


def verify_stage_membership(
    conn: sqlite3.Connection,
    *,
    stage: str,
    actual_item_ids: Iterable[str],
    ordered_unique: bool = False,
) -> None:
    """Prove actual candidate rows match a completed stage's sealed members."""
    expected = read_stage(conn, stage)
    if expected is None:
        raise BuildStateIntegrityError(f"stage {stage!r} is not complete")
    membership = _ordered_unique_membership if ordered_unique else _membership
    item_count, membership_sha256 = membership(actual_item_ids)
    if (
        expected.item_count != item_count
        or expected.membership_sha256 != membership_sha256
    ):
        raise BuildStateIntegrityError(
            f"stage {stage!r} membership does not match candidate rows"
        )


def _parse_finalized_build_receipt(raw: str) -> FinalizedBuildReceipt:
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise BuildStateIntegrityError(
            "finalized build receipt is not valid JSON"
        ) from exc
    expected_keys = {
        "build_id",
        "handoff_sha256",
        "ledger_count",
        "ledger_sha256",
        "rows_count",
        "rows_sha256",
        "semantic_contract_sha256",
        "source_revision_sha256",
        "started_at",
        "vectors_count",
        "vectors_sha256",
    }
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise BuildStateIntegrityError("finalized build receipt has an invalid schema")
    try:
        receipt = FinalizedBuildReceipt(
            build_id=str(payload["build_id"]),
            semantic_contract_sha256=str(payload["semantic_contract_sha256"]),
            source_revision_sha256=str(payload["source_revision_sha256"]),
            started_at=str(payload["started_at"]),
            rows_count=int(payload["rows_count"]),
            rows_sha256=str(payload["rows_sha256"]),
            vectors_count=int(payload["vectors_count"]),
            vectors_sha256=str(payload["vectors_sha256"]),
            ledger_count=int(payload["ledger_count"]),
            ledger_sha256=str(payload["ledger_sha256"]),
            handoff_sha256=str(payload["handoff_sha256"]),
        )
    except (TypeError, ValueError) as exc:
        raise BuildStateIntegrityError("finalized build receipt is malformed") from exc
    if not receipt.build_id or not receipt.started_at:
        raise BuildStateIntegrityError("finalized build receipt has empty identity fields")
    if receipt.rows_count < 0 or receipt.vectors_count < 0 or receipt.ledger_count < 0:
        raise BuildStateIntegrityError("finalized build receipt has negative counts")
    for value in (
        receipt.semantic_contract_sha256,
        receipt.source_revision_sha256,
        receipt.rows_sha256,
        receipt.vectors_sha256,
        receipt.ledger_sha256,
        receipt.handoff_sha256,
    ):
        if not is_sha256(value):
            raise BuildStateIntegrityError("finalized build receipt has a malformed hash")
    return receipt


def read_finalized_build_receipt(
    conn: sqlite3.Connection,
) -> FinalizedBuildReceipt | None:
    row = conn.execute(
        "SELECT value FROM daecore_meta WHERE key = ?",
        (FINALIZED_BUILD_RECEIPT_META,),
    ).fetchone()
    return None if row is None else _parse_finalized_build_receipt(str(row[0]))


def clear_finalized_build_receipt(conn: sqlite3.Connection) -> None:
    conn.execute(
        "DELETE FROM daecore_meta WHERE key = ?",
        (FINALIZED_BUILD_RECEIPT_META,),
    )


def corpus_membership(conn: sqlite3.Connection) -> Iterable[str]:
    """Return the complete, collision-safe canonical row membership.

    Chunks, then source documents: the item prefixes sort in that order, so the stream stays strictly
    increasing.
    """

    chunks = (
        f"chunk:{row[0]}"
        for row in conn.execute("SELECT id FROM chunks WHERE memory_id IS NULL ORDER BY id")
    )
    return chain(chunks, document_membership(conn))


def vector_membership(conn: sqlite3.Connection) -> Iterable[str]:
    """Return searchable corpus ids with materialized dense vectors."""

    return (
        str(row[0])
        for row in conn.execute(
            "SELECT c.id FROM chunks c "
            "JOIN chunk_search_atoms r ON r.chunk_id=c.id "
            "JOIN vec_chunks v ON v.rowid=r.atom_id "
            "WHERE c.memory_id IS NULL ORDER BY c.id"
        )
    )


def _chunk_payload_membership(
    conn: sqlite3.Connection, table: str, prefix: str, predicate: str,
) -> Iterable[str]:
    columns = ", ".join(CHUNK_COLUMNS)
    rows = conn.execute(f"SELECT {columns} FROM {table} {predicate} ORDER BY id")
    for row in rows:
        # Digest bytes are bound as their hex form, the identity a row
        # exposes and the one the JSON payload can carry.
        payload = json.dumps(
            [value.hex() if isinstance(value, bytes) else value
             for value in (row[column] for column in CHUNK_COLUMNS)],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        yield f"{prefix}:{row['id']}\x00{payload}"


def _corpus_payload_membership(conn: sqlite3.Connection) -> Iterable[str]:
    """Return ordered row identities bound to every persisted column value."""

    return chain(
        _chunk_payload_membership(conn, "chunks", "chunk", "WHERE memory_id IS NULL"),
        document_payload_membership(conn),
    )


def corpus_payload_sha256(conn: sqlite3.Connection) -> str:
    """A digest of the corpus passages and documents with every value they store: what a proof that reads the
    candidate's documents relied on."""
    return _ordered_unique_membership(_corpus_payload_membership(conn))[1]


def _vector_payload_membership(conn: sqlite3.Connection) -> Iterable[str]:
    """Return ordered vector identities bound to the exact shared payload bytes."""

    for row in conn.execute(
        "SELECT c.id, v.embedding_ref FROM chunks c "
        "JOIN chunk_search_atoms r ON r.chunk_id=c.id "
        "JOIN vec_chunks v ON v.rowid=r.atom_id "
        "WHERE c.memory_id IS NULL ORDER BY c.id"
    ):
        digest = bytes(row[1]).hex()
        yield f"{row[0]}\x00{digest}"


def _verify_search_integrity(conn: sqlite3.Connection) -> None:
    from daecore.storage.index.search_atoms import search_integrity_faults

    faults = search_integrity_faults(conn)
    if faults:
        raise BuildStateIntegrityError(
            f'candidate search ownership is inconsistent: {", ".join(faults)}'
        )
    document_faults = document_integrity_faults(conn)
    if document_faults:
        raise BuildStateIntegrityError(
            f'candidate source documents are inconsistent: {", ".join(document_faults)}'
        )
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.index.lexical import verify_integrity

    try:
        verify_integrity(conn)
    except SchemaMismatchError as exc:
        raise BuildStateIntegrityError(
            "candidate keyword payload does not match candidate rows"
        ) from exc
    from daecore.storage.index.payloads import verify_payloads

    try:
        verify_payloads(conn)
    except SchemaMismatchError as exc:
        raise BuildStateIntegrityError('candidate shared retrieval data does not match its references') from exc


def verify_finalized_build_receipt(
    conn: sqlite3.Connection,
    receipt: FinalizedBuildReceipt,
) -> None:
    rows_count, rows_sha256 = _ordered_unique_membership(
        _corpus_payload_membership(conn)
    )
    vectors_count, vectors_sha256 = _ordered_unique_membership(
        _vector_payload_membership(conn)
    )
    if (rows_count, rows_sha256) != (receipt.rows_count, receipt.rows_sha256):
        raise BuildStateIntegrityError(
            "finalized build receipt does not match candidate corpus rows"
        )
    if (vectors_count, vectors_sha256) != (
        receipt.vectors_count,
        receipt.vectors_sha256,
    ):
        raise BuildStateIntegrityError(
            "finalized build receipt does not match candidate vectors"
        )
    if _ordered_unique_membership(file_ledger.membership(conn)) != (receipt.ledger_count, receipt.ledger_sha256):
        raise BuildStateIntegrityError(
            "finalized build receipt does not match candidate file ledger"
        )
    _verify_handoff(conn, receipt)
    _verify_search_integrity(conn)


def finalize_build_state(conn: sqlite3.Connection) -> None:
    """Replace private checkpoint tables with one compact completion receipt."""
    missing = [
        stage
        for stage in ("rows", "embed")
        if read_stage(conn, stage) is None
    ]
    if missing:
        raise BuildStateIntegrityError(
            f"candidate cannot finalize before stages complete: {missing}"
        )
    manifest = read_build_manifest(conn)
    rows = read_stage(conn, "rows")
    vectors = read_stage(conn, "embed")
    assert rows is not None and vectors is not None
    verify_stage_membership(
        conn,
        stage="rows",
        actual_item_ids=corpus_membership(conn),
        ordered_unique=True,
    )
    verify_stage_membership(
        conn,
        stage="embed",
        actual_item_ids=vector_membership(conn),
        ordered_unique=True,
    )
    verify_stage_membership(conn, stage="ledger", actual_item_ids=file_ledger.membership(conn), ordered_unique=True)
    rows_count, rows_sha256 = _ordered_unique_membership(
        _corpus_payload_membership(conn)
    )
    vectors_count, vectors_sha256 = _ordered_unique_membership(
        _vector_payload_membership(conn)
    )
    ledger_count, ledger_sha256 = _ordered_unique_membership(file_ledger.membership(conn))
    from daecore.storage.index.lexical import prepare_commit

    prepare_commit(conn)
    _verify_search_integrity(conn)
    receipt = FinalizedBuildReceipt(
        build_id=manifest.build_id,
        semantic_contract_sha256=manifest.semantic_contract_sha256,
        source_revision_sha256=manifest.source_revision_sha256,
        started_at=manifest.started_at,
        rows_count=rows_count,
        rows_sha256=rows_sha256,
        vectors_count=vectors_count,
        vectors_sha256=vectors_sha256,
        ledger_count=ledger_count,
        ledger_sha256=ledger_sha256,
        handoff_sha256=_seal_handoff(conn),
    )
    conn.execute(
        "INSERT INTO daecore_meta(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (FINALIZED_BUILD_RECEIPT_META, receipt.canonical_json),
    )
    for table in (
        "build_stages",
        "build_ledger",
        "build_ledger_copied",
        "build_manifest",
    ):
        conn.execute(f"DROP TABLE {table}")


def reopen_stages(conn: sqlite3.Connection) -> None:
    """Withdraw every sealed stage of a candidate a build is about to change again. Caller owns the transaction."""
    conn.execute("DELETE FROM build_stages")


__all__ = [
    "BuildManifest",
    "BuildStateIntegrityError",
    "BuildStage",
    "FINALIZED_BUILD_RECEIPT_META",
    "HANDOFF_COMPLETE",
    "FinalizedBuildReceipt",
    "LedgerBuildRecord",
    "LedgerHandoff",
    "clear_finalized_build_receipt",
    "complete_ledger_handoff",
    "complete_stage",
    "corpus_membership",
    "corpus_payload_sha256",
    "finalize_build_state",
    "initialize_ledger_build_state",
    "ledger_basis_sha256",
    "read_build_manifest",
    "read_ledger_build_record",
    "read_ledger_handoff",
    "record_ledger_dropped",
    "record_ledger_handed_over",
    "record_ledger_resumed",
    "reopen_stages",
    "read_completed_stages",
    "read_finalized_build_receipt",
    "read_stage",
    "verify_finalized_build_receipt",
    "verify_stage_membership",
    "vector_membership",
]
