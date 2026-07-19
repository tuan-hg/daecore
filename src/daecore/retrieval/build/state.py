"""Transactional state stored inside an unserved index generation."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from daecore.retrieval.build.contract import (
    BUILD_STATE_VERSION,
    BuildSemanticContract,
    SourceRevision,
    SourceSnapshotItem,
    WorkspaceSourcePosture,
    _is_sha256,
)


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
_FINALIZED_BUILD_RECEIPT_VERSION = 1


@dataclass(frozen=True)
class FinalizedBuildReceipt:
    """Compact proof retained only across a pre-publication failure."""

    version: int
    build_id: str
    semantic_contract_sha256: str
    source_revision_sha256: str
    started_at: str
    rows_count: int
    rows_sha256: str
    vectors_count: int
    vectors_sha256: str

    @property
    def canonical_json(self) -> str:
        return json.dumps(
            {
                "build_id": self.build_id,
                "rows_count": self.rows_count,
                "rows_sha256": self.rows_sha256,
                "semantic_contract_sha256": self.semantic_contract_sha256,
                "source_revision_sha256": self.source_revision_sha256,
                "started_at": self.started_at,
                "vectors_count": self.vectors_count,
                "vectors_sha256": self.vectors_sha256,
                "version": self.version,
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

CREATE TABLE IF NOT EXISTS build_sources (
    workspace_id TEXT NOT NULL,
    source_name TEXT NOT NULL,
    normalized_path TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    PRIMARY KEY (workspace_id, source_name, normalized_path)
);

CREATE TABLE IF NOT EXISTS build_workspace_postures (
    workspace_id TEXT PRIMARY KEY,
    include_auto INTEGER NOT NULL CHECK (include_auto IN (0, 1))
);

CREATE TABLE IF NOT EXISTS build_stages (
    stage TEXT PRIMARY KEY,
    item_count INTEGER NOT NULL,
    membership_sha256 TEXT NOT NULL,
    completed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS build_desired_chunks (
    id TEXT PRIMARY KEY
);

"""


def _insert_sources(conn: sqlite3.Connection, revision: SourceRevision) -> None:
    conn.executemany(
        "INSERT INTO build_sources("
        "workspace_id, source_name, normalized_path, content_sha256"
        ") VALUES (?, ?, ?, ?)",
        (
            (
                item.workspace_id,
                item.source_name,
                item.normalized_path,
                item.content_sha256,
            )
            for item in revision.items
        ),
    )
    conn.executemany(
        "INSERT INTO build_workspace_postures(workspace_id, include_auto) "
        "VALUES (?, ?)",
        (
            (posture.workspace_id, int(posture.include_auto))
            for posture in revision.workspace_postures
        ),
    )


def initialize_build_state(
    conn: sqlite3.Connection,
    *,
    contract: BuildSemanticContract,
    source_revision: SourceRevision,
    build_id: str,
    started_at: str,
) -> None:
    """Create one candidate's durable state before recording batch work."""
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
        ") VALUES (1, ?, ?, ?, ?, 'building', ?, 0)",
        (
            build_id,
            contract.sha256,
            contract.canonical_json,
            source_revision.sha256,
            started_at,
        ),
    )
    _insert_sources(conn, source_revision)
    conn.commit()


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
    if not manifest.build_id or not manifest.phase or not manifest.started_at:
        raise BuildStateIntegrityError("candidate build manifest has empty identity fields")
    if not _is_sha256(manifest.semantic_contract_sha256):
        raise BuildStateIntegrityError("candidate semantic contract hash is malformed")
    if not _is_sha256(manifest.source_revision_sha256):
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


def read_source_revision(conn: sqlite3.Connection) -> SourceRevision:
    """Read and verify the complete source inventory sealed by the manifest."""
    manifest = read_build_manifest(conn)
    rows = conn.execute(
        "SELECT workspace_id, source_name, normalized_path, content_sha256 "
        "FROM build_sources ORDER BY workspace_id, source_name, normalized_path"
    ).fetchall()
    posture_rows = conn.execute(
        "SELECT workspace_id, include_auto FROM build_workspace_postures "
        "ORDER BY workspace_id"
    ).fetchall()
    try:
        revision = SourceRevision.from_items(
            (
                SourceSnapshotItem(
                    workspace_id=str(row[0]),
                    source_name=str(row[1]),
                    normalized_path=str(row[2]),
                    content_sha256=str(row[3]),
                )
                for row in rows
            ),
            workspace_postures=(
                WorkspaceSourcePosture(
                    workspace_id=str(row[0]),
                    include_auto=bool(row[1]),
                )
                for row in posture_rows
            ),
        )
    except ValueError as exc:
        raise BuildStateIntegrityError(
            "candidate source inventory contains malformed records"
        ) from exc
    if revision.sha256 != manifest.source_revision_sha256:
        raise BuildStateIntegrityError(
            "candidate source revision hash does not match stored inventory"
        )
    return revision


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
        or not _is_sha256(result.membership_sha256)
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
        "rows_count",
        "rows_sha256",
        "semantic_contract_sha256",
        "source_revision_sha256",
        "started_at",
        "vectors_count",
        "vectors_sha256",
        "version",
    }
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise BuildStateIntegrityError("finalized build receipt has an invalid schema")
    try:
        receipt = FinalizedBuildReceipt(
            version=int(payload["version"]),
            build_id=str(payload["build_id"]),
            semantic_contract_sha256=str(payload["semantic_contract_sha256"]),
            source_revision_sha256=str(payload["source_revision_sha256"]),
            started_at=str(payload["started_at"]),
            rows_count=int(payload["rows_count"]),
            rows_sha256=str(payload["rows_sha256"]),
            vectors_count=int(payload["vectors_count"]),
            vectors_sha256=str(payload["vectors_sha256"]),
        )
    except (TypeError, ValueError) as exc:
        raise BuildStateIntegrityError("finalized build receipt is malformed") from exc
    if receipt.version != _FINALIZED_BUILD_RECEIPT_VERSION:
        raise BuildStateIntegrityError("finalized build receipt version is unsupported")
    if not receipt.build_id or not receipt.started_at:
        raise BuildStateIntegrityError("finalized build receipt has empty identity fields")
    if receipt.rows_count < 0 or receipt.vectors_count < 0:
        raise BuildStateIntegrityError("finalized build receipt has negative counts")
    for value in (
        receipt.semantic_contract_sha256,
        receipt.source_revision_sha256,
        receipt.rows_sha256,
        receipt.vectors_sha256,
    ):
        if not _is_sha256(value):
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


def _corpus_membership(conn: sqlite3.Connection) -> Iterable[str]:
    return (
        str(row[0])
        for row in conn.execute(
            "SELECT id FROM chunks WHERE memory_id IS NULL ORDER BY id"
        )
    )


def _vector_membership(conn: sqlite3.Connection) -> Iterable[str]:
    return (
        str(row[0])
        for row in conn.execute(
            "SELECT chunks.id FROM chunks "
            "JOIN vec_chunks ON vec_chunks.rowid = chunks.rowid "
            "WHERE chunks.memory_id IS NULL ORDER BY chunks.id"
        )
    )


def verify_finalized_build_receipt(
    conn: sqlite3.Connection,
    receipt: FinalizedBuildReceipt,
) -> None:
    rows_count, rows_sha256 = _ordered_unique_membership(_corpus_membership(conn))
    vectors_count, vectors_sha256 = _ordered_unique_membership(
        _vector_membership(conn)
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


def restore_finalized_build_state(
    conn: sqlite3.Connection,
    *,
    contract: BuildSemanticContract,
    source_revision: SourceRevision,
    source_rebase: bool,
) -> None:
    """Rehydrate checkpoint tables after adopting a compact final receipt."""
    receipt = read_finalized_build_receipt(conn)
    if receipt is None:
        raise BuildStateIntegrityError("candidate has no finalized build receipt")
    verify_finalized_build_receipt(conn, receipt)
    if receipt.semantic_contract_sha256 != contract.sha256:
        raise BuildStateIntegrityError("finalized build contract changed during adoption")
    clear_finalized_build_receipt(conn)
    initialize_build_state(
        conn,
        contract=contract,
        source_revision=source_revision,
        build_id=receipt.build_id,
        started_at=receipt.started_at,
    )
    if source_rebase:
        return
    complete_stage(
        conn,
        stage="rows",
        item_ids=_corpus_membership(conn),
        completed_at=receipt.started_at,
        ordered_unique=True,
    )
    complete_stage(
        conn,
        stage="embed",
        item_ids=_vector_membership(conn),
        completed_at=receipt.started_at,
        ordered_unique=True,
    )
    conn.commit()


def finalize_build_state(conn: sqlite3.Connection) -> None:
    """Replace private checkpoint tables with one compact completion receipt."""
    missing = [stage for stage in ("rows", "embed") if read_stage(conn, stage) is None]
    if missing:
        raise BuildStateIntegrityError(
            f"candidate cannot finalize before stages complete: {missing}"
        )
    manifest = read_build_manifest(conn)
    rows = read_stage(conn, "rows")
    vectors = read_stage(conn, "embed")
    assert rows is not None and vectors is not None
    receipt = FinalizedBuildReceipt(
        version=_FINALIZED_BUILD_RECEIPT_VERSION,
        build_id=manifest.build_id,
        semantic_contract_sha256=manifest.semantic_contract_sha256,
        source_revision_sha256=manifest.source_revision_sha256,
        started_at=manifest.started_at,
        rows_count=rows.item_count,
        rows_sha256=rows.membership_sha256,
        vectors_count=vectors.item_count,
        vectors_sha256=vectors.membership_sha256,
    )
    conn.execute(
        "INSERT INTO daecore_meta(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (FINALIZED_BUILD_RECEIPT_META, receipt.canonical_json),
    )
    for table in (
        "build_desired_chunks",
        "build_workspace_postures",
        "build_sources",
        "build_stages",
        "build_manifest",
    ):
        conn.execute(f"DROP TABLE {table}")


def rebase_source_revision(
    conn: sqlite3.Connection,
    source_revision: SourceRevision,
) -> None:
    """Replace source membership while retaining semantic artifacts."""
    conn.execute("DELETE FROM build_stages")
    conn.execute("DELETE FROM build_desired_chunks")
    conn.execute("DELETE FROM build_sources")
    conn.execute("DELETE FROM build_workspace_postures")
    _insert_sources(conn, source_revision)
    conn.execute(
        "UPDATE build_manifest SET source_revision_sha256 = ?, "
        "phase = 'building', finalized = 0 WHERE singleton = 1",
        (source_revision.sha256,),
    )


__all__ = [
    "BuildManifest",
    "BuildStateIntegrityError",
    "BuildStage",
    "FINALIZED_BUILD_RECEIPT_META",
    "FinalizedBuildReceipt",
    "WalCheckpointCadence",
    "clear_finalized_build_receipt",
    "complete_stage",
    "finalize_build_state",
    "initialize_build_state",
    "read_build_manifest",
    "read_completed_stages",
    "read_finalized_build_receipt",
    "read_source_revision",
    "read_stage",
    "rebase_source_revision",
    "restore_finalized_build_state",
    "verify_finalized_build_receipt",
    "verify_stage_membership",
]
