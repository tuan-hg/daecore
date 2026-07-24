"""Read-only health audit for the current coordinate schema."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from daecore import storage
from daecore.config.schema import validate_current_config_data
from daecore.memory.coordinates import (
    Attention,
    CorpusState,
    Origin,
    governance,
    normalize_origin_subtype,
    recallable,
    salience_floor,
    standing,
    validate_coordinate_vocabulary_uniqueness,
)
from daecore.memory.schema import MEMORY_SCHEMA_VERSION
from daecore.sqlite_identity import require_database_integrity, semantic_database_digest
from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION
from daecore.storage.schema import canonical_json, sha256_text

COORDINATE_RUNTIME_REPORT_SCHEMA = "coordinate-runtime.v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DISSOLVED_INDEX_COLUMNS = frozenset({
    "action_vector",
    "authority",
    "epistemic_class",
    "lifecycle_state",
    "memory_class",
    "validation_status",
})
_DISSOLVED_STORE_COLUMNS = _DISSOLVED_INDEX_COLUMNS | frozenset({
    "confidence",
    "curation",
    "memory_kind",
    "state",
})
_REQUIRED_STORE_TABLES = frozenset({
    "attention_query_representatives",
    "mirror_reconcile_state",
    "record_holds",
    "records",
    "attention_events",
    "relation_endpoints",
    "relations",
    "runtime_state",
})
_DISABLED_RUNTIME_STATE = {
    "evidence_promoted_producer": "disabled",
    "receipt_producer": "disabled",
    "relation_query_projection": "disabled",
    "semantic_query_policy": "disabled",
}


class CoordinateRuntimeHealthError(RuntimeError):
    """The current store/index pair fails the coordinate-schema contract."""


@dataclass(frozen=True)
class _StoreAudit:
    report: dict[str, int | str]
    record_revisions: dict[str, str]
    projection_required: frozenset[str]
    held_ids: frozenset[str]


def _columns(conn: Any, table: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f'PRAGMA table_info("{table}")')}


def _tables(conn: Any) -> set[str]:
    return {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }


def _meta(conn: Any, key: str) -> str | None:
    row = conn.execute("SELECT value FROM daecore_meta WHERE key=?", (key,)).fetchone()
    return None if row is None else str(row[0])


def _validate_origin(origin: object, subtype: object) -> None:
    resolved = Origin(str(origin))
    normalized = None if subtype is None else str(subtype)
    normalize_origin_subtype(
        resolved,
        normalized,
        allow_reserved=(resolved is Origin.AUTHORED),
    )
    standing(resolved, normalized)
    governance(resolved)


def _audit_index(conn: Any) -> tuple[dict[str, int], dict[str, str]]:
    require_database_integrity(conn)
    tables = _tables(conn)
    if "chunk_references" in tables:
        raise CoordinateRuntimeHealthError("query graph table is present before projection activation")
    if _meta(conn, "schema_version") != str(storage.SCHEMA_VERSION):
        raise CoordinateRuntimeHealthError("index schema identity is wrong")
    if _meta(conn, "graph_projection") != "disabled":
        raise CoordinateRuntimeHealthError("query graph projection is not disabled")
    columns = _columns(conn, "chunks")
    dissolved = sorted(columns & _DISSOLVED_INDEX_COLUMNS)
    if dissolved:
        raise CoordinateRuntimeHealthError(f"index retains dissolved columns: {dissolved}")
    required = {
        "attention",
        "clock_confidence",
        "corpus_state",
        "coverage_gap_evidence",
        "coverage_state",
        "memory_id",
        "origin",
        "origin_subtype",
        "qrel_target_id",
    }
    missing = sorted(required - columns)
    if missing:
        raise CoordinateRuntimeHealthError(f"index lacks structural columns: {missing}")
    rows = conn.execute(
        """
        SELECT qrel_target_id, memory_id, origin, origin_subtype, attention,
               corpus_state, coverage_state, coverage_gap_evidence, clock_confidence,
               correction_revision_identity
        FROM chunks
        """
    ).fetchall()
    target_ids: set[str] = set()
    memory_revisions: dict[str, str] = {}
    for row in rows:
        target_id = str(row[0])
        if not _SHA256_RE.fullmatch(target_id) or target_id in target_ids:
            raise CoordinateRuntimeHealthError("qrel identities are invalid or duplicated")
        target_ids.add(target_id)
        _validate_origin(row[2], row[3])
        if row[1] is None:
            corpus_state = CorpusState(str(row[5]))
            if str(row[6]) not in {"complete", "gap", "unknown"}:
                raise CoordinateRuntimeHealthError("corpus coverage state is invalid")
            if (str(row[6]) == "complete") != (row[7] is None):
                raise CoordinateRuntimeHealthError("corpus coverage evidence is inconsistent")
            if str(row[8]) not in {"high", "low", "unknown"}:
                raise CoordinateRuntimeHealthError("corpus clock confidence is invalid")
            if not recallable(in_index=True, attention=None):
                raise CoordinateRuntimeHealthError("projected corpus row is not recallable")
            if salience_floor(
                in_index=True, attention=None, corpus_state=corpus_state
            ) != (corpus_state is CorpusState.LIVE):
                raise CoordinateRuntimeHealthError(
                    "corpus salience floor drifted from corpus_state"
                )
        else:
            memory_id = str(row[1])
            if memory_id in memory_revisions:
                raise CoordinateRuntimeHealthError("index repeats a memory identity")
            revision = str(row[9])
            if not _SHA256_RE.fullmatch(revision):
                raise CoordinateRuntimeHealthError(
                    "index memory correction revision identity is invalid"
                )
            memory_revisions[memory_id] = revision
            attention = Attention(str(row[4]))
            if any(value is not None for value in (row[5], row[6], row[7], row[8])):
                raise CoordinateRuntimeHealthError("memory projection carries corpus-only fields")
            if not recallable(in_index=True, attention=attention, include_dormant=True):
                raise CoordinateRuntimeHealthError(
                    "index projects a non-recallable memory record"
                )
            if salience_floor(in_index=True, attention=attention) != (
                attention is Attention.ESTABLISHED
            ):
                raise CoordinateRuntimeHealthError(
                    "memory salience floor drifted from attention"
                )
    counts = {
        "chunks": len(rows),
        "fts": int(conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]),
        "vectors": int(conn.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0]),
    }
    if len(set(counts.values())) != 1:
        raise CoordinateRuntimeHealthError("chunk/vector/FTS counts diverge")
    return counts, memory_revisions


def _audit_store(conn: Any) -> _StoreAudit:
    require_database_integrity(conn)
    tables = _tables(conn)
    missing_tables = sorted(_REQUIRED_STORE_TABLES - tables)
    if missing_tables:
        raise CoordinateRuntimeHealthError(f"store lacks structural tables: {missing_tables}")
    if _meta(conn, "encrypted_schema_version") != str(ENCRYPTED_SCHEMA_VERSION) or _meta(
        conn, "memory_schema_version"
    ) != str(MEMORY_SCHEMA_VERSION):
        raise CoordinateRuntimeHealthError("store schema identity is wrong")
    dissolved = sorted(_columns(conn, "records") & _DISSOLVED_STORE_COLUMNS)
    if dissolved:
        raise CoordinateRuntimeHealthError(f"store retains dissolved columns: {dissolved}")
    controls = {
        str(row[0]): str(row[1])
        for row in conn.execute("SELECT key, value FROM runtime_state")
    }
    if controls != _DISABLED_RUNTIME_STATE:
        raise CoordinateRuntimeHealthError("runtime controls are not exactly disabled")
    records = conn.execute(
        "SELECT id, origin, origin_subtype, attention, content, payload, "
        "correction_revision_identity FROM records"
    ).fetchall()
    record_ids: set[str] = set()
    record_revisions: dict[str, str] = {}
    projection_required: set[str] = set()
    for row in records:
        record_id = str(row[0])
        if record_id in record_ids:
            raise CoordinateRuntimeHealthError("store repeats a record identity")
        record_ids.add(record_id)
        _validate_origin(row[1], row[2])
        Attention(str(row[3]))
        if not _SHA256_RE.fullmatch(str(row[6])):
            raise CoordinateRuntimeHealthError(
                "store correction revision identity is invalid"
            )
        record_revisions[record_id] = str(row[6])
        try:
            payload = json.loads(str(row[5]))
        except json.JSONDecodeError:
            payload = None
        held = conn.execute(
            "SELECT payload_sha256 FROM record_holds WHERE record_id=?", (record_id,)
        ).fetchone()
        if held is None:
            if not isinstance(payload, dict) or str(payload.get("id")) != record_id:
                raise CoordinateRuntimeHealthError("unheld record payload is unreadable")
            metadata = payload.get("metadata") or {}
            if not isinstance(metadata, dict):
                raise CoordinateRuntimeHealthError("unheld record metadata is unreadable")
            if (
                str(row[3]) in {Attention.CANDIDATE.value, Attention.ESTABLISHED.value}
                and metadata.get("scanner_flagged") is not True
            ):
                projection_required.add(record_id)
        elif not _SHA256_RE.fullmatch(str(held[0])):
            raise CoordinateRuntimeHealthError("record hold identity is invalid")
    endpoint_ids = {
        str(row[0]) for row in conn.execute("SELECT endpoint_id FROM relation_endpoints")
    }
    if {f"memory:{record_id}" for record_id in record_ids} - endpoint_ids:
        raise CoordinateRuntimeHealthError("store lacks a stable memory endpoint")
    for row in conn.execute(
        "SELECT source_endpoint_id, target_endpoint_id, traversable FROM relations"
    ):
        if str(row[0]) not in endpoint_ids or str(row[1]) not in endpoint_ids:
            raise CoordinateRuntimeHealthError("relation references an absent endpoint")
        if int(row[2]) != 0:
            raise CoordinateRuntimeHealthError("relation became query-traversable")
    if conn.execute(
        "SELECT COUNT(*) FROM attention_events "
        "WHERE event_type='evidence_promoted' OR promotion_eligible != 0"
    ).fetchone()[0]:
        raise CoordinateRuntimeHealthError("disabled attention evidence was populated")
    if conn.execute(
        "SELECT COUNT(*) FROM (SELECT record_id FROM attention_query_representatives "
        "GROUP BY record_id HAVING COUNT(*) > 32)"
    ).fetchone()[0]:
        raise CoordinateRuntimeHealthError("attention representative cap was exceeded")
    if conn.execute(
        "SELECT COUNT(*) FROM mirror_reconcile_state "
        "WHERE missing_readable_epochs NOT BETWEEN 0 AND 2"
    ).fetchone()[0]:
        raise CoordinateRuntimeHealthError("mirror reconciliation evidence is invalid")
    held_ids = {
        str(row[0]) for row in conn.execute("SELECT record_id FROM record_holds")
    }
    return _StoreAudit(
        report={
            "records": len(record_ids),
            "holds": len(held_ids),
            "relations": int(
                conn.execute("SELECT COUNT(*) FROM relations").fetchone()[0]
            ),
            "semantic_sha256": semantic_database_digest(conn),
        },
        record_revisions=record_revisions,
        projection_required=frozenset(projection_required),
        held_ids=frozenset(held_ids),
    )


def _verify_store_projection_pairing(
    stores: Sequence[_StoreAudit],
    projected_memory_revisions: dict[str, str],
) -> None:
    record_revisions: dict[str, str] = {}
    projection_required: set[str] = set()
    held_ids: set[str] = set()
    for store in stores:
        duplicate_ids = set(record_revisions) & set(store.record_revisions)
        if duplicate_ids:
            raise CoordinateRuntimeHealthError(
                "memory identities repeat across authoritative stores"
            )
        record_revisions.update(store.record_revisions)
        projection_required.update(store.projection_required)
        held_ids.update(store.held_ids)

    projected_ids = set(projected_memory_revisions)
    if held_ids & projected_ids:
        raise CoordinateRuntimeHealthError("held records remain projected in the index")
    missing_projection = sorted(projection_required - projected_ids)
    if missing_projection:
        raise CoordinateRuntimeHealthError(
            f"recallable records are absent from the index: {missing_projection}"
        )
    absent_records = sorted(projected_ids - set(record_revisions))
    if absent_records:
        raise CoordinateRuntimeHealthError(
            f"index projects absent memory records: {absent_records}"
        )
    expected_revisions = {
        record_id: record_revisions[record_id] for record_id in projected_ids
    }
    if projected_memory_revisions != expected_revisions:
        raise CoordinateRuntimeHealthError(
            "memory projection revision identities disagree with the store"
        )


def audit_coordinate_runtime(
    *,
    index_connection: Any,
    store_connections: Sequence[Any],
    config_data: dict[str, Any],
    runtime_identity: str,
) -> dict[str, Any]:
    """Prove the current coordinate schema and policy without mutation."""

    if not runtime_identity.strip() or not store_connections:
        raise CoordinateRuntimeHealthError(
            "runtime identity and at least one store are required"
        )
    try:
        validate_coordinate_vocabulary_uniqueness()
        validate_current_config_data(config_data)
        index_counts, projected_memory_revisions = _audit_index(index_connection)
        store_audits = [_audit_store(conn) for conn in store_connections]
        _verify_store_projection_pairing(store_audits, projected_memory_revisions)
    except (ValueError, RuntimeError) as exc:
        if isinstance(exc, CoordinateRuntimeHealthError):
            raise
        raise CoordinateRuntimeHealthError(str(exc)) from exc
    payload: dict[str, Any] = {
        "report_schema": COORDINATE_RUNTIME_REPORT_SCHEMA,
        "status": "pass",
        "runtime_identity": runtime_identity,
        "checks": {
            "config": "pass",
            "coordinates": "pass",
            "index": "pass",
            "store": "pass",
        },
        "config_sha256": sha256_text(canonical_json(config_data)),
        "index": {
            **index_counts,
            "semantic_sha256": semantic_database_digest(index_connection),
        },
        "stores": [store.report for store in store_audits],
    }
    payload["runtime_report_sha256"] = sha256_text(canonical_json(payload))
    return payload


__all__ = [
    "COORDINATE_RUNTIME_REPORT_SCHEMA",
    "CoordinateRuntimeHealthError",
    "audit_coordinate_runtime",
]
