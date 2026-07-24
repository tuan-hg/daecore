"""W3C PROV-style provenance payloads for generated memory."""
from __future__ import annotations

from typing import Any

from daecore.memory.coordinates import governance, standing
from daecore.memory.store import MemoryStore

EXPLAIN_SCHEMA_VERSION = "2.0"


class MemoryExplainError(ValueError):
    """Raised when a memory provenance payload cannot be built."""


def explain_memory_record(store: MemoryStore, memory_id: str) -> dict[str, Any]:
    """Return the memory provenance payload."""
    record = store.get(memory_id)
    if record is None:
        raise MemoryExplainError(f"memory record not found: {memory_id}")

    metadata = dict(record.metadata or {})
    evidence = dict(record.evidence or {})
    used_entities = _used_entities(record)
    causal_parents = sorted(set(record.linked_memory_ids) | set(metadata.get("causal_parents") or []))

    return {
        "schema_version": EXPLAIN_SCHEMA_VERSION,
        "entity": record.id,
        "generated_by_activity": (
            metadata.get("write_intent_id")
            or metadata.get("import_id")
            or metadata.get("synthesis_job_id")
            or "manual_remember"
        ),
        "used_entities": used_entities,
        "responsible_agent": record.origin_subtype,
        "session_id": metadata.get("session_id"),
        "workspace_id": record.workspace_id,
        "origin": record.origin.value,
        "origin_subtype": record.origin_subtype,
        "standing": standing(record.origin, record.origin_subtype).value,
        "governance": governance(record.origin).value,
        "pssf_outcome": metadata.get("pssf_outcome") or evidence.get("pssf_outcome"),
        "causal_parents": causal_parents,
        "supersedes": metadata.get("supersedes"),
        "superseded_by": record.superseded_by,
        "authors_chain": list(metadata.get("authors_chain") or []),
        "record_state": {
            "tier": record.tier.value,
            "attention": record.attention.value,
            "current": record.is_current,
            "valid_at": record.valid_at.isoformat() if record.valid_at else None,
            "invalid_at": record.invalid_at.isoformat() if record.invalid_at else None,
        },
    }


def _used_entities(record) -> list[str]:
    evidence = record.evidence or {}
    entities: list[str] = []
    for key in ("source_path", "source_url", "chunk_id", "memory_id"):
        value = evidence.get(key)
        if isinstance(value, str) and value:
            entities.append(value)
    for value in evidence.get("used_entities") or []:
        if isinstance(value, str) and value:
            entities.append(value)
    return sorted(dict.fromkeys(entities))


__all__ = ["EXPLAIN_SCHEMA_VERSION", "MemoryExplainError", "explain_memory_record"]
