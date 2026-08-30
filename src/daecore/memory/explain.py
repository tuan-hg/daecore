"""W3C PROV-style provenance payloads for generated memory."""
from __future__ import annotations

from typing import Any

from daecore.memory.coordinates import governance, standing
from daecore.memory.store import MemoryStore
from daecore.time_utils import utc_now

EXPLAIN_SCHEMA_VERSION = "3.0"


class MemoryExplainError(ValueError):
    """Raised when a memory provenance payload cannot be built."""


def explain_memory_record(
    store: MemoryStore,
    memory_id: str,
    *,
    now=None,
) -> dict[str, Any]:
    """Return the memory provenance payload."""
    now = now or utc_now()
    record = store.get(memory_id)
    if record is None:
        raise MemoryExplainError(f"memory record not found: {memory_id}")
    from daecore.sync.consent import imported_record_is_eligible

    if not imported_record_is_eligible(record):
        raise MemoryExplainError(
            f'memory record belongs to a disconnected native source: {memory_id}'
        )

    metadata = dict(record.metadata or {})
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
        "causal_parents": causal_parents,
        "supersedes": metadata.get("supersedes"),
        "superseded_by": record.superseded_by,
        "authors_chain": list(metadata.get("authors_chain") or []),
        "record_state": {
            "tier_mode": record.tier_mode.value if record.tier_mode else None,
            "effective_tier": (
                tier.value if (tier := record.effective_tier(now)) else None
            ),
            "attention": (
                attention.value
                if (attention := record.attention_state(now))
                else None
            ),
            "dormant_at": (
                record.dormant_at.isoformat() if record.dormant_at else None
            ),
            "auto_long_until": (
                record.auto_long_until.isoformat()
                if record.auto_long_until
                else None
            ),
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
