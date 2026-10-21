"""The one successful result contract for durable remember operations."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from daecore.memory.records.schema import MemoryRecord


class RememberDisposition(str, Enum):
    """Authoritative disposition decided inside the canonical writer lock."""

    CREATED = "created"
    REAFFIRMED = "reaffirmed"


class ClassificationState(str, Enum):
    """Classifier readiness of the retained record, derived at commit time.

    ``COMPLETE`` means the record carries a complete attributable stamp;
    ``PENDING`` means a durable classification stage is queued for it;
    ``UNAVAILABLE`` means it has neither, so only ``daecore memory
    reclassify`` can stamp it.
    """

    COMPLETE = "complete"
    PENDING = "pending"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class RememberWriteResult:
    """One successful durable remember outcome for every caller and renderer."""

    record: MemoryRecord
    disposition: RememberDisposition
    classification: ClassificationState
    warnings: tuple[str, ...] = ()
    similar_memory_id: str | None = None
    # The closest current memories, nearest first, as read under the writer
    # lock: candidates to compare, never detected duplicates. Each one's
    # cosine closeness to the new memory follows in the same order.
    neighbors: tuple[MemoryRecord, ...] = ()
    neighbor_closeness: tuple[float, ...] = ()

    @property
    def workspace_id(self) -> str | None:
        """The durable record's origin-workspace attribution."""
        return self.record.workspace_id

    @property
    def origin_subtype(self) -> str | None:
        """The durable record's trusted producer attribution."""
        return self.record.origin_subtype

    def as_payload(self) -> dict[str, object]:
        """Stable content shared by terminal JSON and human/MCP renderers."""
        payload = {
            "memory_id": self.record.id,
            "disposition": self.disposition.value,
            "workspace_id": self.record.workspace_id,
            "origin_subtype": self.record.origin_subtype,
            "classification": self.classification.value,
            "warnings": list(self.warnings),
        }
        if self.similar_memory_id is not None:
            payload['similar_memory_id'] = self.similar_memory_id
        return payload


__all__ = ["ClassificationState", "RememberDisposition", "RememberWriteResult"]
