"""The one successful result contract for durable remember operations."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from daecore.memory.records.contracts import normalize_correction_reason
from daecore.memory.records.revisions import ObservedMemory, require_retirement_revision
from daecore.memory.records.schema import MemoryRecord


class RememberDisposition(str, Enum):
    """Authoritative disposition decided inside the canonical writer lock."""

    CREATED = "created"
    REAFFIRMED = "reaffirmed"
    READOPTED = "readopted"


@dataclass(frozen=True)
class ReadoptionIntent:
    """Deliberate adoption of the exact retained retirement the caller reviewed."""

    retirement_revision: str
    correction_reason: str

    def __post_init__(self) -> None:
        require_retirement_revision(self.retirement_revision)
        object.__setattr__(self, 'correction_reason', normalize_correction_reason(self.correction_reason))


@dataclass(frozen=True)
class RememberWriteResult:
    """One successful durable remember outcome for every caller and renderer."""

    record: MemoryRecord
    disposition: RememberDisposition
    memory_revision: str
    warnings: tuple[str, ...] = ()
    similar_memory_id: str | None = None
    # The closest current memories, nearest first, as read under the writer
    # lock: candidates to compare, never detected duplicates. Each one's
    # cosine closeness to the new memory follows in the same order.
    neighbors: tuple[ObservedMemory, ...] = ()
    neighbor_closeness: tuple[float, ...] = ()
    adoption_event_id: str | None = None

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
            "memory_revision": self.memory_revision,
            "disposition": self.disposition.value,
            "workspace_id": self.record.workspace_id,
            "origin_subtype": self.record.origin_subtype,
            "warnings": list(self.warnings),
        }
        if self.similar_memory_id is not None:
            payload['similar_memory_id'] = self.similar_memory_id
        if self.adoption_event_id is not None:
            payload['adoption_event_id'] = self.adoption_event_id
        return payload


__all__ = ["ReadoptionIntent", "RememberDisposition", "RememberWriteResult"]
