"""The one successful result contract for durable remember operations."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from daecore.memory.schema import MemoryRecord


class RememberDisposition(str, Enum):
    """Authoritative disposition decided inside the canonical writer lock."""

    CREATED = "created"
    REAFFIRMED = "reaffirmed"
    NEAR_DUPLICATE = "near_duplicate"


@dataclass(frozen=True)
class RememberWriteResult:
    """One successful durable remember outcome for every caller and renderer."""

    record: MemoryRecord
    disposition: RememberDisposition
    warnings: tuple[str, ...] = ()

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
        return {
            "memory_id": self.record.id,
            "disposition": self.disposition.value,
            "workspace_id": self.record.workspace_id,
            "origin_subtype": self.record.origin_subtype,
            "warnings": list(self.warnings),
        }


__all__ = ["RememberDisposition", "RememberWriteResult"]
