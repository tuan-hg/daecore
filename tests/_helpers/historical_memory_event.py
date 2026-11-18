"""A timeline entry as the previous store encoded it, for conversion and replay tests."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from daecore.memory.records.contracts import MemoryEventType, memory_event_id
from daecore.time_utils import format_time, parse_time


@dataclass
class HistoricalEvent:
    record_id: str
    event_type: MemoryEventType
    created_at: datetime
    reason: str | None = None
    metadata: dict = field(default_factory=dict)
    event_id: str = field(default_factory=memory_event_id)
    schema_version: int = 22

    def __post_init__(self):
        self.event_type = MemoryEventType(self.event_type)

    def to_dict(self):
        return {**vars(self), 'created_at': format_time(self.created_at), 'event_type': self.event_type.value}

    @classmethod
    def from_current(cls, event):
        """Give an ordinary or reference-only entry the earlier envelope for a comparison fixture."""
        return cls.from_dict({**event.to_dict(), 'schema_version': 22})

    @classmethod
    def from_dict(cls, document):
        if document['schema_version'] != 22:
            raise ValueError('expected an earlier memory event at payload 22')
        return cls(**{**document, 'created_at': parse_time(document['created_at'])})
