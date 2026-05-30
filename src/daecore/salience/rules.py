"""Salience rules — typed explicit firing conditions parsed from records.

A SalienceRule wraps a procedural MemoryRecord (memory_kind='procedural' with a
trigger_condition) and its parsed TriggerCondition. The registry builds the
active rule set from a collection of records; matching is delegated to the
matcher module. v1 triggers cover zone/tool/content; file_anchor_match and
causal_chain_match are deferred to later slots.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from daecore.memory.coordinates import MemoryKind
from daecore.memory.schema import MemoryRecord


@dataclass(frozen=True)
class TriggerCondition:
    """Parsed, validated v1 trigger payload (see memory.validation)."""
    zone_match: tuple[str, ...] = ()
    tool_match: tuple[str, ...] = ()
    content_pattern: str | None = None
    require_all: bool = False
    cooldown_seconds: int = 0
    max_fires_per_session: int = 0  # 0 = unlimited
    activation_threshold: float = 0.0

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> TriggerCondition | None:
        if not d:
            return None
        return cls(
            zone_match=tuple(d.get('zone_match') or ()),
            tool_match=tuple(d.get('tool_match') or ()),
            content_pattern=d.get('content_pattern'),
            require_all=bool(d.get('require_all', False)),
            cooldown_seconds=int(d.get('cooldown_seconds') or 0),
            max_fires_per_session=int(d.get('max_fires_per_session') or 0),
            activation_threshold=float(d.get('activation_threshold') or 0.0),
        )

    @property
    def is_empty(self) -> bool:
        """A trigger with no positive condition can never fire (fail-safe)."""
        return not (self.zone_match or self.tool_match or self.content_pattern)


@dataclass(frozen=True)
class SalienceRule:
    """A fire-eligible explicit rule: a procedural record + its trigger."""
    rule_id: str
    record: MemoryRecord
    trigger: TriggerCondition
    project_id: str | None

    @property
    def epistemic_class(self) -> str | None:
        return self.record.epistemic_class

    @property
    def action_vector(self) -> str | None:
        return self.record.action_vector

    @classmethod
    def from_record(cls, record: MemoryRecord) -> SalienceRule | None:
        """Build a rule from a record, or None if it is not a fire-eligible
        procedural rule (wrong kind, or no usable trigger)."""
        if record.memory_kind != MemoryKind.PROCEDURAL.value:
            return None
        trigger = TriggerCondition.from_dict(record.trigger_condition)
        if trigger is None or trigger.is_empty:
            return None
        return cls(
            rule_id=record.id,
            record=record,
            trigger=trigger,
            project_id=record.scope,
        )


class SalienceRuleRegistry:
    """The active explicit rules, built from a collection of records.

    Decoupled from the store: the caller supplies records (the engine reads
    them from the project store). Non-procedural records and records without a
    usable trigger are filtered out.
    """

    def __init__(self, records: Iterable[MemoryRecord]):
        self._rules: list[SalienceRule] = [
            rule
            for rule in (SalienceRule.from_record(rec) for rec in records)
            if rule is not None
        ]

    @property
    def rules(self) -> list[SalienceRule]:
        return list(self._rules)

    def __len__(self) -> int:
        return len(self._rules)


__all__ = ['SalienceRule', 'SalienceRuleRegistry', 'TriggerCondition']
