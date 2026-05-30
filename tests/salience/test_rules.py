"""Salience rules — TriggerCondition parsing + SalienceRule/registry build."""
from __future__ import annotations

from daecore.memory.schema import MemoryRecord, MemoryTier
from daecore.salience.rules import (
    SalienceRule,
    SalienceRuleRegistry,
    TriggerCondition,
)


def _rec(rid, *, kind='procedural', trigger=None, scope=None) -> MemoryRecord:
    return MemoryRecord(
        id=rid,
        content=f'rule {rid}',
        tier=next(iter(MemoryTier)),
        memory_kind=kind,
        trigger_condition=trigger,
        scope=scope,
    )


# --- TriggerCondition.from_dict ---------------------------------------------

def test_from_dict_parses_v1_keys():
    t = TriggerCondition.from_dict({
        'zone_match': ['payments'],
        'tool_match': ['Edit', 'Write'],
        'content_pattern': 'refund',
        'require_all': True,
        'cooldown_seconds': 60,
        'max_fires_per_session': 3,
        'activation_threshold': 0.4,
    })
    assert t.zone_match == ('payments',)
    assert t.tool_match == ('Edit', 'Write')
    assert t.content_pattern == 'refund'
    assert t.require_all is True
    assert t.cooldown_seconds == 60
    assert t.max_fires_per_session == 3
    assert t.activation_threshold == 0.4


def test_from_dict_none_and_empty():
    assert TriggerCondition.from_dict(None) is None
    assert TriggerCondition.from_dict({}) is None


def test_is_empty_when_no_positive_condition():
    # cooldown/threshold alone do not make a fireable trigger.
    assert TriggerCondition.from_dict({'cooldown_seconds': 60}).is_empty is True
    assert TriggerCondition.from_dict({'zone_match': ['x']}).is_empty is False


# --- SalienceRule.from_record -----------------------------------------------

def test_from_record_builds_procedural_rule():
    rule = SalienceRule.from_record(
        _rec('r1', trigger={'zone_match': ['payments']}, scope='proj-a')
    )
    assert rule is not None
    assert rule.rule_id == 'r1'
    assert rule.project_id == 'proj-a'
    assert rule.trigger.zone_match == ('payments',)


def test_from_record_rejects_non_procedural():
    assert SalienceRule.from_record(
        _rec('r1', kind='semantic', trigger={'zone_match': ['payments']})
    ) is None


def test_from_record_rejects_missing_or_empty_trigger():
    assert SalienceRule.from_record(_rec('r1', trigger=None)) is None
    assert SalienceRule.from_record(_rec('r1', trigger={'cooldown_seconds': 60})) is None


# --- SalienceRuleRegistry ---------------------------------------------------

def test_registry_filters_to_fire_eligible_rules():
    records = [
        _rec('good1', trigger={'zone_match': ['payments']}),
        _rec('good2', trigger={'content_pattern': 'refund'}),
        _rec('no_trigger', trigger=None),
        _rec('empty_trigger', trigger={'cooldown_seconds': 10}),
        _rec('not_proc', kind='episodic', trigger={'zone_match': ['x']}),
    ]
    registry = SalienceRuleRegistry(records)
    assert len(registry) == 2
    assert {r.rule_id for r in registry.rules} == {'good1', 'good2'}
