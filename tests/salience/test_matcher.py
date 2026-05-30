"""Procedural fire matcher — trigger evaluation against a situation."""
from __future__ import annotations

from daecore.memory.schema import MemoryRecord, MemoryTier
from daecore.salience.matcher import match
from daecore.salience.rules import SalienceRule, TriggerCondition
from daecore.salience.situation import SituationVector


def _rule(rid: str, trigger: TriggerCondition) -> SalienceRule:
    rec = MemoryRecord(
        id=rid, content='x', tier=next(iter(MemoryTier)), memory_kind='procedural',
    )
    return SalienceRule(rule_id=rid, record=rec, trigger=trigger, project_id=None)


def test_zone_match_fires():
    rule = _rule('r', TriggerCondition(zone_match=('payments',)))
    assert match(SituationVector(zone='payments'), [rule]) == [rule]
    assert match(SituationVector(zone='auth'), [rule]) == []


def test_tool_match_fires():
    rule = _rule('r', TriggerCondition(tool_match=('Edit', 'Write')))
    assert match(SituationVector(tool='Edit'), [rule]) == [rule]
    assert match(SituationVector(tool='Read'), [rule]) == []
    assert match(SituationVector(tool=None), [rule]) == []


def test_content_pattern_substring_case_insensitive():
    rule = _rule('r', TriggerCondition(content_pattern='Refund'))
    assert match(SituationVector(prompt='handle the refund flow'), [rule]) == [rule]
    assert match(SituationVector(prompt='nothing relevant'), [rule]) == []


def test_content_pattern_is_literal_not_regex():
    # Regex metacharacters match literally (no compilation -> no ReDoS surface).
    rule = _rule('r', TriggerCondition(content_pattern='a|b'))
    assert match(SituationVector(prompt='handle a|b literally'), [rule]) == [rule]
    assert match(SituationVector(prompt='just a then b'), [rule]) == []  # 'a|b' substring absent


def test_require_all_vs_any():
    trig_all = TriggerCondition(zone_match=('payments',), tool_match=('Edit',), require_all=True)
    rule_all = _rule('all', trig_all)
    assert match(SituationVector(zone='payments', tool='Edit'), [rule_all]) == [rule_all]
    assert match(SituationVector(zone='payments', tool='Read'), [rule_all]) == []  # not all

    trig_any = TriggerCondition(zone_match=('payments',), tool_match=('Edit',), require_all=False)
    rule_any = _rule('any', trig_any)
    assert match(SituationVector(zone='payments', tool='Read'), [rule_any]) == [rule_any]  # any


def test_empty_trigger_never_fires():
    rule = _rule('r', TriggerCondition())  # no positive condition
    assert match(SituationVector(zone='payments', tool='Edit', prompt='anything'), [rule]) == []


def test_match_returns_only_firing_rules():
    fires = _rule('fires', TriggerCondition(zone_match=('payments',)))
    quiet = _rule('quiet', TriggerCondition(zone_match=('auth',)))
    result = match(SituationVector(zone='payments'), [fires, quiet])
    assert result == [fires]
