"""Procedural fire matcher — evaluates explicit trigger conditions.

Given a situation and the active rules, returns the rules whose trigger fires.
v1 content matching is a case-insensitive substring test (not a regex):
triggers are operator/seed-authored and run on every host event, so literal
matching keeps the firing hot path free of regex catastrophic-backtracking
(ReDoS) failure modes that a pathological stored pattern could otherwise
trigger. Richer pattern matching is a deferred enhancement gated on a
linear-time engine (e.g. RE2); it is intentionally not Python `re` here.
"""
from __future__ import annotations

from daecore.salience.rules import SalienceRule, TriggerCondition
from daecore.salience.situation import SituationVector


def _content_matches(pattern: str, text: str) -> bool:
    """Case-insensitive literal substring match — no regex, no backtracking."""
    return pattern.casefold() in text.casefold()


def _trigger_matches(situation: SituationVector, trigger: TriggerCondition) -> bool:
    if trigger.is_empty:
        return False
    checks: list[bool] = []
    if trigger.zone_match:
        checks.append(situation.zone in trigger.zone_match)
    if trigger.tool_match:
        checks.append(situation.tool in trigger.tool_match)
    if trigger.content_pattern:
        checks.append(_content_matches(trigger.content_pattern, situation.prompt))
    if not checks:
        return False
    return all(checks) if trigger.require_all else any(checks)


def match(situation: SituationVector, rules: list[SalienceRule]) -> list[SalienceRule]:
    """Return the rules whose explicit trigger fires for this situation."""
    return [rule for rule in rules if _trigger_matches(situation, rule.trigger)]


__all__ = ['match']
