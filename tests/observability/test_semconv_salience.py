"""salience.fired archon-event schema.

The fire is audited to archon.jsonl; registering it in _ARCHON_EVENTS is what
makes the audit record valid. causality_parent_event_id (the host event) is an
optional base field already declared on the archon log.
"""
from __future__ import annotations

from daecore.observability.semconv import validate_event_record


def _record(**over):
    rec = {
        'schema_version': 2,
        'kind': 'salience.fired',
        'created_at': '2026-01-01T00:00:00Z',
        'host_event_context_hash': 'abc123',
        'fired_rule_ids': ['r1'],
        'fired_record_ids': [],
        'token_cost': 12,
    }
    rec.update(over)
    return rec


def test_salience_fired_validates():
    assert validate_event_record('archon', _record()) == []


def test_salience_fired_accepts_optional_causality_parent():
    assert validate_event_record('archon', _record(causality_parent_event_id='evt-0')) == []


def test_unknown_salience_event_rejected():
    issues = validate_event_record('archon', _record(kind='salience.notathing'))
    assert any(i.code == 'unknown_event_name' for i in issues)


def test_missing_required_field_flagged():
    rec = _record()
    rec.pop('host_event_context_hash')
    issues = validate_event_record('archon', rec)
    assert any(i.code == 'missing_field' and i.field == 'host_event_context_hash' for i in issues)


def test_wrong_type_flagged():
    issues = validate_event_record('archon', _record(token_cost='twelve'))
    assert any(i.field == 'token_cost' and i.code == 'invalid_type' for i in issues)


def test_lists_must_be_lists():
    issues = validate_event_record('archon', _record(fired_rule_ids='r1'))
    assert any(i.field == 'fired_rule_ids' and i.code == 'invalid_type' for i in issues)
