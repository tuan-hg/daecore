"""Operator inspection behavior for generated-memory records."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.memory import MemoryEventType
from daecore.memory.inspection import (
    MemoryInspectionError,
    inspect_memory_record,
    write_inspection_audit,
)
from daecore.memory.store import MemoryStore

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, content_types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )


def _config(root):
    return SimpleNamespace(
        repo_root=root / 'project',
        memory_root=root / 'home' / 'memory',
    )


def test_inspect_memory_record_returns_record_events_edges_and_links(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    linked = _remember_typed(store, 'linked memory', ['mechanism'])
    record = _remember_typed(
        store, 'inspectable memory', ['decision'],
        tags=['ops'],
        evidence={'source': 'test'},
        metadata={'provenance': 'unit-test'},
        linked_memory_ids=[linked.id],
    )
    store.append_event_type(record.id, MemoryEventType.USED, reason='operator test')
    store.reinforce_edges([record.id, linked.id])

    payload = inspect_memory_record(config, record.id, audit=False)

    assert payload['kind'] == 'memory_record_inspection'
    assert payload['record']['id'] == record.id
    assert payload['record']['content'] == 'inspectable memory'
    assert payload['record']['metadata'] == {'provenance': 'unit-test'}
    assert [item['id'] for item in payload['linked_records']] == [linked.id]
    assert payload['linked_records'][0]['attention'] == 'candidate'
    assert payload['linked_records'][0]['current'] is True
    assert {event['event_type'] for event in payload['events']} >= {'created', 'used'}
    # COACTIVATED edges are symmetric and canonicalized to source_id < target_id
    # (a content-addressed-id sort), so assert the edge CONNECTS the two records
    # rather than hard-coding a direction.
    edge = payload['edges'][0]
    assert {edge['source_id'], edge['target_id']} == {record.id, linked.id}


def test_inspect_memory_record_raises_for_missing_record(tmp_path):
    with pytest.raises(MemoryInspectionError, match='not found'):
        inspect_memory_record(_config(tmp_path), 'mem_missing', audit=False)


def test_write_inspection_audit_appends_archon_event(tmp_path):
    config = _config(tmp_path)

    path = write_inspection_audit(
        config,
        subcommand='record',
        args={'memory_id': 'mem_123'},
    )

    lines = path.read_text(encoding='utf-8').splitlines()
    assert path == config.memory_root.parent / 'archon.jsonl'
    assert len(lines) == 1
    event = json.loads(lines[0])
    assert event['kind'] == 'inspect_invoked'
    assert event['subcommand'] == 'record'
    assert event['args'] == {'memory_id': 'mem_123'}
    assert event['operator']
