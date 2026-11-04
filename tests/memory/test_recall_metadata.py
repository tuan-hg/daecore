"""Recall keeps evidence compact; exact inspection retains usage metadata."""
from __future__ import annotations

import tempfile
from datetime import UTC, datetime

from daecore.memory.search import MemorySearchHit
from daecore.memory.store import MemoryStore
from daecore.retrieval.context_composer import (
    compose_context_bundle,
    context_items,
    prepare_memory_context,
)
from daecore.retrieval.prefix_selection import select_prefix
from tests._helpers.evidence_ids import mem_ref, shown
from tests._helpers.memory_store import store_config
from tests._helpers.read_facts import observed_facts
from tests._helpers.recall_packet import packaged


def _atom(kind: str, text: str, tag: str, *, channel: str | None = None) -> dict:
    owned = kind == 'owned_memory'
    return {
        'channel': channel or ('generated_memory' if owned else 'corpus'),
        'kind': kind,
        'memory_id': mem_ref(tag) if owned else f'corp_{tag}',
        'text': text,
        'score': 0.9,
        '_atoms': [tag],
    }


def test_owned_imported_and_corpus_passages_share_one_whole_text_policy():
    text = ('one coherent insight, stated once, ' * 40).strip()
    atoms = [_atom('owned_memory', text, 'a'),
             _atom('source_projection', text, 'b', channel='generated_memory'),
             _atom('source_projection', text, 'c')]
    packed = compose_context_bundle("query", atoms, selection={"depth": len(atoms)})["items"]
    assert [atom['excerpt'] for atom in packed] == [text, text, text]
    assert all(atom['excerpt_exact'] for atom in packed)




def test_usage_state_is_preserved_for_inspection_without_repeating_it_in_recall(monkeypatch) -> None:
    now = datetime(2026, 9, 5, tzinfo=UTC)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        store = MemoryStore(store_config(td))
        store.remember(
            'The CUDA reranker needs the same CPU shape allowance as Vulkan.',
            now=now,
        )
        def unused_events_read(*_args, **_kwargs):
            raise AssertionError('recall must not load lifecycle history for hidden metadata')

        monkeypatch.setattr(store, 'subject_events_for_records', unused_events_read)
        memory_context = prepare_memory_context(
            hits=[MemorySearchHit(record=record, score=1., reasons=['hybrid=1'],
                memory_revision=store.observe(record.id).memory_revision, read_facts=observed_facts(store, record.id),
            ) for record in store.list_records(include_inactive=True)],
            now=now,
        )
        [item] = memory_context['items']
        assert 'credited_deliveries' not in item['lifecycle']
        assert item['created_at'].startswith('2026-09-05')

        prefix = select_prefix(context_items([], memory_context), calibration=None, binding=None, healthy=False)
        bundle = compose_context_bundle(
            'CUDA reranker CPU allowance', prefix.items, selection=prefix.metadata(), memory_context=memory_context,
        )
        packet = packaged(bundle)
        assert 'lifecycle' not in packet['items'][0]
        from daecore.memory.evidence_inspection import InspectionOptions, inspect_evidence

        inspected = inspect_evidence(item['memory_id'], store=store, options=InspectionOptions(now=now))
        assert inspected['lifecycle']['effective_tier'] == 'short'
        assert inspected['lifecycle']['credited_deliveries'] == 0
        assert inspected['lifecycle']['last_credited_at'] is None
        assert inspected['record']['created_at'].startswith('2026-09-05')
        assert packet['items'][0]['id'] == shown(item['memory_id'])
        assert not {'memory_id', 'reference', 'kind'} & packet['items'][0].keys()
        store.close()
