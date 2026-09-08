"""Usage evidence is preserved while all channels follow the same text budget."""
from __future__ import annotations

import tempfile
import types
from datetime import UTC, datetime
from pathlib import Path

from daecore.memory.search import MemorySearchHit
from daecore.memory.store import MemoryStore
from daecore.retrieval.context_composer import (
    CONTEXT_BUDGET_CHARS,
    _continuity_cue,
    _pack_passages,
    compose_context_bundle,
    context_items,
    prepare_memory_context,
    render_context_bundle,
)
from daecore.retrieval.prefix_selection import select_prefix
from tests._helpers.evidence_ids import mem_ref


def _config(root: Path):
    return types.SimpleNamespace(repo_root=root)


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
    packed = _pack_passages(atoms, CONTEXT_BUDGET_CHARS)
    assert [atom['excerpt'] for atom in packed] == [text, text, text]
    assert all(atom['excerpt_exact'] for atom in packed)




def test_continuity_cue_carries_dates_and_use_evidence() -> None:
    atom = {
        'created_at': '2026-06-24T03:38:58Z',
        'correction': None,
        'lifecycle': {
            'effective_tier': 'short',
            'attention': 'active',
            'tier_mode': 'auto',
            'auto_long_until': None,
            'credited_deliveries': 3,
            'last_credited_at': '2026-09-05T01:11:50Z',
        },
    }
    assert _continuity_cue(atom) == (
        'short-term · active · created 2026-06-24 · used 3×, last 2026-09-05'
    )
    atom['lifecycle']['credited_deliveries'] = 0
    atom['lifecycle']['last_credited_at'] = None
    atom['correction'] = {'corrected_memory_id': mem_ref('old')}
    assert _continuity_cue(atom) == 'short-term · active · revised 2026-06-24 · not yet used'
    # Mirrored records carry no lifecycle and therefore no cue.
    assert _continuity_cue({'lifecycle': None, 'created_at': '2026-06-24'}) is None


def test_recalled_owned_memory_renders_its_usage_line_from_live_events() -> None:
    now = datetime(2026, 9, 5, tzinfo=UTC)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        store = MemoryStore(_config(Path(td)))
        store.remember(
            'The CUDA reranker needs the same CPU shape allowance as DirectML.',
            now=now,
        )
        memory_context = prepare_memory_context(
            store,
            'CUDA reranker CPU allowance',
            hits=[MemorySearchHit(record=record, score=1., reasons=['hybrid=1']) for record in store.list_records(include_inactive=True)],
            now=now,
        )
        [item] = memory_context['items']
        assert item['lifecycle']['credited_deliveries'] == 0
        assert item['created_at'].startswith('2026-09-05')

        prefix = select_prefix(context_items([], memory_context), calibration=None, binding=None, healthy=False)
        bundle = compose_context_bundle(
            'CUDA reranker CPU allowance', prefix.items, selection=prefix.metadata(), memory_context=memory_context, now=now,
        )
        rendered = render_context_bundle(bundle)
        assert 'continuity: short-term · active · created 2026-09-05 · not yet used' in rendered
        assert ' id=mem_' not in rendered
        assert f'<evidence id="{item["memory_id"]}"' in rendered
        store.close()
