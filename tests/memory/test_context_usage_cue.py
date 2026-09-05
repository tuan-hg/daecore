"""The owned-memory usage line and the longer owned excerpt in recall packets."""
from __future__ import annotations

import tempfile
import types
from datetime import UTC, datetime
from pathlib import Path

from daecore.memory.store import MemoryStore
from daecore.retrieval.context_composer import (
    CONTEXT_BUDGET_CHARS,
    EXCERPT_LADDER_CHARS,
    MEMORY_EXCERPT_LADDER_CHARS,
    _continuity_cue,
    _pack,
    compose_context_bundle,
    render_context_bundle,
    retrieve_memory_context,
)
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


def test_owned_memory_travels_whole_up_to_its_longer_first_step() -> None:
    text = ('one coherent insight, stated once, ' * 40).strip()  # ~1,400 chars
    assert 1_200 < len(text) < 1_500
    short = ('a memory that fits inside the owned step ' * 22).strip()  # ~900
    assert EXCERPT_LADDER_CHARS[0] < len(short) <= MEMORY_EXCERPT_LADDER_CHARS[0]

    owned_short = _atom('owned_memory', short, 'a')
    owned_long = _atom('owned_memory', text, 'b')
    corpus = _atom('source_projection', short, 'c')
    delivered, omitted = _pack(
        [owned_short, owned_long, corpus], max_results=10, budget_chars=10_000,
    )
    assert omitted == []
    by_tag = {atom['_atoms'][0]: atom for atom in delivered}
    assert by_tag['a']['excerpt_exact'] is True
    assert by_tag['a']['excerpt_chars'] == len(short)
    assert by_tag['b']['excerpt_exact'] is False
    assert by_tag['b']['excerpt_chars'] <= MEMORY_EXCERPT_LADDER_CHARS[0]
    # Corpus projections keep the shorter ladder.
    assert by_tag['c']['excerpt_exact'] is False
    assert by_tag['c']['excerpt_chars'] <= EXCERPT_LADDER_CHARS[0]


def test_mirrored_memory_shares_the_memory_ladder() -> None:
    """A consented memory file is the same author's writing as an owned
    memory and opens with its title and description, so its excerpt gets the
    memory step; corpus text of the same length keeps the shorter ladder."""
    text = ('a mirrored paragraph that outgrows the corpus step ' * 18).strip()
    assert EXCERPT_LADDER_CHARS[0] < len(text) <= MEMORY_EXCERPT_LADDER_CHARS[0]
    mirrored = _atom('source_projection', text, 'm', channel='generated_memory')
    corpus = _atom('source_projection', text, 'c')
    delivered, omitted = _pack(
        [mirrored, corpus], max_results=10, budget_chars=CONTEXT_BUDGET_CHARS,
    )
    assert omitted == []
    by_tag = {atom['_atoms'][0]: atom for atom in delivered}
    assert by_tag['m']['excerpt_exact'] is True
    assert by_tag['m']['excerpt_chars'] == len(text)
    assert by_tag['c']['excerpt_exact'] is False
    assert by_tag['c']['excerpt_chars'] <= EXCERPT_LADDER_CHARS[0]


def test_a_default_recall_of_ten_full_owned_memories_travels_whole() -> None:
    """The evidence budget is the default item cap times the owned first
    step, so ten memories at the step are delivered whole and nothing is
    omitted for budget reasons."""
    text = ('one coherent insight, stated once, ' * 40).strip()
    atoms = [_atom('owned_memory', text, f'm{index}') for index in range(10)]
    delivered, omitted = _pack(
        atoms, max_results=10, budget_chars=CONTEXT_BUDGET_CHARS,
    )
    assert omitted == []
    assert len(delivered) == 10
    # Every memory keeps its owned first step (a word-boundary cut just under
    # 1,200) and none is stepped down the ladder.
    assert all(atom['excerpt_shortened'] is False for atom in delivered)
    assert all(
        EXCERPT_LADDER_CHARS[0] < atom['excerpt_chars'] <= MEMORY_EXCERPT_LADDER_CHARS[0]
        for atom in delivered
    )


def test_a_first_step_excerpt_never_exceeds_its_step() -> None:
    """The shortening marker is cut from the step itself: text with no word
    boundary lands at exactly the step, so ten such memories still fill the
    default budget without stepping the last one down the ladder."""
    text = 'x' * 1_300
    atoms = [_atom('owned_memory', text, f'm{index}') for index in range(10)]
    delivered, omitted = _pack(
        atoms, max_results=10, budget_chars=CONTEXT_BUDGET_CHARS,
    )
    assert omitted == []
    assert [atom['excerpt_chars'] for atom in delivered] == (
        [MEMORY_EXCERPT_LADDER_CHARS[0]] * 10
    )
    assert all(atom['excerpt_shortened'] is False for atom in delivered)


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
        memory_context = retrieve_memory_context(
            store, 'CUDA reranker CPU allowance', limit=5, now=now,
        )
        [item] = memory_context['items']
        assert item['lifecycle']['credited_deliveries'] == 0
        assert item['created_at'].startswith('2026-09-05')

        bundle = compose_context_bundle(
            'CUDA reranker CPU allowance', [], memory_context, max_results=5, now=now,
        )
        rendered = render_context_bundle(bundle)
        assert 'continuity: short-term · active · created 2026-09-05 · not yet used' in rendered
        assert ' id=mem_' not in rendered
        assert f'<evidence id="{item["memory_id"]}"' in rendered
