"""The limits the architecture guides state match the code that enforces them."""
from pathlib import Path

import pytest

from daecore.chunking.structural import MAX_SECTION_CHARS, SECTION_SPLIT_OVERLAP_CHARS
from daecore.inference.sequence_budget import RETRIEVAL_PASSAGE_TOTAL_TOKENS
from daecore.retrieval.prefix_selection import (
    FALLBACK_RESULTS,
    MAX_SELECTED,
    MIN_RESULT_USEFULNESS,
    UNCONFIRMED_RESULTS,
)

GUIDES = Path(__file__).resolve().parents[2] / 'docs/architecture'
THRESHOLD = f'{MIN_RESULT_USEFULNESS:.0%}'


def _spelled(number: int) -> str:
    return {3: 'three', 10: 'ten'}.get(number, str(number))


@pytest.mark.parametrize(('guide', 'statement'), [
    ('chunking.md', f'holds at most {MAX_SECTION_CHARS:,} characters'),
    ('chunking.md', f'the limit is {RETRIEVAL_PASSAGE_TOTAL_TOKENS:,} tokens'),
    ('chunking.md', f'repeat up to {SECTION_SPLIT_OVERLAP_CHARS} characters'),
    ('search.md', f'until one falls below {THRESHOLD}, within a ceiling of {MAX_SELECTED}'),
    ('search.md', f'The leading results at {THRESHOLD} or higher, up to {MAX_SELECTED}'),
    ('search.md', f'Fewer than {_spelled(FALLBACK_RESULTS)} clear {THRESHOLD}'),
    ('search.md', f'The first {_spelled(FALLBACK_RESULTS)}, with the weaker ones'),
    ('search.md', f'Fewer than {_spelled(FALLBACK_RESULTS)} candidates exist'),
    ('search.md', f'Up to {_spelled(UNCONFIRMED_RESULTS)} results in the existing order'),
    ('search.md', f'Up to {_spelled(FALLBACK_RESULTS)}, marked unconfirmed'),
    ('search.md', f'The minimum of {_spelled(FALLBACK_RESULTS)} keeps a reply'),
    ('search.md', f'the ceiling of {MAX_SELECTED} limits context size'),
    ('search.md', f'The {THRESHOLD} figure is a selection threshold'),
])
def test_guide_states_the_limit_in_force(guide, statement):
    assert statement in ' '.join((GUIDES / guide).read_text(encoding='utf-8').split())
