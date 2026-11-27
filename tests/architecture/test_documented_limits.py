"""The limits the architecture guides state match the code that enforces them."""
from pathlib import Path

import pytest

from daecore.chunking.structural import SECTION_SPLIT_OVERLAP_CHARS
from daecore.daemon.attachments import FINAL_DETACH_GRACE_SEC
from daecore.inference.sequence_budget import RETRIEVAL_PASSAGE_TOTAL_TOKENS
from daecore.input_budget import MAX_SECTION_CHARS
from daecore.model_ids import EMBEDDING_DIMENSION
from daecore.retrieval.channel_fusion import RERANK_MAX
from daecore.retrieval.dense import coarse_head
from daecore.retrieval.lexical import MAX_TERMS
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
    ('README.md', f'stops {FINAL_DETACH_GRACE_SEC:.0f} seconds after its last connection ends'),
    ('chunking.md', f'holds at most {MAX_SECTION_CHARS:,} characters'),
    ('chunking.md', f'the limit is {RETRIEVAL_PASSAGE_TOTAL_TOKENS:,} tokens'),
    ('chunking.md', f'repeat up to {SECTION_SPLIT_OVERLAP_CHARS} characters'),
    ('search.md', f"one bit for each of its embedding's {EMBEDDING_DIMENSION} dimensions"),
    ('search.md', f'A code takes {EMBEDDING_DIMENSION // 8} bytes'),
    ('search.md', f'a shortlist: {coarse_head(249_999):,} while fewer than 250,000 texts are eligible, '
                  f'{coarse_head(2_499_999):,} below 2.5 million, {coarse_head(24_999_999):,} below 25 million '
                  f'and {coarse_head(25_000_000):,} beyond'),
    ('search.md', f'its best {RERANK_MAX} texts for each form'),
    ('search.md', f'its first {MAX_TERMS} distinct words'),
    ('search.md', f'Fusion keeps the first {RERANK_MAX} texts'),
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
