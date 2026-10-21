"""Reply excerpts keep whole words when a boundary fits inside their allowance."""
import json
from datetime import UTC, datetime

import pytest

from daecore.retrieval.context_composer import fit_excerpts
from daecore.server.packets import activity_packet, memory_neighbors
from daecore.server.reads.link_graph import EXCERPT_MAX
from daecore.server.reads.link_graph import excerpt as link_excerpt
from daecore.storage.index.text_match import (
    MatchSpan,
    QueryLimits,
    TextMatcher,
    compile_query,
    excerpt,
)
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.records import make_record


def test_browse_window_keeps_the_match_and_both_edge_words_whole():
    body = 'prefixes ' * 15 + 'distinctive ' + 'suffixes ' * 30
    start = body.index('distinctive')
    shown, cut = excerpt(body, MatchSpan(start, start + len('distinctive')), 240)
    assert cut and len(shown) <= 240 and 'distinctive' in shown
    assert shown.split()[0] == 'prefixes' and shown.split()[-1] == 'suffixes'


@pytest.mark.parametrize('length', [130, 300])
def test_browse_word_alignment_keeps_a_match_inside_a_compound(length):
    body = 'a' * length + '.needle ' + 'tail ' * 100
    query = compile_query('needle', mode='all', limits=QueryLimits(2000))
    with TextMatcher() as matcher:
        span = matcher.first_span(query, body)
    shown, cut = excerpt(body, span, 240)
    assert cut and len(shown) <= 240 and 'needle' in shown
    if length == 130:
        assert body.startswith(shown) and shown.endswith('tail')


@pytest.mark.parametrize('separator', ['\n', '\t', ','])
def test_explore_ends_on_words_with_non_space_separators(separator):
    body = separator.join(['longwordxx'] * 100)
    shown, cut = link_excerpt(body)
    assert cut and 0 < len(shown) <= EXCERPT_MAX and body.startswith(shown)
    assert shown.rstrip(separator).endswith('longwordxx')


def test_recall_preserves_whole_words_between_punctuation():
    body = 'boundary,' * 100
    atom = {'excerpt': body, 'original_length': len(body), 'excerpt_exact': True}
    fit_excerpts([atom], 34)
    assert atom['excerpt'].rstrip(',').endswith('boundary')
    assert len(json.dumps(atom['excerpt'], ensure_ascii=False).encode('utf-8')) - 2 <= 34
    assert atom['original_length'] == len(body) and not atom['excerpt_exact']


def test_neighbor_openings_use_whole_words_inside_the_rendered_byte_bound():
    body = 'boundary,' * 100
    (neighbor,) = memory_neighbors([make_record(body, created_at=datetime(2026, 10, 21, tzinfo=UTC))])
    assert neighbor['content'].rstrip(',').endswith('boundary')
    assert len(json.dumps(neighbor['content'], ensure_ascii=False).encode('utf-8')) - 2 <= 64
    assert neighbor['shortened'] is True


def test_activity_packet_does_not_recut_a_word_at_its_character_limit():
    body = 'longwordxx ' * 100
    packet = activity_packet({'items': [{'reference': mem_ref('activity'), 'activity_at': '2026-10-21T00:00:00Z',
                                         'activity_kind': 'created', 'excerpt': body}]}, duration_ms=0)
    item = packet['items'][0]
    assert len(item['content']) <= 800 and item['content'].endswith('longwordxx')
    assert item['shortened'] is True


@pytest.mark.parametrize('body', ['x' * 2_000, '漢' * 2_000, 'a\u0301' * 2_000])
def test_unbroken_writing_still_returns_a_bounded_exact_fragment(body):
    shown, cut = excerpt(body, None, 240)
    assert cut and 0 < len(shown) <= 240 and body.startswith(shown)
    shown, cut = link_excerpt(body)
    assert cut and 0 < len(shown) <= EXCERPT_MAX and body.startswith(shown)
