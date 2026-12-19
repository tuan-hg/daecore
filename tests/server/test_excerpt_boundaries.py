"""Reply excerpts keep whole words when a boundary fits inside their allowance."""
import json
from datetime import UTC, datetime

import pytest

from daecore.documents.excerpts import bounded_prefix
from daecore.retrieval.context_composer import fit_excerpts
from daecore.server.packets import NEIGHBOR_EXCERPT_BYTES, activity_packet, memory_neighbors
from daecore.server.reads.link_presentation import EXCERPT_MAX
from daecore.server.reads.link_presentation import excerpt as link_excerpt
from daecore.storage.index.text_match import (
    MatchSpan,
    QueryLimits,
    TextMatcher,
    compile_query,
    excerpt,
)
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.memory_revisions import observation_fixture
from tests._helpers.recall_packet import with_recording_dates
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
    assert cut and len(shown) <= 240 and 'needle' in shown and shown in body
    if length == 130:
        # The compound is longer than the window can give back, so its start is cut,
        # while the far edge still ends on a whole word.
        assert shown.endswith('tail')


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
    (neighbor,) = memory_neighbors([(observation_fixture(make_record(body, created_at=datetime(2026, 10, 21, tzinfo=UTC))), .5)],
                                   near_duplicate_at=.94)
    assert neighbor['content'].rstrip(',').endswith('boundary')
    assert len(json.dumps(neighbor['content'], ensure_ascii=False).encode('utf-8')) - 2 <= NEIGHBOR_EXCERPT_BYTES
    assert neighbor['shortened'] is True


def test_activity_packet_does_not_recut_a_word_at_its_character_limit():
    body = 'longwordxx ' * 100
    packet = activity_packet({'items': with_recording_dates([
        {'reference': mem_ref('activity'), 'activity_at': '2026-10-21T00:00:00Z',
         'activity_kind': 'created', 'text': body}])}, duration_ms=0)
    item = packet['items'][0]
    assert len(item['content']) <= 800 and item['content'].endswith('longwordxx')
    assert (item['shortened'], item['original_chars']) == (True, len(body))


@pytest.mark.parametrize('body', ['x' * 2_000, '漢' * 2_000, 'a\u0301' * 2_000])
def test_unbroken_writing_still_returns_a_bounded_exact_fragment(body):
    shown, cut = excerpt(body, None, 240)
    assert cut and 0 < len(shown) <= 240 and body.startswith(shown)
    shown, cut = link_excerpt(body)
    assert cut and 0 < len(shown) <= EXCERPT_MAX and body.startswith(shown)


def _utf8(text):
    return len(text.encode('utf-8'))


def test_chinese_and_japanese_text_breaks_between_characters_and_keeps_its_allowance():
    """Ideographs and kana are words of their own, so a cut keeps nearly its whole
    allowance instead of falling back to the last space before a long run."""
    text = 'Daecore の設計について説明します。' + 'これは長い説明の文章です。' * 30
    shown = bounded_prefix(text, 600, size=_utf8)
    assert text.startswith(shown) and 597 <= _utf8(shown) <= 600
    body = 'これは長い説明の文章が続きます' * 20 + ' Daecore ' + 'これは長い説明の文章が続きます' * 40
    start = body.index('Daecore')
    window, cut = excerpt(body, MatchSpan(start, start + len('Daecore')), 240)
    assert cut and 'Daecore' in window and len(window) >= 230
    # The iteration mark and zero count among them.
    assert bounded_prefix('가々人〇、', 4) == '가々人〇'
    # Korean spaces its words, so its openings still end on a whole word.
    korean = '다음 회의에서 결정된 사항을 정리합니다 ' * 20
    opening = bounded_prefix(korean, 64, size=_utf8)
    assert korean.startswith(opening) and korean[len(opening)] == ' '


def test_a_cut_keeps_voicing_marks_with_their_kana_and_breaks_phonetic_extensions():
    """A combining voicing mark belongs to the kana before it, so no cut separates
    them; Katakana phonetic extensions break between characters like other kana."""
    voiced = 'prefix ' + 'か\u3099' * 40
    opening = bounded_prefix(voiced, 64, size=_utf8)
    assert voiced.startswith(opening) and 'か\u3099' in opening and voiced[len(opening)] != '\u3099'
    window, cut = excerpt('か\u3099' * 200, None, 240)
    assert cut and not window.startswith('\u3099') and not window.endswith('か')
    phonetic = 'prefix ' + '\u31f0' * 100
    assert len(bounded_prefix(phonetic, 64, size=_utf8)) > len('prefix')


def test_a_long_run_shows_in_part_when_no_word_ends_near_the_bound():
    """A whole-word cut gives back at most a quarter of what fits; past that, a long
    unbroken run such as a URL is cut at the bound and shown in part."""
    url = 'https://example.com/' + 'segment/' * 40
    opening = bounded_prefix(f'See {url} for the design notes', 64, size=_utf8)
    assert opening.startswith('See https://example.com/') and 48 <= _utf8(opening) <= 64
    # A boundary within reach is still preferred.
    words = 'word ' * 20
    assert bounded_prefix(words, 64) == 'word ' * 12 + 'word'


def test_a_character_whose_marks_exceed_the_bound_is_left_out_whole():
    """When even the first character and its marks cannot fit, nothing is shown rather than the
    character without its marks; the cut is still disclosed (operator, 2026-10-21)."""
    assert bounded_prefix('árest', 1) == ''
    stacked = 'a' + '́' * 300 + ' and the rest of the body'
    assert bounded_prefix(stacked, 64, size=_utf8) == ''
    (neighbor,) = memory_neighbors([(observation_fixture(make_record(stacked, created_at=datetime(2026, 10, 21, tzinfo=UTC))), .5)],
                                   near_duplicate_at=.94)
    assert neighbor['content'] == '' and neighbor['shortened'] is True
    atom = {'excerpt': stacked, 'original_length': len(stacked), 'excerpt_exact': True}
    fit_excerpts([atom], 64)
    assert atom['excerpt'] == '' and not atom['excerpt_exact']
    assert excerpt(stacked, None, 240) == ('', True)
    assert link_excerpt('a' + '́' * 600) == ('', True)


def test_a_match_window_keeps_the_marks_of_its_last_character_when_they_fit():
    """A match whose character carries a long run of marks keeps all of them when the whole
    cluster fits the window, shifting toward them rather than cutting them."""
    body = 'prefix words ' * 20 + 'か' + '゙' * 150 + ' suffix words' * 20
    start = body.index('か')
    window, cut = excerpt(body, MatchSpan(start, start + 1), 240)
    assert cut and len(window) <= 240 and window in body and not window.startswith('゙')
    assert 'か' + '゙' * 150 in window
    # A character with more marks than the window holds cannot be kept whole, so the window
    # leaves the match out rather than cutting its marks.
    longer = 'prefix words ' * 20 + 'か' + '゙' * 300 + ' suffix words' * 20
    start = longer.index('か')
    window, cut = excerpt(longer, MatchSpan(start, start + 1), 240)
    assert cut and window in longer and window.strip() and not {'か', '゙'} & set(window)


def test_the_last_quarter_is_measured_as_the_caller_measures_its_bound():
    """A byte-bounded opening over three-byte characters gives back at most a quarter of its
    bytes, not a quarter of its characters, before cutting the run at the bound."""
    text = 'a' * 33 + ' ' + '가' * 30
    opening = bounded_prefix(text, 64, size=_utf8)
    assert text.startswith(opening) and 48 <= _utf8(opening) <= 64
