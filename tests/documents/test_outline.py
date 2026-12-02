"""The document rules: normalized text, outlines, GitHub anchors and heading matching."""

from __future__ import annotations

import sys

import pytest

from daecore.documents import outline as outline_module
from daecore.documents.outline import HeadingLocator, match_heading, outline_document
from daecore.documents.slugs import SlugCounter, github_slug

# Captured from github-slugger 2.0.0 itself (its own `slug` and `BananaSlug`).
_GITHUB_SLUGS = [
    ('Hello World!', 'hello-world'),
    ('foo_bar', 'foo_bar'),
    ('a–b — c', 'ab--c'),
    ('Émile Zola', 'émile-zola'),
    ('İstanbul', 'i̇stanbul'),
    ('ΣΊΣΥΦΟΣ', 'σίσυφος'),
    ('日本語の見出し', '日本語の見出し'),
    ('🎉 Party :tada:', '-party-tada'),
    ('Tab\tSeparated', 'tabseparated'),
    ('Multi\nLine', 'multiline'),
    ('C++ & C#', 'c--c'),
    ('100%', '100'),
    ('x²', 'x'),
    ('naïve café', 'naïve-café'),
    ('[bracket] (paren)', 'bracket-paren'),
    ('`code` span', 'code-span'),
    ('§7 Storage', '7-storage'),
    ('2.3 Section Numbers', '23-section-numbers'),
    ('a.b.c', 'abc'),
]


def _span(outline, start: int, end: int) -> str:
    return outline.text.encode('utf-8')[start:end].decode('utf-8')


@pytest.mark.parametrize(('heading', 'expected'), _GITHUB_SLUGS)
def test_anchors_match_github_slugger(heading: str, expected: str) -> None:
    assert github_slug(heading) == expected


def test_repeated_anchors_are_numbered_the_way_github_numbers_them() -> None:
    counter = SlugCounter()
    claimed = [counter.claim(text) for text in ('foo', 'foo', 'foo-1', 'foo', 'Foo', 'foo-2')]
    assert claimed == ['foo', 'foo-1', 'foo-1-1', 'foo-2', 'foo-3', 'foo-2-1']


def test_every_heading_level_and_both_heading_styles_are_entries() -> None:
    text = (
        '# One\n\n## Two\n\n### Three\n\n#### Four\n\n##### Five\n\n###### Six\n\n'
        'Setext one\n==========\n\nSetext two\n----------\n'
    )
    outline = outline_document(text, markdown=True)
    assert [(entry.level, entry.title) for entry in outline.headings] == [
        (1, 'One'), (2, 'Two'), (3, 'Three'), (4, 'Four'), (5, 'Five'), (6, 'Six'),
        (1, 'Setext one'), (2, 'Setext two'),
    ]
    assert outline.headings[5].path == ('One', 'Two', 'Three', 'Four', 'Five', 'Six')
    assert outline.headings[7].path == ('Setext one', 'Setext two')


def test_only_markdown_blocks_outside_front_matter_and_code_make_headings() -> None:
    text = (
        '---\ntitle: Front\n---\n'
        '```\n# fenced\n```\n\n'
        '    # indented code\n\n'
        '<div>\n# inside html block\n</div>\n\n'
        '<div>\n\n# after blank line\n\n</div>\n\n'
        '# Real\n'
    )
    outline = outline_document(text, markdown=True)
    # CommonMark ends this kind of HTML block at a blank line.
    assert [entry.title for entry in outline.headings] == ['after blank line', 'Real']


def test_a_leading_toml_front_matter_block_is_not_a_heading() -> None:
    outline = outline_document('+++\ntitle = "x"\n+++\nBody\n', markdown=True)
    assert outline.headings == ()


def test_an_empty_front_matter_block_hides_no_later_heading() -> None:
    """An empty block closes on the line after it opens; a later rule line closes nothing."""
    outline = outline_document('---\n---\n\n## Keep\n\nKeep this.\n\n---\n\nTail.\n', markdown=True)
    assert [entry.title for entry in outline.headings] == ['Keep']


def test_quoted_and_listed_headings_are_anchors_not_sections() -> None:
    text = '# Top\n\n> ## Quoted\n\n- ## Listed\n\n## Real\n\n## Quoted\n'
    outline = outline_document(text, markdown=True)
    assert [entry.title for entry in outline.headings] == ['Top', 'Real', 'Quoted']
    nested = [(anchor.name, anchor.kind, anchor.entry) for anchor in outline.anchors]
    assert nested == [('quoted', 'heading', 1), ('listed', 'heading', 1)]
    # The quoted heading claimed "quoted" first, so the real one is numbered.
    assert outline.headings[2].slug == 'quoted-1'


def test_explicit_anchors_land_in_the_section_that_holds_them() -> None:
    text = (
        '# Top\n\n<a id="first"></a>\n\n'
        '## Next {#custom}\n\nText <span id="inline">x</span>\n'
    )
    outline = outline_document(text, markdown=True)
    by_name = {anchor.name: anchor for anchor in outline.anchors}
    assert by_name['first'].entry == 1 and by_name['first'].kind == 'html'
    assert by_name['custom'].entry == 2 and by_name['custom'].kind == 'attribute'
    assert by_name['inline'].entry == 2 and by_name['inline'].kind == 'html'
    assert outline.headings[1].title == 'Next'
    assert outline.headings[1].slug == 'next-custom'


def test_a_nested_heading_with_no_anchor_text_names_nothing_but_still_counts() -> None:
    text = '# Top\n\n> ## !!!\n\n- ## 🎉\n\n## !!!\n'
    outline = outline_document(text, markdown=True)
    # GitHub numbers every heading on the page: '' (unaddressable), then '-1', then '-2'.
    assert [(anchor.name, anchor.kind) for anchor in outline.anchors] == [('-1', 'heading')]
    assert [entry.slug for entry in outline.headings] == ['top', '-2']
    assert all(anchor.name for anchor in outline.anchors)


def test_html_comments_and_raw_text_hold_no_anchors() -> None:
    text = (
        '# Top\n\n'
        '<!-- <a id="obsolete"></a> -->\n\n'
        'Inline <!-- <span id="gone"></span> --> text.\n\n'
        '<script>var s = \'<a id="fake"></a>\';</script>\n\n'
        'Inline <script>"<a id=\'inline-fake\'>"</script> remains text.\n\n'
        'Inline <style><a id="style-fake"></style> remains text.\n\n'
        '<div id="real"></div>\n\n'
        '<meta name="keywords">\n\n'
        '<a name="legacy"></a>\n'
    )
    outline = outline_document(text, markdown=True)
    assert sorted(anchor.name for anchor in outline.anchors) == ['legacy', 'real']


def test_byte_ranges_address_the_normalized_utf8_text() -> None:
    text = 'Préambule é\n\n# Café ☕\n\nCorps é.\n\n## Sous-titre\n\nFin.\n'
    outline = outline_document(text, markdown=True)
    root, cafe, sub = outline.entries
    assert _span(outline, root.start, root.own_end) == 'Préambule é\n\n'
    assert _span(outline, cafe.start, cafe.heading_end) == '# Café ☕\n'
    assert _span(outline, cafe.heading_end, cafe.own_end) == '\nCorps é.\n\n'
    assert _span(outline, cafe.heading_end, cafe.subtree_end) == '\nCorps é.\n\n## Sous-titre\n\nFin.\n'
    assert _span(outline, sub.start, sub.subtree_end) == '## Sous-titre\n\nFin.\n'
    assert root.subtree_end == len(text.encode('utf-8'))


def test_a_subtree_ends_at_the_next_heading_at_its_level_or_above() -> None:
    text = '# A\n\n## B\n\n### C\n\n## D\n\n# E\n'
    outline = outline_document(text, markdown=True)
    a, b, c, d, e = outline.headings
    assert b.subtree_end == d.start
    assert c.subtree_end == d.start
    assert a.subtree_end == e.start
    assert d.subtree_end == e.start
    assert e.subtree_end == len(text.encode('utf-8'))
    assert [entry.parent for entry in outline.headings] == [0, 1, 2, 1, 0]


def _outline_work(count: int, monkeypatch) -> tuple[int, int]:
    """The Python steps (lines and loop jumps) and the characters hashed while outlining ``count`` sections:
    counts of work, the same on any machine."""
    # Every section also holds a list-nested heading, which becomes an anchor.
    text = ''.join(f'## Section {number}\n\n- ### Nested {number}\n\n' for number in range(count))
    steps = hashed = 0

    def step(*_event):
        nonlocal steps
        steps += 1

    def counted(digest):
        def counting(value, *rest):
            nonlocal hashed
            hashed += len(value)
            return digest(value, *rest)
        return counting

    events = sys.monitoring.events
    tool = next(tool for tool in (3, 4, sys.monitoring.PROFILER_ID) if sys.monitoring.get_tool(tool) is None)
    with monkeypatch.context() as patch:
        # Hashing runs in C, where steps cannot see it, so the text handed to it is counted too.
        patch.setattr(outline_module, 'fingerprint', counted(outline_module.fingerprint))
        patch.setattr(outline_module, 'word_fingerprint', counted(outline_module.word_fingerprint))
        # A monitoring tool of its own leaves any coverage or debugging tracer running beside it.
        sys.monitoring.use_tool_id(tool, 'outline-work')
        try:
            for event in (events.LINE, events.JUMP):
                sys.monitoring.register_callback(tool, event, step)
            sys.monitoring.set_events(tool, events.LINE | events.JUMP)
            outline_document(text, markdown=True)
        finally:
            sys.monitoring.set_events(tool, 0)
            for event in (events.LINE, events.JUMP):
                sys.monitoring.register_callback(tool, event, None)
            sys.monitoring.free_tool_id(tool)
    return steps, hashed


def test_outline_work_grows_linearly_with_headings_and_anchors(monkeypatch) -> None:
    # Four times the headings takes about four times the Python steps and hashes
    # about four times the text when the work is linear (4.01 and 4.19 here).
    # Counting, not timing, keeps a busy machine from changing the answer, so the
    # bound can sit near linear as a regression guard: comparing every heading
    # with every earlier one reached 6.4 steps, and hashing each subtree to the
    # end of the text 16.8 times the characters, while n log n work (4.8) passes.
    outline_document('# Warm\n\n- ### Up\n', markdown=True)
    small, large = _outline_work(1000, monkeypatch), _outline_work(4000, monkeypatch)
    assert large[0] / small[0] < 5
    assert large[1] / small[1] < 5


def test_repeated_headings_keep_distinct_paths_and_duplicate_numbers() -> None:
    text = '# Guide\n\n## Notes\n\none\n\n## Notes\n\ntwo\n\n# Guide\n'
    outline = outline_document(text, markdown=True)
    notes = [entry for entry in outline.headings if entry.title == 'Notes']
    assert [(entry.path, entry.duplicate, entry.slug) for entry in notes] == [
        (('Guide', 'Notes'), 0, 'notes'),
        (('Guide', 'Notes'), 1, 'notes-1'),
    ]
    guides = [entry for entry in outline.headings if entry.title == 'Guide']
    assert [(entry.duplicate, entry.slug) for entry in guides] == [(0, 'guide'), (1, 'guide-1')]


def test_a_plain_text_document_is_one_entry() -> None:
    outline = outline_document('# not a heading in text\nplain\n', markdown=False)
    assert outline.format == 'text'
    assert len(outline.entries) == 1 and outline.anchors == ()
    assert outline.entries[0].subtree_end == len(outline.text.encode('utf-8'))


def _locator(outline, title: str, *, index: int = 0) -> HeadingLocator:
    entry = [item for item in outline.headings if item.title == title][index]
    return HeadingLocator(
        path=entry.path,
        duplicate=entry.duplicate,
        own_fingerprint=entry.own_fingerprint,
        body_fingerprint=entry.body_fingerprint,
        ordinal=entry.ordinal,
        heading_count=len(outline.headings),
    )


def test_an_edited_section_matches_its_same_heading() -> None:
    before = outline_document('# A\n\nold words\n\n# B\n\nother\n', markdown=True)
    after = outline_document('# A\n\nnew words entirely\n\n# B\n\nother\n', markdown=True)
    found = match_heading(after, _locator(before, 'A'))
    assert found.rule == 'heading' and found.entry.title == 'A'


def test_a_renamed_heading_matches_by_the_words_beneath_it() -> None:
    before = outline_document('# A\n\nshared body text\n\n# B\n\nother\n', markdown=True)
    after = outline_document('# Renamed\n\nshared body text\n\n# B\n\nother\n', markdown=True)
    found = match_heading(after, _locator(before, 'A'))
    assert found.rule == 'body' and found.entry.title == 'Renamed'


def test_a_moved_section_matches_by_its_heading_and_words() -> None:
    before = outline_document('# Parent\n\n## Moved\n\nbody\n\n# Other\n', markdown=True)
    after = outline_document('# Other\n\n## Moved\n\nbody\n\n# Parent\n', markdown=True)
    found = match_heading(after, _locator(before, 'Moved'))
    assert found.rule == 'words' and found.entry.path == ('Other', 'Moved')


def test_a_tie_on_words_is_reported_not_guessed() -> None:
    before = outline_document('# A\n\nsame words\n\n# Z\n\nzed\n', markdown=True)
    after = outline_document('# B\n\nsame words\n\n# C\n\nsame words\n', markdown=True)
    found = match_heading(after, _locator(before, 'A'))
    assert found.ambiguous and {entry.title for entry in found.candidates} == {'B', 'C'}


def test_a_section_without_words_never_matches_on_words() -> None:
    before = outline_document('# Empty\n# Next\n\ntext\n', markdown=True)
    after = outline_document('# Gone\n# Other\n\ntext\n# Third\n', markdown=True)
    found = match_heading(after, _locator(before, 'Empty'))
    assert found.entry is None and not found.ambiguous


def test_position_matches_only_while_the_heading_count_holds() -> None:
    before = outline_document('# One\n\nalpha\n\n# Two\n\nbeta\n', markdown=True)
    same_count = outline_document('# Uno\n\ngamma\n\n# Two\n\nbeta\n', markdown=True)
    grown = outline_document('# Uno\n\ngamma\n\n# Two\n\nbeta\n\n# Three\n', markdown=True)
    assert match_heading(same_count, _locator(before, 'One')).rule == 'position'
    assert match_heading(grown, _locator(before, 'One')).entry is None


def test_repeated_headings_are_told_apart_by_words_then_by_duplicate_number() -> None:
    before = outline_document('# Notes\n\nfirst\n\n# Notes\n\nsecond\n', markdown=True)
    after = outline_document('# Notes\n\nnew\n\n# Notes\n\nfirst\n\n# Notes\n\nsecond\n', markdown=True)
    by_words = match_heading(after, _locator(before, 'Notes', index=1))
    assert by_words.rule == 'heading' and by_words.entry.ordinal == 3
    edited = outline_document('# Notes\n\nfirst changed\n\n# Notes\n\nsecond changed\n', markdown=True)
    by_number = match_heading(edited, _locator(before, 'Notes', index=1))
    assert by_number.rule == 'heading' and by_number.entry.ordinal == 2
