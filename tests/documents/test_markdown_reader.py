"""Captured Markdown becomes located facts from the same parse as its outline."""
import json
from cProfile import Profile
from pathlib import Path

import pytest
from markdown_it import MarkdownIt

from daecore.document_formats import MARKDOWN_DOCUMENT_SUFFIXES
from daecore.documents.fidelity import check_completeness
from daecore.documents.markdown_reader import read_markdown
from daecore.documents.outline import outline_document

FIXTURES = Path(__file__).parents[1] / 'fixtures'
FIDELITY = FIXTURES / 'parser' / 'fidelity'
CASES = [case for case in json.loads((FIDELITY / 'manifest.json').read_bytes())['cases']
         if case['storage'] == 'markdown']


@pytest.mark.parametrize('case', CASES, ids=[case['id'] for case in CASES])
def test_markdown_fidelity(case):
    path = FIDELITY / case['input']
    check_completeness(read_markdown(path.read_bytes(), path.name, case['options']), case)


@pytest.mark.parametrize('path', sorted(p.relative_to(FIXTURES) for p in FIXTURES.rglob('*')
                                        if p.suffix.lower() in MARKDOWN_DOCUMENT_SUFFIXES), ids=str)
def test_reader_and_document_outline_agree_on_headings_anchors_and_links(path):
    result = read_markdown((FIXTURES / path).read_bytes(), path.name)
    text = result.document.text
    expected = outline_document(text, markdown=True)

    # Compare in the stored outline's UTF-8 bytes, independently of the reader's conversion.
    def byte(offset):
        return len(text[:offset].encode('utf-8'))

    assert [(s.title, s.level, 0 if s.parent is None else s.parent + 1,
             byte(s.span.start), byte(s.span.end), byte(s.own_end), byte(s.subtree_end))
            for s in result.outline] == [
                (e.title, e.level, e.parent, e.start, e.heading_end, e.own_end, e.subtree_end)
                for e in expected.headings]
    assert [(u.level, u.span) for u in result.units if u.kind == 'heading'] == [
        (s.level, s.span) for s in result.outline]
    slugs = [(h.start, h.ordinal, 'heading', h.slug) for h in expected.headings if h.slug]
    destinations = [(a.offset, a.entry, a.kind, a.name) for a in expected.anchors]
    assert [(byte(a.offset), 0 if a.section is None else a.section + 1, a.kind, a.name)
            for a in result.anchors] == sorted(slugs + destinations)
    assert [(byte(link.span.start), byte(link.span.end), link.form, link.kind, link.target_kind, link.target,
             link.fragment, link.section) for link in result.links] == [
                 (link.start, link.end, link.form, link.kind, link.target_kind, link.target,
                  link.fragment, link.section) for link in expected.links]


def test_marked_utf16_keeps_literal_text_and_unicode_link_and_anchor_positions():
    text = '# Café {#spot}\n\n> # Café\n\n😀 [voir](guide.md#é)\n'
    result = read_markdown(text.replace('\n', '\r\n').encode('utf-16'), 'guide.mdx')
    assert result.storage_kind == 'markdown'
    assert result.document.text == text
    assert result.document.replaced_count == 0
    assert result.title == 'Café'
    assert [(a.name, a.kind, a.section, a.offset) for a in result.anchors] == [
        ('spot', 'attribute', 0, 0), ('café-spot', 'heading', 0, 0),
        ('café', 'heading', 0, text.index('>'))]
    link, = result.links
    assert (text[link.span.start:link.span.end], link.target, link.fragment) == ('[voir](guide.md#é)', 'guide.md', 'é')


def test_a_front_matter_title_escaped_as_a_surrogate_pair_is_its_character():
    paired = read_markdown(b'---\ntitle: "\\ud83d\\ude00 Notes"\n---\nWords.\n', 'notes.md')
    half = read_markdown(b'---\ntitle: "\\ud83d Notes"\n---\nWords.\n', 'notes.md')

    # YAML decodes each escape alone; the pair is one character, and half a pair is no title.
    assert paired.title == '\U0001F600 Notes'
    assert half.title == 'notes'


def test_a_table_inside_a_quote_keeps_the_written_cells_at_their_occurrences():
    text = '> A | B\n> --- | ---\n> a\\|b | a\\|b\n> |   | 新 | more |\n'
    result = read_markdown(text.encode(), 'quoted.md')
    table, = result.units
    assert table.kind == 'table'
    assert [(c.row, c.column, c.span.start, text[c.span.start:c.span.end]) for c in table.cells] == [
        (0, 0, text.index('A'), 'A'), (0, 1, text.index('B'), 'B'),
        (1, 0, text.index('a\\|b'), 'a\\|b'), (1, 1, text.rindex('a\\|b'), 'a\\|b'),
        (2, 0, text.index('| 新'), ''), (2, 1, text.index('新'), '新'),
        (2, 2, text.index('more'), 'more'),
    ]


def test_loose_list_item_keeps_its_paragraphs_and_separates_embedded_code():
    text = '- First\n\n  Second\n\n  ~~~\n  # Code\n  ~~~\n\n  After\n- Last\n'
    result = read_markdown(text.encode(), 'items.md')
    assert [(u.kind, text[u.span.start:u.span.end]) for u in result.units] == [
        ('list item', '- First\n\n  Second\n'), ('code', '  ~~~\n  # Code\n  ~~~\n'),
        ('list item', '  After\n'), ('list item', '- Last\n')]
    assert result.outline == result.anchors == ()


@pytest.mark.parametrize(('prefix', 'kind'), [('>' * 25 + ' ', 'paragraph'), ('- ' * 25, 'list item')])
def test_nesting_cutoff_preserves_the_unparsed_source(prefix, kind):
    quoted = prefix + '# Nested words\n'
    text = '# Outside\n\n' + quoted
    result = read_markdown(text.encode(), 'nested.md')
    assert [s.title for s in result.outline] == ['Outside']
    heading, recovered = result.units
    assert heading.kind == 'heading'
    assert (recovered.kind, text[recovered.span.start:recovered.span.end]) == (kind, quoted)
    note, = result.notes
    assert (note.kind, note.span, note.location.lines, note.extent, note.measure) == (
        'recovered', recovered.span, (2, 3), 1, 'lines')


def test_empty_quote_at_the_nesting_ceiling_has_no_omitted_body():
    # The twentieth quote has no child text for the block parser to skip.
    result = read_markdown(b'>' * 20 + b'\n', 'empty-quote.md')
    assert result.disposition == 'empty'
    assert result.units == result.notes == ()


def test_reference_definitions_and_links_come_from_one_commonmark_parse():
    raw = b'# Shelf\n\nSee [label][key].\n\n[key]: notes.md\n'
    with Profile() as profile:
        result = read_markdown(raw, 'shelf.md')
    assert sum(entry.callcount for entry in profile.getstats() if entry.code == MarkdownIt.parse.__code__) == 1
    assert [(link.target, raw[link.span.start:link.span.end]) for link in result.links] == [
        ('notes.md', b'[label][key]')]
    assert [raw[u.span.start:u.span.end] for u in result.units] == [
        b'# Shelf\n', b'See [label][key].\n', b'[key]: notes.md\n']


def test_filename_fallback_takes_only_its_date_prefix():
    result = read_markdown(b'Plain words\n', '2024-03-03T233000-0300.md')
    assert result.date == '2024-03-03'


def test_bare_toml_date_and_numeric_lead_use_declared_fields():
    raw = b'+++\nname = "Batch"\ncount = 8\nwhen = 2024-03-03T23:30:00-03:00\n+++\n'
    result = read_markdown(raw, '2020-05-05.md', {'title_field': 'name', 'lead_field': 'count', 'date_field': 'when'})
    # A timestamp that names its offset keeps its instant, in UTC, as the passage's other date does.
    assert (result.title, result.lead, result.date) == ('Batch', 'Batch — 8', '2024-03-04T02:30:00Z')


@pytest.mark.parametrize(('written', 'date'), [
    ('2024-03-03T23:30:00-03:00', '2024-03-04T02:30:00Z'), ('2024-03-03T23:30:00.25-03:00', '2024-03-04T02:30:00.250000Z'),
    ('"2024-03-03T23:30:00-03:00 local evening"', '2024-03-04T02:30:00Z'), ('2024-03-03T23:30:00', '2024-03-03'),
    ('2024-03-03', '2024-03-03'), ('soon', None)])
def test_a_stated_date_keeps_an_instant_where_its_timestamp_names_an_offset_and_a_day_otherwise(written, date):
    result = read_markdown(f'---\ndate: {written}\n---\n# Note\n\nWords.\n'.encode(), 'note.md')
    assert result.date == date
