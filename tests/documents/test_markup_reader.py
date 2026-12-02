"""Located sections and literal blocks in lightweight text markup."""
import json
from pathlib import Path

import pytest

from daecore.documents.fidelity import check_completeness
from daecore.documents.markup_reader import read_markup
from daecore.documents.model import ReaderAnchor, ReaderResult, Section
from daecore.documents.outline import explicit_text_outline
from daecore.documents.ranges import DocumentText, TextRange
from daecore.documents.text import fingerprint

FIDELITY = Path(__file__).parents[1] / 'fixtures' / 'parser' / 'fidelity'
CASES = [case for case in json.loads((FIDELITY / 'manifest.json').read_bytes())['cases']
         if Path(case.get('input') or '').suffix in {'.rst', '.adoc', '.org'}]


@pytest.mark.parametrize('case', CASES, ids=[case['id'] for case in CASES])
def test_recognized_markup_matches_its_authored_facts(case):
    path = FIDELITY / case['input']
    check_completeness(read_markup(path.read_bytes(), path.name, case['options']), case)


def test_explicit_outline_keeps_the_preamble_and_duplicate_deep_sections_in_locator_bytes():
    preamble = 'See docs/beds.rst\n'
    root = '* Café\n'
    deep = '******* 種\n'
    body = 'Observe docs/seeds.org\n'
    code = '#+BEGIN_EXAMPLE\n* Fake docs/fake.org\n#+END_EXAMPLE\n'
    text = preamble + root + deep + body + code + deep
    result = read_markup(text.replace('\n', '\r\n').encode('utf-16'), 'beds.ORG')
    outline = explicit_text_outline(result)
    assert (outline.format, outline.text, result.title, result.lead) == ('text', text, 'Café', 'Café')
    raw = text.encode()
    first, second = raw.index(deep.encode()), raw.rindex(deep.encode())
    assert [(e.ordinal, e.parent, e.level, e.path, e.duplicate, e.start, e.heading_end, e.own_end, e.subtree_end)
            for e in outline.entries] == [
        (0, None, 0, (), 0, 0, 0, len(preamble), len(raw)),
        (1, 0, 1, ('Café',), 0, len(preamble), first, first, len(raw)),
        (2, 1, 7, ('Café', '種'), 0, first, first + len(deep.encode()), second, second),
        (3, 1, 7, ('Café', '種'), 1, second, len(raw), len(raw), len(raw)),
    ]
    assert outline.entries[2].body_text_fingerprint == fingerprint(body + code)
    assert [e.slug for e in outline.entries] == [None, 'café', '種', '種-1']
    assert [(link.target, text[link.span.start:link.span.end]) for link in result.links] == [
        ('docs/beds.rst', 'docs/beds.rst'), ('docs/seeds.org', 'docs/seeds.org')]
    assert [(link.entry, link.ordinal, raw[link.start:link.end].decode(), link.written) for link in outline.links] == [
        (0, 0, 'docs/beds.rst', 'docs/beds.rst'), (2, 1, 'docs/seeds.org', 'docs/seeds.org')]


def test_explicit_text_outline_uses_supplied_boundaries_names_and_anchors():
    document = DocumentText.from_bytes('# Bé\n= Literal docs/plain.rst\n'.encode())
    result = ReaderResult(document, 'text', outline=(Section(TextRange('document', 2, 4), 'Bed', 8, None, 5, 5),),
                          anchors=(ReaderAnchor('plot', 4, 0, 'attribute'),))
    outline = explicit_text_outline(result)
    root, bed = outline.entries
    assert (root.own_end, root.subtree_end) == (2, len(document.text.encode()))
    assert (bed.title, bed.level, bed.start, bed.heading_end, bed.own_end, bed.subtree_end) == ('Bed', 8, 2, 5, 6, 6)
    anchor, = outline.anchors
    assert (anchor.entry, anchor.offset, anchor.kind, anchor.name) == (1, 5, 'attribute', 'plot')
    assert outline.links == ()


@pytest.mark.parametrize(('filename', 'mark'), [('guide.org', '*'), ('guide.adoc', '=')])
def test_prefix_requires_column_zero_a_space_and_a_title(filename, mark):
    text = f'Words\n {mark} indented\n{mark}nospace\n{mark}\ttab\n{mark}  \n\n{mark} Real'
    result = read_markup(text.encode(), filename)
    assert [(s.title, s.level) for s in result.outline] == [('Real', 1)]
    assert [(u.kind, u.location.lines) for u in result.units] == [('paragraph', (0, 5)), ('heading', (6, 7))]


def test_rst_adornment_needs_matching_lines_and_enough_width_and_reuses_each_style():
    text = ('======\n  Bed\n======\n\nA\n=\n\nToo long\n--\n\n====\nLost\n----\n\n'
            '芽\n-\n\n芽\n--\n\nCafe\u0301\n====\n\nNext\n====\n\n======\n  Bay\n======')
    result = read_markup(text.encode(), 'guide.rst')
    assert [(s.title, s.level, s.parent) for s in result.outline] == [
        ('Bed', 1, None), ('A', 2, 0), ('芽', 3, 1), ('Cafe\u0301', 2, 0), ('Next', 2, 0), ('Bay', 1, None)]


@pytest.mark.parametrize(('filename', 'before', 'literal', 'after'), [
    ('g.rst', 'Example::\n\n', '  Fake\n  ====\n\n  still literal\n', 'Real\n===='),
    ('g.rst', 'Example::\n\n', '> Fake\n>>>>>>\n', 'Real\n===='),
    ('g.rst', '', '.. code-block:: text\n   :linenos:\n\n   Fake\n   ====\n', 'Real\n===='),
    ('g.rst', '', '>>> print("Example")\nFake\n====\n', 'Real\n===='),
    ('g.adoc', '', '.....\n== Fake\n....\n== Still code\n.....\n', '= Real'),
    ('g.adoc', '', '====\n== Fake\n----\n= Still code\n----\n====\n', '= Real'),
    ('g.adoc', '[source,text]\n', '--\n== Fake\n--\n', '= Real'),
    ('g.adoc', '[literal]\n', '= Fake\nand more\n', '= Real'),
    ('g.adoc', '', '  literal text\n== Fake\n', '= Real'),
    ('g.org', '', '  #+begin_Example\n#+end_src\n* Fake\n  #+End_Example\n', '* Real'),
    ('g.org', '', ': * Fake\n  : more\n', '* Real'),
])
def test_literal_blocks_keep_their_spelling_and_resume_headings_after_the_block(filename, before, literal, after):
    text = before + literal + '\n' + after
    result = read_markup(text.encode(), filename)
    assert [(s.level, s.title) for s in result.outline] == [(1, 'Real')]
    assert [text[u.span.start:u.span.end] for u in result.units if u.kind == 'code'] == [literal]


@pytest.mark.parametrize(('filename', 'raw'), [
    ('g.adoc', b'----\n= Still code\n\n----x'), ('g.org', b'#+BEGIN_SRC text\n* Still code\n#+END_SRC_extra\n')])
def test_unclosed_code_extends_to_the_end_of_the_capture(filename, raw):
    result = read_markup(raw, filename)
    unit, = result.units
    assert (unit.kind, unit.span, unit.location.lines) == ('code', TextRange('document', 0, len(raw)),
                                                         (0, len(raw.splitlines())))
    assert result.outline == ()


def test_asciidoc_listing_can_follow_a_literal_paragraph_without_a_blank_line():
    text = ' preface\n----\nexample\n\n= Inside\n----\n= Outside\n'
    result = read_markup(text.encode(), 'g.adoc')
    assert [(u.kind, u.location.lines) for u in result.units] == [
        ('code', (0, 1)), ('code', (1, 6)), ('heading', (6, 7))]
    assert [s.title for s in result.outline] == ['Outside']


def test_rst_prose_directive_does_not_turn_its_body_into_code():
    text = '.. note::\n\n   See docs/beds.rst\n\nBeds\n====\n'
    result = read_markup(text.encode(), 'g.rst')
    assert [(u.kind, u.location.lines) for u in result.units] == [
        ('paragraph', (0, 1)), ('paragraph', (2, 3)), ('heading', (4, 6))]
    assert [link.target for link in result.links] == ['docs/beds.rst']


@pytest.mark.parametrize(('filename', 'heading', 'directive'), [
    ('g.rst', 'Title\n=====', '.. include:: missing.rst'),
    ('g.adoc', '= Title', 'include::missing.adoc[]'),
    ('g.org', '* Title', '#+INCLUDE: "missing.org"')])
def test_directives_stay_literal_and_the_declared_title_switches_apply(filename, heading, directive):
    text = directive + '\n\n' + heading
    result = read_markup(text.encode(), '2024-03-05-' + filename, {'doc_title_from_first_h1': False})
    assert result.storage_kind == 'text'
    assert (result.title, result.lead, result.date) == ('2024-03-05-g', '2024-03-05-g', '2024-03-05')
    assert [(u.kind, text[u.span.start:u.span.end]) for u in result.units] == [
        ('paragraph', directive + '\n'), ('heading', heading)]
    empty = read_markup(b'\r\n \t', filename, {'title_from_filename': False})
    assert (empty.disposition, empty.title, empty.units, empty.outline) == ('empty', None, (), ())
