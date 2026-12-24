"""What the Word reader makes of a document's styles, words and structure."""
from __future__ import annotations

import io
import re
from functools import partial

import pytest
from hypothesis import given
from hypothesis import strategies as st

from daecore.document_extraction.readers import symbol_fonts, word
from daecore.documents.native.check import read_native
from tests._helpers.extracted_documents import word_file
from tests._helpers.python_steps import python_steps


def _document(paragraphs: int, styles: int) -> bytes:
    from docx import Document

    document = Document()
    for number in range(styles):
        document.styles.add_style(f'Style {number}', 1)
    for number in range(paragraphs):
        document.add_paragraph(f'Paragraph {number}.', style='List Bullet' if number % 5 == 0 else None)
    saved = io.BytesIO()
    document.save(saved)
    return saved.getvalue()


def test_the_work_of_a_long_document_does_not_grow_with_its_style_list():
    """Looking a paragraph's style up in the whole list took 95% of a long document's time, up to the time limit."""
    documents = [_document(400, styles) for styles in (10, 400)]
    few, many = (python_steps(partial(word.read, document), name='word-styles') for document in documents)
    # 390 more styles are listed but not read: 1.05 times the steps here, against 3.3 times with a search per paragraph.
    assert many / few < 1.5


@pytest.mark.usefixtures('held_decoder')
def test_a_paragraph_takes_the_style_it_names_or_the_last_default(tmp_path):
    from docx import Document
    from docx.oxml.ns import qn

    from tests._helpers.extracted_documents import decoded

    path = tmp_path / 'styles.docx'
    document = Document()
    for name, text in (('Heading 2', 'Named heading'), ('Title', 'Named title'), (None, 'No style named')):
        document.add_paragraph(text, style=name)
    # Neither a missing style nor a character style is a paragraph's style: Word falls back to the default.
    for style_id in ('Missing', 'Strong'):
        document.add_paragraph(f'{style_id} names no paragraph style')._p.get_or_add_pPr()._add_pStyle().set(
            qn('w:val'), style_id)
    document.styles['Heading 4'].element.set(qn('w:default'), '1')
    document.save(path)

    outcome = decoded(path)
    # A document with two default paragraph styles uses the last one.
    assert [(section.title, section.level) for section in outcome.result.outline] == [
        ('Named heading', 2), ('Named title', 1), ('No style named', 4), ('Missing names no paragraph style', 4),
        ('Strong names no paragraph style', 4)]


def _read(body: str, **parts):
    return read_native(word.read(word_file(body, **parts)).finish(), format='docx', input_digest=bytes(32),
                       stem='document')


def _run(content: str, properties: str = '') -> str:
    return f'<w:r><w:rPr>{properties}</w:rPr>{content}</w:r>'


def _text(words: str) -> str:
    return f'<w:t xml:space="preserve">{words}</w:t>'


def _paragraph(content: str, style: str = '') -> str:
    named = f'<w:pStyle w:val="{style}"/>' if style else ''
    return f'<w:p><w:pPr>{named}<w:tabs><w:tab w:val="left" w:pos="720"/></w:tabs></w:pPr>{content}</w:p>'


def _counted(result, reason: str) -> int:
    return sum(note.extent for note in result.notes if note.reason == reason)


@pytest.mark.parametrize(('stored', 'shown'), [
    (_text('call 555') + '<w:noBreakHyphen/>' + _text('1234'), 'call 555-1234'),
    (_text('Total') + '<w:ptab w:alignment="right"/>' + _text('12'), 'Total\t12'),
    (_text('20 ') + '<w:sym w:font="Symbol" w:char="F0B0"/>' + _text('C'), '20 °C'),
    # What Word types for "-->".
    (_text('Settings ') + '<w:sym w:font="Wingdings" w:char="F0E0"/>' + _text(' Account'), 'Settings → Account'),
    # A code is also written as it is in the font, and in an ordinary font it is the character itself.
    ('<w:sym w:font="Wingdings 2" w:char="50"/>' + _text(' done'), '✓ done'),
    ('<w:sym w:font="Segoe UI Symbol" w:char="2611"/>', '☑'),
])
def test_a_character_word_keeps_outside_its_text_is_read(stored, shown):
    assert _read(_paragraph(_run(stored))).document.text == shown


def test_text_typed_in_a_symbol_font_is_read_as_shown():
    symbols = '<w:rFonts w:ascii="Symbol" w:hAnsi="Symbol"/>'
    text = _read(_paragraph(_run(_text('5 \uf06dm'), symbols) + _run(_text(' \uf06d')))).document.text
    # Without a font that says what it draws, a code stays as it is.
    assert text == '5 μm \uf06d'


@pytest.mark.parametrize('symbol', ['w:font="Wingdings" w:char="F051"', 'w:font="MT Extra" w:char="F06C"', 'w:font="Symbol"',
                                    'w:font="Arial" w:char="-5"', 'w:font="Arial" w:char="FFFFFFFF"'])
def test_a_symbol_with_no_plain_character_is_marked_and_counted(symbol):
    result = _read(_paragraph(_run(_text('A ') + f'<w:sym {symbol}/>' + _text(' B'))))
    assert result.document.text == 'A \ufffd B' and _counted(result, 'replaced_characters') == 1


def test_each_code_of_a_symbol_font_has_one_character_that_every_font_can_show():
    for font, runs in symbol_fonts._RUNS.items():
        for start, characters in runs.items():
            assert 0x20 <= start and start + len(characters) <= 0x100, font
            for place, character in enumerate(characters):
                assert symbol_fonts.symbol(font, start + place) == character
                assert character.isprintable() and not '\ue000' <= character <= '\uf8ff'


def test_a_reading_printed_above_a_word_follows_it():
    ruby = f'<w:ruby><w:rt>{_run(_text("とうきょう"))}</w:rt><w:rubyBase>{_run(_text("東京"))}</w:rubyBase></w:ruby>'
    assert _read(_paragraph(_run(ruby) + _run(_text('へ')))).document.text == '東京(とうきょう)へ'


def _forms(newest: str, plainest: str) -> str:
    return (f'<mc:AlternateContent><mc:Choice Requires="new">{newest}</mc:Choice><mc:Fallback>{plainest}</mc:Fallback>'
            '</mc:AlternateContent>')


def test_content_word_wrote_in_several_forms_is_read_once():
    emoji = _run(_forms('<new:emoji xmlns:new="new" char="1F600"/>', _text('😀')))
    paragraphs = _forms(_paragraph(_run(_text('NEVER'))), _paragraph(_run(_text('Two.'))))
    only_new = _forms(_paragraph(_run(_text('Three.'))), '')
    assert _read(_paragraph(emoji) + paragraphs + only_new).document.text == '😀\n\nTwo.\n\nThree.'


def test_a_cell_continues_a_merge_only_below_the_cell_that_starts_it():
    def cell(words, merge=''):
        return f'<w:tc><w:tcPr>{merge}</w:tcPr>{_paragraph(_run(_text(words)))}</w:tc>'

    starts, continues = '<w:vMerge w:val="restart"/>', '<w:vMerge/>'
    result = _read(f'<w:tbl><w:tr>{cell("Alone", continues)}{cell("Q1", starts)}</w:tr>'
                   f'<w:tr>{cell("Below")}{cell("NEVER", continues)}</w:tr></w:tbl>')
    assert result.document.text == 'Alone | Q1\nBelow | Q1'


def test_a_link_inside_a_link_keeps_its_words_in_their_place():
    inner = f'<w:hyperlink r:id="inner">{_run(_text("the policy"))}</w:hyperlink>'
    result = _read(_paragraph(f'<w:hyperlink r:id="outer">{_run(_text("Read "))}{inner}{_run(_text(" first"))}</w:hyperlink>'),
                   links=[('outer', 'hyperlink', 'https://example.com/a'), ('inner', 'hyperlink', 'https://example.com/b')])
    assert result.document.text == 'Read the policy first'
    assert [(result.document.text[link.span.start:link.span.end], link.target[-1]) for link in result.links] == [
        ('Read', 'a'), ('the policy', 'b'), ('first', 'a')]


_HIDE = '<w:rPr><w:vanish/></w:rPr>'
_STYLES = (f'<w:style w:type="paragraph" w:styleId="Quiet">{_HIDE}</w:style>'
           f'<w:style w:type="character" w:styleId="Secret"><w:name w:val="Secret"/>{_HIDE}</w:style>'
           '<w:style w:type="character" w:styleId="Based"><w:basedOn w:val="Secret"/></w:style>'
           '<w:style w:type="character" w:styleId="Ring"><w:basedOn w:val="Ring"/></w:style>')


@pytest.mark.parametrize(('paragraph', 'run', 'shown'), [
    ('', '', True), ('', 'Secret', False), ('Quiet', '', False), ('', 'Based', False), ('', 'Ring', True),
    # ISO 29500-1, 17.7.3: the setting switches, so a second style that sets it shows the text again.
    ('Quiet', 'Secret', True), ('Quiet', 'Ring', False),
    # A style of the other kind is no style of this text.
    ('Secret', '', True), ('', 'Quiet', True)])
def test_a_paragraph_style_and_a_character_style_decide_together_what_is_hidden(paragraph, run, shown):
    result = _read(_paragraph(_run(_text('Words'), f'<w:rStyle w:val="{run}"/>' if run else ''), paragraph),
                   styles=_STYLES)
    assert result.document.text == ('Words' if shown else '')
    assert _counted(result, 'Word_hidden_text') == (0 if shown else len('Words'))


def test_text_that_names_no_style_the_document_has_takes_the_last_default_style():
    default = '<w:style w:type="paragraph" w:default="1" w:styleId="{}"><w:name w:val="{}"/>{}</w:style>'
    styles = default.format('A', 'heading 1', '') + default.format('B', 'heading 2', _HIDE)
    result = _read(_paragraph(_run(_text('HIDDEN')), 'Missing') + _paragraph(_run(_text('Costs'), '<w:vanish w:val="0"/>')),
                   styles=styles)
    assert [(section.title, section.level) for section in result.outline] == [('Costs', 2)]
    assert _counted(result, 'Word_hidden_text') == len('HIDDEN')


def _style(name: str, based: str = '', level: str = '') -> str:
    outline = f'<w:pPr><w:outlineLvl w:val="{level}"/></w:pPr>' if level else ''
    return (f'<w:style w:type="paragraph" w:styleId="{name}"><w:name w:val="{name}"/><w:basedOn w:val="{based}"/>'
            f'{outline}</w:style>')


@pytest.mark.parametrize(('styles', 'own', 'level'), [
    ([_style('Section', level='1')], '', 2),
    ([_style('Section', 'heading 3'), _style('heading 3', level='2')], '', 3),
    # Google Docs writes its heading styles without an outline level, and Word its title style.
    ([_style('Section', 'heading 3'), _style('heading 3')], '', 3), ([_style('Section', 'Title'), _style('Title')], '', 1),
    # Word's own "TOC Heading" is based on a heading and is none. The nearest style that says a level counts.
    ([_style('Section', 'heading 1', '9'), _style('heading 1', level='0')], '', None),
    ([_style('Section', 'Middle'), _style('Middle', 'heading 1', '4'), _style('heading 1', level='0')], '', 5),
    # A paragraph's own level counts before its style's.
    ([_style('Section')], '0', 1), ([_style('Section', level='1')], '9', None), ([_style('Section', level='1')], '3', 4),
    ([_style('Section')], '', None), ([_style('Section', 'Section')], '', None), ([_style('Section', level='-1')], '', None),
])
def test_a_paragraph_is_a_heading_when_word_gives_it_an_outline_level(styles, own, level):
    outline = f'<w:outlineLvl w:val="{own}"/>' if own else ''
    result = _read(f'<w:p><w:pPr><w:pStyle w:val="Section"/>{outline}</w:pPr>{_run(_text("Costs"))}</w:p>',
                   styles=''.join(styles))
    assert result.document.text == 'Costs'
    assert [(section.title, section.level) for section in result.outline] == ([] if level is None else [('Costs', level)])


@pytest.mark.parametrize(('name', 'level'), [('heading 2', 2), ('Title', 1)])
def test_a_paragraph_cannot_change_the_level_of_a_style_word_names_as_a_heading(name, level):
    result = _read(f'<w:p><w:pPr><w:pStyle w:val="{name}"/><w:outlineLvl w:val="9"/></w:pPr>{_run(_text("Costs"))}</w:p>',
                   styles=_style(name, level='9'))
    assert [section.level for section in result.outline] == [level]


_SHOWN = ('<w:ins>{}</w:ins>', '<w:sdt><w:sdtPr/><w:sdtContent>{}</w:sdtContent></w:sdt>', _forms('', '{}'))
_GONE = ('<w:del>{}</w:del>', '<w:moveFrom>{}</w:moveFrom>')
_AROUND_RUNS = (*_SHOWN, *_GONE, '<w:hyperlink w:anchor="a">{}</w:hyperlink>', '<w:smartTag>{}</w:smartTag>',
                '<w:fldSimple w:instr="REF a">{}</w:fldSimple>')
_AROUND_BLOCKS = (*_SHOWN, *_GONE, '<w:tbl><w:tr><w:tc>{}</w:tc></w:tr></w:tbl>')
_HIDES = {'': False, '<w:vanish/>': True, '<w:rStyle w:val="Secret"/>': True}


def _content(leaves, around):
    return st.recursive(leaves, lambda inner: st.tuples(st.sampled_from(around), st.lists(inner, max_size=3)), max_leaves=8)


_PARAGRAPHS = st.tuples(st.just('paragraph'), st.lists(_content(st.sampled_from(list(_HIDES)), _AROUND_RUNS), max_size=3))


def _written(node, words: list[str], shown: bool = True) -> str:
    """The node's markup, adding the words Word shows. A run holds one word and is written as its properties."""
    if isinstance(node, str):
        word = f'w{len(words)}x'
        words.append(word if shown and not _HIDES[node] else '')
        return _run(_text(word), node)
    around, inside = node
    written = ''.join(_written(child, words, shown and around not in _GONE) for child in inside)
    return _paragraph(written) if around == 'paragraph' else around.format(written)


@given(st.lists(_content(_PARAGRAPHS, _AROUND_BLOCKS), min_size=1, max_size=4))
def test_every_word_a_document_shows_is_read_once_and_in_order(content):
    words: list[str] = []
    text = _read(''.join(_written(node, words) for node in content), styles=_STYLES).document.text
    assert re.findall(r'w\d+x', text) == [word for word in words if word]
