"""What the PowerPoint reader keeps of a slide: every word its shapes show, in their order, and where its links lead."""
from __future__ import annotations

import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from daecore.document_extraction.readers import powerpoint
from daecore.documents.native.check import read_native
from tests._helpers.extracted_documents import slides_file


def _read(*slides: str, **parts):
    return read_native(powerpoint.read(slides_file(*slides, **parts)).finish(), format='pptx', input_digest=bytes(32),
                       stem='slides')


def _run(words: str, properties: str = '') -> str:
    return f'<a:r><a:rPr>{properties}</a:rPr><a:t>{words}</a:t></a:r>'


def _box(content: str, *, place: str = '', action: str = '', outline: str = '<a:prstGeom prst="rect"/>') -> str:
    """A shape with one paragraph of text."""
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="2" name="Box">{action}</p:cNvPr><p:cNvSpPr/><p:nvPr>{place}</p:nvPr></p:nvSpPr>'
            f'<p:spPr>{outline}</p:spPr><p:txBody><a:bodyPr/><a:p>{content}</a:p></p:txBody></p:sp>')


def _group(shapes: str) -> str:
    return ('<p:grpSp><p:nvGrpSpPr><p:cNvPr id="3" name="Group"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>'
            f'{shapes}</p:grpSp>')


def _forms(newest: str, plainest: str) -> str:
    return (f'<mc:AlternateContent><mc:Choice Requires="new">{newest}</mc:Choice><mc:Fallback>{plainest}</mc:Fallback>'
            '</mc:AlternateContent>')


def _omissions(result) -> dict[str, int | None]:
    return {note.reason: note.extent for note in result.notes}


_EQUATION = '<new:m xmlns:new="new"><m:oMath><m:r><m:t>E</m:t></m:r></m:oMath></new:m>'


@pytest.mark.parametrize('around', [lambda shapes: shapes, _group])
def test_a_text_box_with_an_equation_keeps_its_words(around):
    """PowerPoint keeps such a box in two forms, and the one for older programs is a picture without its words."""
    box = _forms(_box(_run('The law ') + _EQUATION + _run('holds.')), _box(_run(' ')))
    result = _read(around(_box(_run('Before.')) + box + _box(_run('After.'))))
    assert result.document.text == 'Slide 1\n\nBefore.\n\nThe law holds.\n\nAfter.'
    assert _omissions(result) == {'PowerPoint_equations': None}


def test_a_shape_without_an_outline_and_ink_leave_the_rest_of_the_slide_readable():
    result = _read(_box(_run('No outline.'), outline='') + '<p:contentPart r:id="ink"/>' + _box(_run('After.')))
    assert result.document.text == 'Slide 1\n\nNo outline.\n\nAfter.'
    assert _omissions(result) == {'PowerPoint_images_charts_and_other_objects': None}


def test_symbols_are_read_as_the_font_of_their_run_shows_them():
    text = _read(_box(_run('Settings \uf0e0 Account', '<a:latin typeface="Arial"/><a:sym typeface="Wingdings"/>')
                      + _run(' \uf0fc', '<a:latin typeface="Wingdings"/>') + _run(' \uf0fc'))).document.text
    # Without a font that says what it draws, a code stays as it is.
    assert text == 'Slide 1\n\nSettings → Account ✓ \uf0fc'


@pytest.mark.parametrize(('click', 'target'), [
    ('r:id="web"', 'https://example.com/a'), ('r:id="third"', '#slide-3'),
    ('r:id="third" action="ppaction://hlinksldjump"', '#slide-3'),
    *((f'action="ppaction://hlinkshowjump?jump={jump}"', target) for jump, target in (
        ('firstslide', '#slide-1'), ('previousslide', '#slide-1'), ('nextslide', '#slide-3'), ('lastslide', '#slide-3'),
        ('endshow', None))),
    ('r:id="web" action="ppaction://program"', None), ('r:id="gone"', None), ('action="ppaction://noaction"', None)])
@pytest.mark.parametrize('kind', ['run', 'field', 'shape'])
def test_a_link_leads_to_its_address_or_slide_or_is_noted(kind, click, target):
    link = f'<a:hlinkClick {click}/><a:hlinkHover r:id="web"/>'
    shape = {'run': _box(_run('Go', link)), 'field': _box(f'<a:fld type="slidenum"><a:rPr>{link}</a:rPr><a:t>Go</a:t></a:fld>'),
             'shape': _box(_run('Go'), action=link)}[kind]
    result = _read(_box(_run('One')), shape, _box(_run('Three')),
                   links=[('web', 'hyperlink', 'https://example.com/a'), ('third', 'slide', 'slide3.xml')])
    names = [link.target + (f'#{link.fragment}' if link.fragment else '') for link in result.links]
    assert names == ([] if target is None else [target])
    assert ('PowerPoint_unsupported_link_actions' in _omissions(result)) == (target is None)
    assert 'PowerPoint_hover_actions' in _omissions(result)


def test_speaker_notes_are_the_body_of_the_notes_page_alone():
    page = _box(_run('Header'), place='<p:ph type="hdr"/>') + _box(_run('Say this.'), place='<p:ph type="body"/>')
    result = _read('', '', notes=page)
    assert result.document.text == 'Slide 1\n\nSpeaker notes:\n\nSay this.'
    # The second slide shows no words at all.
    assert _omissions(result) == {'slides_without_text': 1}


def _table(cells: list[str]) -> str:
    return ('<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="4" name="Table"/></p:nvGraphicFramePr><a:graphic><a:graphicData>'
            '<a:tbl>' + ''.join(f'<a:tr><a:tc><a:txBody><a:p>{cell}</a:p></a:txBody></a:tc></a:tr>' for cell in cells)
            + '</a:tbl></a:graphicData></a:graphic></p:graphicFrame>')


_LEAVES = st.sampled_from(['box', 'table', 'picture'])


@given(st.lists(st.recursive(_LEAVES, lambda inner: st.tuples(
    st.sampled_from(['group', 'newest', 'plainest']), st.lists(inner, max_size=3)), max_leaves=8), max_size=4))
def test_every_word_a_slide_shows_is_read_once_and_in_order(content):
    words: list[str] = []

    def word(shown: bool) -> str:
        words.append(f'w{len(words)}x' if shown else '')
        return _run(words[-1] or 'NEVER')

    def written(node, shown: bool = True) -> str:
        if node == 'picture':
            return '<p:pic><p:nvPicPr><p:cNvPr id="5" name="Picture"/></p:nvPicPr></p:pic>'
        if isinstance(node, str):
            return _box(word(shown) + '<a:br/>' + word(shown)) if node == 'box' else _table([word(shown), word(shown)])
        around, inside = node
        shapes = ''.join(written(child, shown and around != 'plainest') for child in inside)
        if around == 'group':
            return _group(shapes)
        # The form for older programs is read only when the newer one holds nothing.
        return _forms(shapes, _box(_run('NEVER')) if shapes else '') if around == 'newest' else _forms(
            _box(word(shown)), shapes)

    slide = ''.join(written(node) for node in content)
    text = _read(slide).document.text
    assert re.findall(r'w\d+x', text) == [word for word in words if word]
    assert 'NEVER' not in text
