"""Which faults of an Office file cost its text: only those in the parts that hold it."""
from __future__ import annotations

import io
import zipfile

import pytest

from daecore.document_extraction.limits import PACKAGE_PARTS, ExtractionRefused
from daecore.document_extraction.readers import powerpoint, word
from tests._helpers.extracted_documents import slides_file, word_file

_HEADING = '<w:p><w:pPr><w:pStyle w:val="Costs"/></w:pPr><w:r><w:t>Costs</w:t></w:r></w:p>'
_STYLES = '<w:style w:type="paragraph" w:styleId="Costs"><w:name w:val="heading 2"/></w:style>'


def _box(words: str, action: str = '') -> str:
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="2" name="Box">{action}</p:cNvPr></p:nvSpPr>'
            f'<p:txBody><a:p><a:r><a:t>{words}</a:t></a:r></a:p></p:txBody></p:sp>')


def _with(file: bytes, **parts: str | None) -> bytes:
    """The file with these parts added, replaced or, for None, gone."""
    changed = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(file)) as source, zipfile.ZipFile(changed, 'w') as target:
        for name in dict.fromkeys([*source.namelist(), *parts]):
            if parts.get(name, '') is not None:
                target.writestr(name, parts.get(name) or source.read(name))
    return changed.getvalue()


def _text(read, file: bytes) -> str:
    return read(file).finish()['text']


@pytest.mark.parametrize(('links', 'parts'), [
    # What Word leaves of a picture whose file is gone.
    ([('image', 'image', 'NULL')], {}),
    ([('image', 'image', '../../../picture.png'), ('other', 'image', 'media\\picture.png')], {}),
    ([('theme', 'theme', '/theme.xml')], {'theme.xml': '<damaged'}),
    ([('custom', 'customXml', '/item.xml')], {'item.xml': '<deep>' * 300 + '</deep>' * 300}),
    ([('custom', 'customXml', '/item.xml')], {'item.xml': '<!DOCTYPE item [<!ENTITY a "b">]><item/>'}),
    ([(f'link{number}', 'hyperlink', f'https://example.com/{number}') for number in range(PACKAGE_PARTS + 1)], {}),
], ids=['picture', 'climbing', 'theme', 'deep', 'entities', 'links'])
def test_a_fault_away_from_the_text_leaves_the_file_readable(links, parts):
    assert _text(word.read, _with(word_file(_HEADING, links=links), **parts)) == 'Costs'
    assert _text(powerpoint.read, _with(slides_file(_box('Costs'), links=links), **parts)) == 'Slide 1\n\nCosts'


@pytest.mark.parametrize(('read', 'file', 'part'), [
    (word.read, word_file(_HEADING, links=[('header', 'header', 'header1.xml')]), 'word/document.xml'),
    (word.read, word_file(_HEADING, links=[('header', 'header', 'header1.xml')]), None),
    (powerpoint.read, slides_file(_box('Costs'), _box('Total')), 'ppt/slides/slide2.xml')], ids=['body', 'header', 'slide'])
def test_a_missing_part_that_holds_text_refuses_the_file(read, file, part):
    with pytest.raises(ExtractionRefused) as refused:
        read(_with(file, **{part: None}) if part else file)
    assert (refused.value.reason, refused.value.disposition) == ('missing_Office_part', 'malformed')


def test_a_link_finds_its_part_in_other_letter_case():
    renamed = 'word/_rels/document.xml.rels'
    file = word_file(_HEADING, styles=_STYLES)
    links = zipfile.ZipFile(io.BytesIO(file)).read(renamed).decode()
    [heading] = word.read(_with(file, **{renamed: links.replace('styles.xml', 'Styles.XML')})).finish()['units']
    assert (heading['kind'], heading['level']) == ('heading', 2)
    to_second = '<a:hlinkClick r:id="second" action="ppaction://hlinksldjump"/>'
    slides = slides_file(_box('One', to_second), _box('Two'), links=[('second', 'slide', 'SLIDE2.xml')])
    assert [link['target'] for link in powerpoint.read(slides).finish()['links']] == ['#slide-2']


def test_only_a_resource_the_text_names_is_noted_as_left_out():
    template = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="a" '
                'Type="x/attachedTemplate" Target="file:///C:/Report.dotx" TargetMode="External"/></Relationships>')
    file = word_file(_HEADING, links=[('settings', 'settings', 'settings.xml')])
    made_from_a_template = _with(file, **{'word/settings.xml': '<settings/>', 'word/_rels/settings.xml.rels': template})
    assert word.read(made_from_a_template).finish()['notes'] == []
    linked = word_file(_HEADING, links=[('picture', 'image', 'https://example.com/picture.png')])
    assert [note['reason'] for note in word.read(linked).finish()['notes']] == ['Office_external_resources']
