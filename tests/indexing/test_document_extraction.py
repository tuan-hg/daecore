from __future__ import annotations

import codecs
import hashlib
import json
import re
import zipfile
from pathlib import Path

import pytest

from daecore.documents.outline import explicit_text_outline
from tests._helpers import extracted_documents as fixtures
from tests._helpers.extracted_documents import decoded

pytestmark = pytest.mark.usefixtures('held_decoder')


@pytest.mark.parametrize('suffix,unused_module', [('html', 'pypdfium2'), ('pdf', 'lxml.etree')])
def test_worker_imports_only_the_required_decoder(tmp_path, monkeypatch, suffix, unused_module):
    import sys

    from daecore.document_extraction import worker

    source = getattr(fixtures, suffix)(tmp_path / f'guide.{suffix}')
    monkeypatch.setattr(worker.logging, 'disable', lambda *_: None)
    monkeypatch.setitem(sys.modules, unused_module, None)
    reply = worker.extract(source.read_bytes(), f'.{suffix}')
    assert json.loads(reply)['disposition'] == 'parsed'


def test_unloadable_pdf_library_returns_unavailable_and_the_next_format_still_reads(tmp_path):
    import io
    import subprocess

    from daecore.document_extraction import frames, limits
    from tests._helpers.decoder_program import command

    # A wheel is present but the OS loader rejects its library. Exercise both start-to-ready and requests.
    program = """
import runpy, sys
class BrokenLibrary:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'pypdfium2_raw.bindings':
            raise OSError('unloadable reader library')
sys.meta_path.insert(0, BrokenLibrary())
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    requests = io.BytesIO()
    frames.send(requests, b'.pdf', 1, fixtures.pdf(tmp_path / 'guide.pdf').read_bytes())
    frames.send(requests, b'.html', 2, b'<p>Read after the failed PDF.</p>')
    cmd = command()
    entry = cmd.index('-u') + 1
    child = subprocess.run([*cmd[:entry], '-c', program, *cmd[entry:]], input=requests.getvalue(),
                           capture_output=True, check=True, timeout=limits.WORKER_SECONDS)
    wire = io.BytesIO(child.stdout)
    frames.receive(wire, frames.READY, 0)
    assert json.loads(frames.receive(wire, frames.RESULT, 1))['disposition'] == 'unavailable'
    assert json.loads(frames.receive(wire, frames.RESULT, 2))['document']['text'] == 'Read after the failed PDF.'


@pytest.mark.parametrize('suffix', ['pdf', 'html', 'htm', 'docx', 'pptx'])
def test_document_text_keeps_original_identity_and_locations(tmp_path, suffix):
    factory = getattr(fixtures, 'html' if suffix == 'htm' else suffix)
    path = factory(tmp_path / f'guide.{suffix}')
    outcome = decoded(path)

    assert outcome.disposition == 'parsed', outcome.reason
    assert outcome.result.document.input_digest == hashlib.sha256(path.read_bytes()).digest()
    assert fixtures.TEXT in outcome.text
    # Every unit names its place in the original file: a page, a slide, or a block of a part.
    assert outcome.result.units and all(
        unit.location.page or unit.location.slide or unit.location.block for unit in outcome.result.units)
    assert 'NEVER' not in outcome.text


def test_office_tables_headers_footers_and_speaker_notes(tmp_path):
    word = decoded(fixtures.docx(tmp_path / 'word.docx'))
    slides = decoded(fixtures.pptx(tmp_path / 'slides.pptx'))
    assert 'Operations handbook' in word.text
    assert 'Internal procedures' in word.text
    assert 'Rollback | Restore the previous deployment' in word.text
    assert [(s.title, s.level) for s in word.result.outline] == [('Release policy', 1), ('Header', 1), ('Footer', 1)]
    assert 'Speaker notes:' in slides.text
    assert 'Confirm the replacement is healthy before switching.' in slides.text
    note = next(unit for unit in slides.result.units if unit.kind == 'note')
    assert slides.text[note.span.start:note.span.end] == 'Confirm the replacement is healthy before switching.'


def _replace_part(path, part, content):
    with zipfile.ZipFile(path) as original:
        entries = [(item, original.read(item)) for item in original.infolist()]
    with zipfile.ZipFile(path, 'w') as output:
        for item, data in entries:
            output.writestr(item, content if item.filename == part else data)


def test_word_final_text_includes_insertions_and_excludes_deletions(tmp_path):
    from docx import Document
    from docx.oxml import OxmlElement

    path = tmp_path / 'edits.docx'
    document = Document()
    paragraph = document.add_paragraph('Current policy: ')
    for tag, text in [('del', 'WITHDRAWN_WORDS'), ('ins', 'Keep the rollback package.')]:
        change = OxmlElement('w:' + tag)
        run = OxmlElement('w:r')
        leaf = OxmlElement('w:delText' if tag == 'del' else 'w:t')
        leaf.text = text
        run.append(leaf)
        change.append(run)
        paragraph._p.append(change)
    inserted = OxmlElement('w:ins')
    block = OxmlElement('w:p')
    run = OxmlElement('w:r')
    leaf = OxmlElement('w:t')
    leaf.text = 'Inserted paragraph remains current.'
    run.append(leaf)
    block.append(run)
    inserted.append(block)
    document.element.body.insert(1, inserted)
    document.save(path)

    outcome = decoded(path)
    assert 'Keep the rollback package.' in outcome.text
    assert 'Inserted paragraph remains current.' in outcome.text
    assert 'WITHDRAWN' not in outcome.text


def test_word_text_hidden_by_its_own_setting_is_left_out_and_counted(tmp_path):
    from docx import Document

    path = tmp_path / 'hidden.docx'
    document = Document()
    paragraph = document.add_paragraph('Visible words ')
    paragraph.add_run('SECRET_HIDDEN_WORDS').font.hidden = True
    paragraph.add_run('and more visible words.')
    shown = document.add_paragraph('A run hidden and then shown again.')
    shown.runs[0].font.hidden = False
    document.save(path)

    outcome = decoded(path)
    assert 'Visible words and more visible words.' in outcome.text
    assert 'A run hidden and then shown again.' in outcome.text
    assert 'SECRET' not in outcome.text
    [note] = [note for note in outcome.result.notes if note.reason == 'Word_hidden_text']
    assert (note.kind, note.extent, note.measure) == ('omission', len('SECRET_HIDDEN_WORDS'), 'characters')
    assert note.location.part == 'word/document.xml' and note.location.block == 1


def test_word_text_hidden_by_a_style_is_left_out_unless_its_run_shows_it(tmp_path):
    from docx import Document
    from docx.enum.style import WD_STYLE_TYPE

    path = tmp_path / 'styled.docx'
    document = Document()
    secret = document.styles.add_style('Secret', WD_STYLE_TYPE.CHARACTER)
    secret.font.hidden = True
    # A style based on a hiding style hides its text too.
    document.styles.add_style('Also secret', WD_STYLE_TYPE.CHARACTER).base_style = secret
    quiet = document.styles.add_style('Quiet', WD_STYLE_TYPE.PARAGRAPH)
    quiet.font.hidden = True
    paragraph = document.add_paragraph('Visible words ')
    paragraph.add_run('CHARACTER_STYLE_WORDS', style='Secret')
    paragraph.add_run('BASED_STYLE_WORDS', style='Also secret')
    document.add_paragraph('PARAGRAPH_STYLE_WORDS', style='Quiet')
    shown = document.add_paragraph('', style='Quiet').add_run('A run its paragraph style hides, shown again.')
    shown.font.hidden = False
    document.save(path)

    outcome = decoded(path)
    assert outcome.text == 'Visible words\n\nA run its paragraph style hides, shown again.'
    hidden = sum(note.extent for note in outcome.result.notes if note.reason == 'Word_hidden_text')
    assert hidden == len('CHARACTER_STYLE_WORDS' 'BASED_STYLE_WORDS' 'PARAGRAPH_STYLE_WORDS')


def test_a_word_header_holding_only_hidden_text_is_not_named(tmp_path):
    from docx import Document

    path = tmp_path / 'header.docx'
    document = Document()
    document.add_paragraph('Body words.')
    header = document.sections[0].header.paragraphs[0]
    header.add_run('HIDDEN_HEADER_WORDS').font.hidden = True
    document.save(path)

    outcome = decoded(path)
    assert outcome.text == 'Body words.' and outcome.result.outline == ()


def test_pdf_partial_coverage_empty_text_and_passwords(tmp_path):
    mixed = fixtures.pdf(tmp_path / 'mixed.pdf', (fixtures.TEXT, ''))
    result = decoded(mixed)
    assert result.disposition == 'parsed'
    [missing] = [note for note in result.result.notes if note.reason == 'pages_without_text']
    assert (missing.location.page, missing.extent, missing.measure) == (2, 1, 'pages')
    # A page with no text makes no heading: only page 1 is in the outline.
    assert [s.title for s in result.result.outline] == ['Page 1']
    empty = fixtures.pdf(tmp_path / 'empty.pdf', ('',))
    assert decoded(empty).reason == 'no_text_layer'
    assert decoded(fixtures.pdf(empty, ())).reason == 'no_text_layer'
    locked = tmp_path / 'locked.pdf'
    with zipfile.ZipFile(Path(__file__).parents[1] / 'fixtures' / 'encrypted-pdfs.zip') as samples:
        # Even a document that opens with an empty user password is encrypted.
        for name in ('locked.pdf', 'empty-user.pdf'):
            locked.write_bytes(samples.read(name))
            refused = decoded(locked)
            assert (refused.disposition, refused.reason, refused.result) == ('unsupported', 'password_protected', None)


def test_pdf_keeps_links_on_an_image_page_when_another_page_supplies_text(tmp_path):
    annotations = (b'<< /Subtype /Link /Rect [0 0 20 20] /A << /S /URI /URI (guide.docx) >> >>',)
    mixed = decoded(fixtures.pdf(tmp_path / 'mixed.pdf', ('', fixtures.TEXT), annotations=annotations))
    assert 'Links: guide.docx' in mixed.text
    assert [s.title for s in mixed.result.outline] == ['Page 1', 'Page 2']
    assert any(note.reason == 'pages_without_text' and note.location.page == 1 for note in mixed.result.notes)
    assert decoded(fixtures.pdf(tmp_path / 'images.pdf', ('',), annotations=annotations)).reason == 'no_text_layer'


def test_a_pdf_read_with_a_rebuilt_cross_reference_table_reports_the_recovery(tmp_path):
    path = fixtures.pdf(tmp_path / 'damaged.pdf')
    data = path.read_bytes()
    pointer = re.search(rb'startxref\s+(\d+)', data)
    # The cross-reference table no longer starts where the file says, which a strict read refuses.
    path.write_bytes(data[:pointer.start(1)] + str(int(pointer[1]) + 7).encode() + data[pointer.end(1):])

    outcome = decoded(path)
    assert outcome.disposition == 'parsed', outcome.reason
    assert fixtures.TEXT in outcome.text
    assert outcome.recovered == {'PDF_damaged_structure'}
    # This missing end marker is recoverable too. PDFium reports that it rebuilt the table.
    path.write_bytes(data.removesuffix(b'%%EOF\n'))
    tolerated = decoded(path)
    assert fixtures.TEXT in tolerated.text and tolerated.recovered == {'PDF_damaged_structure'}
    # An input with no remaining page tree cannot be read even by a tolerant engine.
    path.write_bytes(data[:data.index(b'1 0 obj')])
    assert (decoded(path).disposition, decoded(path).reason) == ('malformed', 'malformed_document')


def test_pdf_header_may_follow_a_preamble_but_must_start_within_the_first_kib(tmp_path):
    path = fixtures.pdf(tmp_path / 'prefixed.pdf')
    original = path.read_bytes()
    path.write_bytes(b'x' * 1023 + original)
    assert fixtures.TEXT in decoded(path).text
    path.write_bytes(b'x' * 1024 + original)
    assert decoded(path).reason == 'format_mismatch'


@pytest.mark.parametrize('ceiling', ['pages', 'annotations'])
def test_pdf_with_a_preamble_still_enforces_document_limits(tmp_path, ceiling):
    from daecore.document_extraction.limits import PACKAGE_PARTS, PDF_PAGES

    path = tmp_path / 'prefixed.pdf'
    if ceiling == 'pages':
        fixtures.pdf(path, ('',) * (PDF_PAGES + 1))
        reason = f'PDF page limit exceeded ({PDF_PAGES:,} pages)'
    else:
        fixtures.pdf(path, annotations=(b'<< /Subtype /Text >>',) * (PACKAGE_PARTS + 1))
        reason = f'PDF annotation limit exceeded ({PACKAGE_PARTS:,} annotations)'
    path.write_bytes(b'preamble\n' + path.read_bytes())
    result = decoded(path)
    assert (result.disposition, result.reason, result.result) == ('limit', reason, None)


def test_pdf_removes_only_word_join_marks_and_keeps_every_repeated_page_line(tmp_path):
    # X maps to a soft hyphen. PDFium independently emits U+FFFE when it rejoins the two drawn lines.
    target = 'https://example.com/word\u00adjoin\ufffeing'
    written = target.encode('utf-16').hex().encode()
    link = b'<< /Subtype /Link /Rect [0 0 20 20] /A << /S /URI /URI <' + written + b'> >> >>'
    path = fixtures.pdf(tmp_path / 'hyphenated.pdf', ('coXop-\nerateRLRLSecond paragraph',) * 3,
                        mappings=((ord('X'), 0x00AD), (ord('R'), 13), (ord('L'), 10)), annotations=(link,))
    result = decoded(path)
    assert result.disposition == 'parsed'
    assert result.text.count('cooperate') == 3
    assert [s.title for s in result.result.outline] == ['Page 1', 'Page 2', 'Page 3']
    paragraphs = [result.text[u.span.start:u.span.end] for u in result.result.units if u.kind == 'paragraph']
    assert paragraphs == ['cooperate', 'Second paragraph', 'Links: https://example.com/wordjoining',
                          'cooperate', 'Second paragraph', 'cooperate', 'Second paragraph']
    assert [link.target for link in result.result.links] == [target]


@pytest.mark.parametrize('suffix,body', [
    ('pdf', b'This is plain text, not PDF.'),
    ('html', b'This is plain text, not HTML.'),
    ('docx', b'This is not an Office package.'),
    ('pptx', b'This is not an Office package.'),
])
def test_document_filename_does_not_authorize_wrong_media(tmp_path, suffix, body):
    path = tmp_path / f'wrong.{suffix}'
    path.write_bytes(body)
    outcome = decoded(path)
    assert (outcome.disposition, outcome.reason, outcome.result) == ('malformed', 'format_mismatch', None)


def test_a_wrong_office_family_is_refused(tmp_path):
    path = fixtures.docx(tmp_path / 'wrong.pptx')
    assert decoded(path).reason == 'unsupported_Office_variant'


@pytest.mark.parametrize('case', ['entity', 'path', 'external', 'large_xml'])
def test_office_container_boundaries(tmp_path, case):
    path = fixtures.docx(tmp_path / 'unsafe.docx')
    if case == 'entity':
        with zipfile.ZipFile(path) as package:
            xml = package.read('word/document.xml')
        xml = xml.replace(b'?>', b'?><!DOCTYPE document [<!ENTITY private SYSTEM "file:///private-data">]>', 1)
        _replace_part(path, 'word/document.xml', xml)
    elif case == 'path':
        with zipfile.ZipFile(path, 'a') as package:
            package.writestr('../escape.xml', '<escape/>')
    elif case == 'external':
        with zipfile.ZipFile(path) as package:
            rels = package.read('word/_rels/document.xml.rels')
        rels = rels.replace(b'</Relationships>', b'<Relationship Id="outside" Type="image" '
                            b'Target="file:///private-data" TargetMode="External"/></Relationships>')
        _replace_part(path, 'word/_rels/document.xml.rels', rels)
    else:
        _replace_part(path, 'word/document.xml', b' ' * (8 * 1024 * 1024 + 1))
        outcome = decoded(path)
        assert (outcome.disposition, outcome.result) == ('limit', None)
        assert outcome.reason == 'Office XML part size limit exceeded (8 MiB)'
        return
    result = decoded(path)
    if case == 'external':
        assert result.disposition == 'parsed'
        assert 'Office_external_resources' in result.omissions
    else:
        assert result.disposition == 'malformed'
        assert result.reason == ('Office_DTD_or_entities' if case == 'entity' else 'unsafe_Office_part_path')


@pytest.mark.parametrize('damage', ['compressed_data', 'compression_method'])
def test_damaged_office_compression_is_malformed(tmp_path, damage):
    path = fixtures.docx(tmp_path / 'damaged.docx')
    name = b'word/document.xml'
    data = bytearray(path.read_bytes())
    if damage == 'compressed_data':
        local = data.find(b'PK\x03\x04')
        while data[local + 30:local + 30 + len(name)] != name:
            local = data.find(b'PK\x03\x04', local + 4)
        start = local + 30 + len(name) + int.from_bytes(data[local + 28:local + 30], 'little')
        data[start] = 0xFF  # an invalid deflate block type
    else:
        central = data.find(b'PK\x01\x02')
        while data[central + 46:central + 46 + len(name)] != name:
            central = data.find(b'PK\x01\x02', central + 4)
        data[central + 10:central + 12] = (99).to_bytes(2, 'little')
    path.write_bytes(bytes(data))
    outcome = decoded(path)
    assert (outcome.disposition, outcome.reason, outcome.result) == ('malformed', 'malformed_document', None)


def test_html_keeps_written_links_without_loading_resources(tmp_path):
    secret = tmp_path / 'secret.txt'
    secret.write_text('DO_NOT_READ_EXTERNAL_RESOURCE', encoding='utf-8')
    path = tmp_path / 'local.htm'
    path.write_text(f'<html><body><h1>Guide</h1><p>{fixtures.TEXT}</p>'
                    f'<iframe src="{secret.as_uri()}"></iframe><object data="{secret.as_uri()}"></object>'
                    f'<img src="{secret.as_uri()}"><p hidden>HIDDEN_WORDS</p>'
                    '<p><a href="guide.pdf#page-1">Deployment guide</a></p></body></html>', encoding='utf-8')
    outcome = decoded(path)
    assert 'DO' not in outcome.text
    assert 'HIDDEN' not in outcome.text
    [link] = outcome.result.links
    assert outcome.text[link.span.start:link.span.end] == 'Deployment guide'
    assert (link.target_kind, link.target, link.fragment) == ('path', 'guide.pdf', 'page-1')
    assert 'HTML_nontext_or_hidden_content' in outcome.omissions


def test_a_page_with_markup_errors_is_read_with_a_note(tmp_path):
    path = tmp_path / 'broken.html'
    # An end tag no element opened is an error libxml reads past.
    path.write_text('<html><body><h1>Guide</h1><p>Kept words.</p></span></b><p>More words.</body></html>',
                    encoding='utf-8')
    outcome = decoded(path)
    assert outcome.disposition == 'parsed', outcome.reason
    assert 'Kept words.' in outcome.text and 'More words.' in outcome.text
    assert outcome.recovered == {'HTML_markup_errors'}


def test_a_page_with_a_main_region_reads_only_that_region(tmp_path):
    path = tmp_path / 'site.html'
    path.write_text('<html><body><nav>Home | About | NAVIGATION_WORDS</nav>'
                    '<main><h1>Release</h1><p>The release keeps its rollback.</p></main>'
                    '<footer>FOOTER_WORDS</footer></body></html>', encoding='utf-8')
    outcome = decoded(path)
    assert outcome.text == 'Release\n\nThe release keeps its rollback.'
    [note] = [note for note in outcome.result.notes if note.reason == 'HTML_outside_main_region']
    assert (note.kind, note.measure) == ('omission', 'characters')
    assert note.extent == len('Home | About | NAVIGATION_WORDS') + len('FOOTER_WORDS')
    # A page that marks no region is read whole.
    path.write_text('<html><body><nav>Home</nav><h1>Release</h1><p>Words.</p></body></html>', encoding='utf-8')
    whole = decoded(path)
    assert 'Home' in whole.text and 'HTML_outside_main_region' not in whole.omissions


def test_a_main_region_is_one_the_page_shows_and_its_elements_keep_the_pages_numbers(tmp_path):
    path = tmp_path / 'site.html'
    path.write_text('<html><body><nav><ul><li>Home</li><li>About</li></ul></nav>'
                    '<div hidden><article><h1>Draft</h1></article></div>'
                    '<article><h1>Topic</h1><p>Words.</p></article></body></html>', encoding='utf-8')
    outcome = decoded(path)
    # The hidden draft is no region; the region's elements are numbered over the whole page: html, body, nav,
    # ul, two items, then the article, its heading and its paragraph.
    assert outcome.text == 'Topic\n\nWords.'
    assert [unit.location.block for unit in outcome.result.units] == [8, 9]


def test_html_headings_and_blocks_inside_any_element_keep_their_structure(tmp_path):
    path = tmp_path / 'cards.html'
    path.write_text('<html><body>'
                    '<figure><h2>Setup</h2><p>Alpha</p></figure>'
                    '<details><summary>More</summary><h2>Install</h2><p>Run x</p></details>'
                    '<a href="notes.html"><h2>Release notes</h2><p>Read them.</p></a>'
                    '<ul><li><h3>Item title</h3><p>Item words.</p></li><li>Plain item</li></ul>'
                    '<table><caption>Revenue</caption><tr><td>Total<details><summary>Q1</summary>42</details></td></tr>'
                    '</table></body></html>', encoding='utf-8')
    outcome = decoded(path)
    assert [(s.title, s.level) for s in outcome.result.outline] == [
        ('Setup', 2), ('Install', 2), ('Release notes', 2), ('Item title', 3)]
    assert [outcome.text[u.span.start:u.span.end] for u in outcome.result.units if u.kind != 'heading'] == [
        'Alpha', 'More', 'Run x', 'Read them.', 'Item words.', 'Plain item', 'Revenue', 'Total  Q1 42']
    # The caption is the page's own words, read before its table's rows.
    (table,) = [unit for unit in outcome.result.units if unit.kind == 'table']
    assert outcome.text.index('Revenue') < table.span.start


def test_a_link_around_whole_blocks_gives_each_of_its_blocks_its_target(tmp_path):
    path = tmp_path / 'cards.html'
    # The parser closes a link before a table, so a table inside a card sits in a block of its own.
    path.write_text('<html><body><a href="notes.html#latest"><h2 id="card">Release notes</h2>'
                    '<p>Read them first.</p>Loose words.<div><table><caption>Totals</caption>'
                    '<tr><td>Cell words</td></tr></table></div>Closing words.</a><p>After the card.</p></body></html>',
                    encoding='utf-8')
    outcome = decoded(path)
    # A card's heading, paragraph, loose words before and after its blocks, caption and cells each link to the
    # card's target; words after the card do not.
    assert [(outcome.text[link.span.start:link.span.end], link.target, link.fragment)
            for link in outcome.result.links] == [
        ('Release notes', 'notes.html', 'latest'), ('Read them first.', 'notes.html', 'latest'),
        ('Loose words.', 'notes.html', 'latest'), ('Totals', 'notes.html', 'latest'),
        ('Cell words', 'notes.html', 'latest'), ('Closing words.', 'notes.html', 'latest')]
    assert [(s.title, s.level) for s in outcome.result.outline] == [('Release notes', 2)]
    assert [anchor.name for anchor in outcome.result.anchors] == ['card']
    assert outcome.text.endswith('After the card.')


def test_a_link_around_the_main_region_gives_its_blocks_its_target(tmp_path):
    path = tmp_path / 'card.html'
    path.write_text('<html><body><nav>Home</nav><a href="card.html"><article><h2>Title</h2><p>Words</p>'
                    '</article></a></body></html>', encoding='utf-8')
    outcome = decoded(path)
    # The article is the page's main region; the card link around it still links its heading and paragraph.
    assert outcome.text == 'Title\n\nWords'
    assert [(outcome.text[link.span.start:link.span.end], link.target) for link in outcome.result.links] == [
        ('Title', 'card.html'), ('Words', 'card.html')]


def _replaced(outcome) -> int:
    return sum(note.extent for note in outcome.result.notes if note.reason == 'replaced_characters')


@pytest.mark.parametrize('charset', ['', '<meta charset="windows-1252">'])
def test_a_nul_in_a_web_page_is_replaced_and_counted_and_cuts_nothing(tmp_path, charset):
    path = tmp_path / 'nul.html'
    encoding = 'cp1252' if charset else 'utf-8'
    path.write_bytes((f'<html><head>{charset}</head><body><p>Caf\u00e9 one\x00two.</p>'
                      '<p><a href="x\x00y.html">Link words</a> and <a href="kept.html">kept</a>.</p>'
                      '<p id="t\x00ail">Tail words.</p></body></html>').encode(encoding))
    outcome = decoded(path)
    # The NUL in the text is the one replaced character; the page reads on past the NUL in the link.
    assert outcome.text == 'Caf\u00e9 one\ufffdtwo.\n\nLink words and kept.\n\nTail words.'
    assert _replaced(outcome) == 1
    # A link target or anchor name holding a NUL is no target or name; its words stay.
    assert [link.target for link in outcome.result.links] == ['kept.html']
    assert outcome.result.anchors == ()


def test_a_page_using_a_private_character_keeps_it_beside_a_replaced_nul(tmp_path):
    path = tmp_path / 'private.html'
    path.write_bytes('<html><body><p>Icon \ue000 then\x00 end.</p></body></html>'.encode('utf-8'))
    outcome = decoded(path)
    assert outcome.text == 'Icon \ue000 then\ufffd end.' and _replaced(outcome) == 1


def test_a_private_character_a_reference_names_is_kept_beside_a_replaced_nul(tmp_path):
    path = tmp_path / 'referenced.html'
    path.write_bytes(b'<html><body><p>Hex &#xE000; decimal &#57345; bare &#xE002 then\x00 end.</p>'
                     b'<p><a href="icon\xee\x80\x80.html">kept</a></p></body></html>')
    outcome = decoded(path)
    # Each referenced character stays itself; only the NUL is replaced and counted.
    assert outcome.text == 'Hex \ue000 decimal \ue001 bare \ue002 then\ufffd end.\n\nkept'
    assert _replaced(outcome) == 1 and [link.target for link in outcome.result.links] == ['icon\ue000.html']


@pytest.mark.parametrize('codec', ['utf-16-le', 'utf-16-be', 'utf-32-le', 'utf-32-be'])
def test_a_page_in_utf16_or_utf32_is_read_whole_by_its_byte_order_mark(tmp_path, codec):
    path = tmp_path / 'wide.html'
    mark = {'utf-16-le': codecs.BOM_UTF16_LE, 'utf-16-be': codecs.BOM_UTF16_BE,
            'utf-32-le': codecs.BOM_UTF32_LE, 'utf-32-be': codecs.BOM_UTF32_BE}[codec]
    path.write_bytes(mark + '<html><body><p>Caf\u00e9 report.</p></body></html>'.encode(codec))
    outcome = decoded(path)
    assert outcome.text == 'Caf\u00e9 report.' and _replaced(outcome) == 0


@pytest.mark.parametrize('declaration', ['<meta charset="unknown-x">', ''])
def test_a_nul_page_is_decoded_by_its_declaration_only(tmp_path, declaration):
    path = tmp_path / 'declared.html'
    # A label no codec answers to declares nothing; words that only look like a declaration declare nothing.
    path.write_bytes((f'<html><head>{declaration}</head><body><p>Example: encoding=ascii, Caf\u00e9.</p>'
                      '<p>A<a href="x\x00y.html">link</a> and the words after it.</p></body></html>').encode())
    outcome = decoded(path)
    assert outcome.text == 'Example: encoding=ascii, Caf\u00e9.\n\nAlink and the words after it.'
    assert _replaced(outcome) == 0 and outcome.result.links == ()


def test_a_link_nested_in_a_link_keeps_its_words_and_its_target(tmp_path):
    path = tmp_path / 'nested.html'
    path.write_text('<html><body><p><a href="outer.html">BEFORE <span>x <a href="inner.html" id="in">INNER</a> y</span> AFTER'
                    '</a></p><div><a href="card.html"><p>Card <a href="deep.html">deep</a> words.</p></a></div>'
                    '<p><a href="one.html">one <span id="mark">link</span> whole</a></p></body></html>',
                    encoding='utf-8')
    outcome = decoded(path)
    assert outcome.text == 'BEFORE x INNER y AFTER\n\nCard deep words.\n\none link whole'
    # Words around the inner link link to the outer target; the inner link keeps its own.
    assert [(outcome.text[link.span.start:link.span.end].strip(), link.target) for link in outcome.result.links] == [
        ('BEFORE x', 'outer.html'), ('INNER', 'inner.html'), ('y AFTER', 'outer.html'),
        ('Card', 'card.html'), ('deep', 'deep.html'), ('words.', 'card.html'), ('one link whole', 'one.html')]
    # An anchor inside a link names its place without splitting the link: the inner link's name lands at its words,
    # and one within a run of words at the run's start.
    assert [(anchor.name, anchor.offset) for anchor in outcome.result.anchors] == [
        ('in', outcome.text.index('INNER')), ('mark', outcome.text.index('one link'))]


def test_a_name_just_before_a_nested_link_lands_at_its_words(tmp_path):
    path = tmp_path / 'named.html'
    path.write_text('<html><body><p><a href="outer.html">BEFORE <span id="gap"> <a href="inner.html">INNER</a>'
                    '</span> AFTER</a></p></body></html>', encoding='utf-8')
    outcome = decoded(path)
    # Only spaces lie between the name and the nested link, so it names where the link's words are.
    [anchor] = outcome.result.anchors
    assert anchor.name == 'gap' and anchor.offset >= outcome.text.index(' INNER')


@pytest.mark.parametrize('base', ['', '<base href=" https://example.com/docs/ ">'])
def test_a_web_link_address_is_read_without_the_breaks_a_browser_leaves_out(tmp_path, base):
    path = tmp_path / 'wrapped.html'
    path.write_text(f'<html><head>{base}</head><body><p><a href=" guide/\nstart\t.html\r\n">Start</a> and '
                    '<a href="#to%00p">top</a> and <a href="#here">here</a>.</p></body></html>', encoding='utf-8')
    outcome = decoded(path)
    assert outcome.text == 'Start and top and here.'
    # A wrapped address, and the page's base, are read as a browser reads them; a fragment naming a NUL is dropped.
    assert [(link.target, link.fragment) for link in outcome.result.links] == (
        [('https://example.com/docs/guide/start.html', None), ('https://example.com/docs/', 'here')] if base
        else [('guide/start.html', None), ('', 'here')])


def test_a_pdf_link_address_it_cannot_read_leaves_out_that_link_only(tmp_path):
    path = fixtures.linked_pdf(tmp_path / 'linked.pdf', ['guide/start.html', '../other', '/root', '?at=12:00', 'café',
                                                        'http://[broken/location', 'gu\tide.pdf'],
                               base='https://example.com/docs/')
    outcome = decoded(path)
    # The page and its readable link are kept; the broken address is one link left out, not the whole PDF.
    assert outcome.disposition == 'parsed' and fixtures.TEXT in outcome.text
    assert [link.target for link in outcome.result.links] == [
        'https://example.com/docs/guide/start.html', 'https://example.com/other', 'https://example.com/root',
        'https://example.com/docs/?at=12:00', 'https://example.com/docs/café']
    assert [(note.reason, note.extent) for note in outcome.result.notes
            if note.reason == 'PDF_invalid_link_targets'] == [('PDF_invalid_link_targets', 2)]
    bad_base = fixtures.linked_pdf(path, ['https://example.com/guide'], base='https://example.com/bad\tbase')
    outcome = decoded(bad_base)
    assert not outcome.result.links and outcome.omissions == {'PDF_invalid_link_targets'}


def test_a_pdf_whose_uri_entry_is_no_dictionary_keeps_its_page_and_links(tmp_path):
    path = fixtures.linked_pdf(tmp_path / 'linked.pdf', ['https://example.com/guide.html'],
                               uri_entry='not-a-dictionary')
    outcome = decoded(path)
    assert outcome.disposition == 'parsed' and fixtures.TEXT in outcome.text
    assert [link.target for link in outcome.result.links] == ['https://example.com/guide.html']


@pytest.mark.parametrize(('renamed', 'shown'), [
    ('word/header%20North.xml', 'word/header%20North.xml'),
    ('word/en-t\u00eate (1).xml', 'word/en-t\u00eate (1).xml'),
    # A control character is shown percent-encoded, and a name past the bound is cut to it.
    ('word/header\t1.xml', 'word/header%091.xml'),
    ('word/' + 'h' * 300 + '.xml', ('word/' + 'h' * 300)[:255] + '~'),
    # A cut that would end on a `..` step ends on `~` instead; a C1 control is shown as its UTF-8 bytes.
    ('word/' + 'a' * 248 + '/..header.xml', 'word/' + 'a' * 248 + '/.~'),
    ('word/header\x851.xml', 'word/header%C2%851.xml'),
], ids=['escape', 'accent', 'tab', 'long', 'climb', 'c1'])
def test_a_word_part_named_as_the_package_allows_is_read(tmp_path, renamed, shown):
    from docx import Document

    document = Document()
    document.add_paragraph('Body words.')
    document.sections[0].header.paragraphs[0].text = 'Header words.'
    saved = tmp_path / 'plain.docx'
    document.save(saved)
    with zipfile.ZipFile(saved) as source:
        package = {name: source.read(name) for name in source.namelist()}
    header = next(name for name in package if name.startswith('word/header'))
    package[renamed] = package.pop(header)
    written = renamed.replace('\t', '&#9;')
    package['word/_rels/document.xml.rels'] = package['word/_rels/document.xml.rels'].replace(
        header.removeprefix('word/').encode(), written.removeprefix('word/').encode())
    package['[Content_Types].xml'] = package['[Content_Types].xml'].replace(
        ('/' + header).encode(), ('/' + written).encode())
    path = tmp_path / 'renamed.docx'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as target:
        for name, content in package.items():
            target.writestr(name, content)
    outcome = decoded(path)
    # The header is read under its own name; its name never refuses the document.
    assert outcome.disposition == 'parsed' and 'Header words.' in outcome.text and 'Body words.' in outcome.text
    assert shown in {unit.location.part for unit in outcome.result.units}


def test_html_row_spans_stay_inside_their_row_group(tmp_path):
    path = tmp_path / 'groups.html'
    path.write_text('<html><body><table><tbody><tr><th>Region</th><th>Total</th></tr>'
                    '<tr><td rowspan="0">North</td><td>40</td></tr><tr><td>55</td></tr></tbody>'
                    '<tbody><tr><td rowspan="3">South</td><td>9</td></tr></tbody>'
                    '<tbody><tr><td>East</td><td>7</td></tr></tbody></table></body></html>', encoding='utf-8')
    outcome = decoded(path)
    # A span of 0 reaches its group's last row, and no span passes into the next group.
    assert _cells(outcome) == [
        ('Region', 0, 0, 1, 1, False), ('Total', 0, 1, 1, 1, False),
        ('North', 1, 0, 2, 1, False), ('40', 1, 1, 1, 1, False),
        ('North', 1, 0, 2, 1, True), ('55', 2, 1, 1, 1, False),
        ('South', 3, 0, 1, 1, False), ('9', 3, 1, 1, 1, False),
        ('East', 4, 0, 1, 1, False), ('7', 4, 1, 1, 1, False),
    ]


def test_powerpoint_line_breaks_groups_and_links(tmp_path):
    from pptx import Presentation
    from pptx.util import Inches

    path = tmp_path / 'group.pptx'
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    group = slide.shapes.add_group_shape()
    box = group.shapes.add_textbox(0, 0, Inches(6), Inches(2))
    paragraph = box.text_frame.paragraphs[0]
    paragraph.add_run().text = 'First line'
    paragraph.add_line_break()
    run = paragraph.add_run()
    run.text = 'Second line'
    run.hyperlink.address = 'guide.pdf'
    presentation.save(path)
    outcome = decoded(path)
    assert 'First line\nSecond line' in outcome.text
    [link] = outcome.result.links
    assert (outcome.text[link.span.start:link.span.end], link.target) == ('Second line', 'guide.pdf')


def test_input_size_and_worker_timeout_leave_only_that_document_out(tmp_path, monkeypatch):
    from daecore.document_extraction import limits

    path = tmp_path / 'large.pdf'
    with path.open('wb') as output:
        output.truncate(64 * 1024 * 1024 + 1)
    outcome = decoded(path)
    assert (outcome.disposition, outcome.result) == ('limit', None)
    assert outcome.reason == 'input byte limit exceeded (64 MiB)'
    path = fixtures.pdf(tmp_path / 'slow.pdf')
    # A fast machine reads this page within a millisecond.
    monkeypatch.setattr(limits, 'WORKER_SECONDS', .00001)
    outcome = decoded(path)
    assert (outcome.disposition, outcome.result, outcome.cause) == ('limit', None, 'time_limit')
    assert outcome.reason == 'document extraction time limit exceeded (1e-05 seconds)'


@pytest.mark.parametrize('encoding,meta', [('utf-8', ''), ('utf-16', ''),
                                          ('cp1252', '<meta charset="windows-1252">')])
def test_html_encoding_and_inline_links_preserve_authored_text(tmp_path, encoding, meta):
    path = tmp_path / 'names.html'
    path.write_bytes((f'<html><head>{meta}</head><body><h1>Guide</h1>'
                      '<div>Café Zürich — <a href="policy.pdf">deployment policy</a>.</div>'
                      '<table><tr hidden><td>HIDDEN_TABLE_TEXT</td></tr>'
                      '<tr><td><p>Keep</p><p>rollback</p></td></tr></table></body></html>').encode(encoding))
    result = decoded(path)
    assert result.disposition == 'parsed', result.reason
    assert 'Café Zürich — deployment policy.' in result.text
    [link] = result.result.links
    assert (result.text[link.span.start:link.span.end], link.target) == ('deployment policy', 'policy.pdf')
    assert 'HIDDEN' not in result.text
    assert 'Keeprollback' not in result.text
    assert 'Keep' in result.text and 'rollback' in result.text


def test_word_deleted_rows_and_cells_are_not_current_text(tmp_path):
    from docx import Document
    from docx.oxml import OxmlElement

    path = tmp_path / 'table-edits.docx'
    document = Document()
    table = document.add_table(rows=3, cols=1)
    table.cell(0, 0).text = 'Current row'
    table.cell(1, 0).text = 'DELETED_ROW_WORDS'
    table.cell(2, 0).text = 'DELETED_CELL_WORDS'
    properties = OxmlElement('w:trPr')
    properties.append(OxmlElement('w:del'))
    table.rows[1]._tr.insert(0, properties)
    table.cell(2, 0)._tc.get_or_add_tcPr().append(OxmlElement('w:cellDel'))
    document.save(path)
    result = decoded(path)
    assert 'Current row' in result.text
    assert 'DELETED' not in result.text


def _cells(outcome):
    table = next(unit for unit in outcome.result.units if unit.kind == 'table')
    return [(outcome.text[c.span.start:c.span.end], c.row, c.column, c.row_span, c.column_span, c.inherited)
            for c in table.cells]


def test_merged_word_cells_keep_their_spans_and_label_the_rows_they_cover(tmp_path):
    from docx import Document

    path = tmp_path / 'merged.docx'
    document = Document()
    table = document.add_table(rows=3, cols=3)
    for row, values in enumerate((('Region', 'Quarter', 'Total'), ('North', 'Q1', '40'), ('', 'Q2', '55'))):
        for column, value in enumerate(values):
            table.cell(row, column).text = value
    table.cell(1, 0).merge(table.cell(2, 0))  # North spans two rows
    table.cell(0, 1).merge(table.cell(0, 2))  # one heading over two columns
    document.save(path)

    outcome = decoded(path)
    assert _cells(outcome) == [
        ('Region', 0, 0, 1, 1, False), ('Quarter / Total', 0, 1, 1, 2, False),
        ('North', 1, 0, 2, 1, False), ('Q1', 1, 1, 1, 1, False), ('40', 1, 2, 1, 1, False),
        ('North', 1, 0, 2, 1, True), ('Q2', 2, 1, 1, 1, False), ('55', 2, 2, 1, 1, False),
    ]
    assert 'North | Q2 | 55' in outcome.text


def test_a_word_row_that_skips_its_first_grid_column_keeps_each_cell_under_its_column(tmp_path):
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    path = tmp_path / 'skipped.docx'
    document = Document()
    table = document.add_table(rows=2, cols=2)
    for row, values in enumerate((('Region', 'Total'), ('', '55'))):
        for column, value in enumerate(values):
            table.cell(row, column).text = value
    # The second row leaves out its first grid column: its only cell is the Total column's.
    row = table.rows[1]._tr
    row.remove(row.tc_lst[0])
    skipped = OxmlElement('w:gridBefore')
    skipped.set(qn('w:val'), '1')
    row.get_or_add_trPr().append(skipped)
    document.save(path)

    outcome = decoded(path)
    assert _cells(outcome) == [('Region', 0, 0, 1, 1, False), ('Total', 0, 1, 1, 1, False),
                               ('', 1, 0, 1, 1, False), ('55', 1, 1, 1, 1, False)]


def test_merged_html_cells_keep_their_spans_and_label_the_rows_they_cover(tmp_path):
    path = tmp_path / 'merged.html'
    path.write_text('<html><body><table>'
                    '<tr><th>Region</th><th colspan="2">Results</th></tr>'
                    '<tr><td rowspan="2">North</td><td>Q1</td><td>40</td></tr>'
                    '<tr><td>Q2</td><td>55</td></tr></table></body></html>', encoding='utf-8')
    outcome = decoded(path)
    assert _cells(outcome) == [
        ('Region', 0, 0, 1, 1, False), ('Results', 0, 1, 1, 2, False),
        ('North', 1, 0, 2, 1, False), ('Q1', 1, 1, 1, 1, False), ('40', 1, 2, 1, 1, False),
        ('North', 1, 0, 2, 1, True), ('Q2', 2, 1, 1, 1, False), ('55', 2, 2, 1, 1, False),
    ]
    assert outcome.text == 'Region | Results\nNorth | Q1 | 40\nNorth | Q2 | 55'


def test_merged_powerpoint_cells_keep_their_spans(tmp_path):
    from pptx import Presentation
    from pptx.util import Inches

    path = tmp_path / 'merged.pptx'
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    table = slide.shapes.add_table(3, 2, Inches(1), Inches(1), Inches(6), Inches(2)).table
    for row, values in enumerate((('Region', 'Total'), ('North', '40'), ('', '55'))):
        for column, value in enumerate(values):
            table.cell(row, column).text = value
    table.cell(1, 0).merge(table.cell(2, 0))
    presentation.save(path)

    outcome = decoded(path)
    assert _cells(outcome) == [
        ('Region', 0, 0, 1, 1, False), ('Total', 0, 1, 1, 1, False),
        ('North', 1, 0, 2, 1, False), ('40', 1, 1, 1, 1, False),
        ('North', 1, 0, 2, 1, True), ('55', 2, 1, 1, 1, False),
    ]


def _table_opening_with_an_empty_row(path):
    """Two rows and two columns: an empty first row, whose first cell also spans the second, and one filled cell."""
    if path.suffix == '.html':
        path.write_text('<table><tr><td rowspan="2"></td><td></td></tr><tr><td>Words</td></tr></table>', encoding='utf-8')
        return path
    if path.suffix == '.docx':
        from docx import Document

        document = Document()
        table = document.add_table(rows=2, cols=2)
    else:
        from pptx import Presentation

        document = Presentation()
        slide = document.slides.add_slide(document.slide_layouts[6])
        table = slide.shapes.add_table(2, 2, 0, 0, 1000, 1000).table
    table.cell(0, 0).merge(table.cell(1, 0))
    table.cell(1, 1).text = 'Words'
    document.save(path)
    return path


@pytest.mark.parametrize('suffix', ['html', 'docx', 'pptx'])
def test_a_table_opening_with_an_empty_row_and_an_empty_merged_cell_is_read(tmp_path, suffix):
    outcome = decoded(_table_opening_with_an_empty_row(tmp_path / f'empty-corner.{suffix}'))
    assert outcome.text.endswith(' | Words')
    # The empty corner keeps its place in the first row, and nothing is copied from the row left out.
    assert _cells(outcome) == [('', 0, 0, 2, 1, False), ('Words', 1, 1, 1, 1, False)]


@pytest.mark.parametrize('suffix', ['pdf', 'html', 'docx', 'pptx'])
def test_a_soft_hyphen_never_splits_a_word(tmp_path, suffix):
    path = tmp_path / f'hyphenated.{suffix}'
    words = 'Char\u00adac\u00adter\u00adis\u00adtic words.'
    if suffix == 'pdf':
        fixtures.pdf(path, (words.replace('\u00ad', 'X'),), mappings=((ord('X'), 0x00AD),))
    elif suffix == 'html':
        path.write_text(f'<p>{words.replace(chr(0xAD), "&shy;")}</p>', encoding='utf-8')
    elif suffix == 'docx':
        from docx import Document

        document = Document()
        document.add_paragraph(words)
        document.save(path)
    else:
        from pptx import Presentation

        document = Presentation()
        slide = document.slides.add_slide(document.slide_layouts[6])
        slide.shapes.add_textbox(0, 0, 1000, 1000).text_frame.text = words
        document.save(path)
    assert decoded(path).text.endswith('Characteristic words.')


def test_document_literal_syntax_cannot_create_false_headings_or_hide_locations(tmp_path):
    path = tmp_path / 'literal.html'
    path.write_text('<html><body><h1>Cost *limit* &lt;value&gt; {#authored} ###</h1>'
                    '<p>Line one<br/>---<br/>Line two<br/>&lt;!-- literal comment</p>'
                    '<h2>## Second section</h2><p># Visible current text.</p></body></html>', encoding='utf-8')
    result = decoded(path)
    assert result.disposition == 'parsed', result.reason
    # Authored text is stored as written: markup-like words make no heading, and no word is escaped.
    assert [(s.title, s.level) for s in result.result.outline] == [
        ('Cost *limit* <value> {#authored} ###', 1), ('## Second section', 2)]
    assert 'Line one\n---\nLine two\n<!-- literal comment' in result.text
    assert '# Visible current text.' in result.text


@pytest.mark.parametrize('suffix', ['docx', 'pptx'])
@pytest.mark.parametrize('depth', [70, 300])
def test_office_xml_depth_is_a_resource_failure(tmp_path, suffix, depth):
    path = getattr(fixtures, suffix)(tmp_path / f'deep.{suffix}')
    main = {'docx': 'word/document.xml', 'pptx': 'ppt/presentation.xml'}[suffix]
    _replace_part(path, main, '<node>' * depth + 'Text' + '</node>' * depth)
    outcome = decoded(path)
    assert (outcome.disposition, outcome.result) == ('limit', None)
    assert re.search(r'(?:nesting|XML parser resource) limit exceeded', outcome.reason)


def test_html_fragment_targets_survive_without_creating_active_markup(tmp_path):
    path = tmp_path / 'anchors.html'
    path.write_text('<html><body><h1 id="install">Install</h1>'
                    '<p>See <a href="#recovery">recovery</a> or <a href="">this file</a>.</p>'
                    '<h2 id="recovery">Recover</h2><p id="step">Keep the old release.</p>'
                    '<a name="legacy"></a><span id="x&quot;&gt;&lt;script&gt;">Safe text.</span>'
                    '<div hidden id="private">HIDDEN_CONTENT</div></body></html>', encoding='utf-8')
    result = decoded(path)
    assert result.disposition == 'parsed', result.reason
    outline = explicit_text_outline(result.result)
    anchors = {anchor.name: outline.entries[anchor.entry].title for anchor in outline.anchors}
    assert anchors['install'] == 'Install'
    assert anchors['recovery'] == anchors['step'] == anchors['legacy'] == 'Recover'
    assert 'x"><script>' in anchors
    assert 'private' not in anchors and 'HIDDEN' not in result.text
    assert any(link.target_kind == 'self' and link.fragment == 'recovery' for link in outline.links)
    assert any(link.target_kind == 'self' and not link.fragment for link in outline.links)
    assert '<script>' not in result.text


def test_html5_containers_and_base_urls_keep_link_meaning(tmp_path):
    path = tmp_path / 'modern.html'
    path.write_text('<!doctype html><html><head><base href="https://example.com/docs/"></head>'
                    '<body><main><article><section id="details"><h1>Policy</h1>'
                    '<p>Current details <a href="guide.html#install">installation</a> '
                    '<a href="">base document</a>.</p>'
                    '<figure><figcaption>Written caption.</figcaption></figure>'
                    '<aside>Side note.</aside></section></article></main>'
                    '<nav>Navigation</nav><header>Header</header><footer>Footer</footer>'
                    '</body></html>', encoding='utf-8')
    result = decoded(path)
    assert result.disposition == 'parsed', result.reason
    outline = explicit_text_outline(result.result)
    assert len(outline.entries) == 2
    anchor = next(item for item in outline.anchors if item.name == 'details')
    assert outline.entries[anchor.entry].title == 'Policy'
    assert 'Current details' in result.text and 'Written caption.' in result.text
    assert 'Navigation' not in result.text and 'Footer' not in result.text
    assert any(item.target == 'https://example.com/docs/guide.html' and item.fragment == 'install'
               for item in outline.links)
    assert any(item.target_kind == 'address' and item.target == 'https://example.com/docs/'
               for item in outline.links)


def test_html_parser_depth_failure_never_publishes_recovered_text(tmp_path):
    path = tmp_path / 'deep.html'
    path.write_text('<html><body>' + '<div>' * 300 + 'TRUNCATED_TEXT' + '</div>' * 300
                    + '</body></html>', encoding='utf-8')
    outcome = decoded(path)
    assert (outcome.disposition, outcome.result, outcome.text) == ('limit', None, '')
    assert outcome.reason.startswith('HTML parser resource limit exceeded')


def test_pdf_annotations_preserve_uri_and_page_links_without_running_actions(tmp_path):
    path = fixtures.pdf(tmp_path / 'links.pdf', (fixtures.TEXT, 'Recovery uses the previous deployment.'), annotations=(
        b'<< /Subtype /Link /Rect [0 0 20 20] /A << /S /URI /URI (guide.docx#recovery) >> >>',
        b'<< /Subtype /Link /Rect [20 0 40 20] /Dest [4 0 R /Fit] >>',
        b'<< /Subtype /Link /A << /S /JavaScript /JS (NEVER_EXECUTE) >> >>',
        b'<< /Subtype /Text /Contents (NEVER_INDEX) >>',
    ))
    result = decoded(path)
    assert result.disposition == 'parsed', result.reason
    outline = explicit_text_outline(result.result)
    assert any(item.target == 'guide.docx' and item.fragment == 'recovery' for item in outline.links)
    assert any(item.target_kind == 'self' and item.fragment == 'page-2' for item in outline.links)
    # The page's own heading takes the anchor a page link names.
    assert [entry.slug for entry in outline.entries[1:]] == ['page-1', 'page-2']
    assert 'PDF_unsupported_link_actions' in result.omissions
    assert 'PDF_annotations' in result.omissions
    assert 'NEVER' not in result.text


def test_word_bookmarks_and_external_hyperlinks_keep_their_targets(tmp_path):
    from docx import Document
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    path = tmp_path / 'links.docx'
    document = Document()
    paragraph = document.add_paragraph('See ')
    for target, label in [('guide.pdf', 'guide'), ('#recovery', 'recovery')]:
        hyperlink = OxmlElement('w:hyperlink')
        if target.startswith('#'):
            hyperlink.set(qn('w:anchor'), target[1:])
        else:
            hyperlink.set(qn('r:id'), document.part.relate_to(target, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
            hyperlink.set(qn('w:anchor'), 'page-1')
        run, text = OxmlElement('w:r'), OxmlElement('w:t')
        text.text = label
        run.append(text)
        hyperlink.append(run)
        paragraph._p.append(hyperlink)
    heading = document.add_heading('Recovery', 1)
    document.add_paragraph('Use the previous release.')
    bookmark = OxmlElement('w:bookmarkStart')
    bookmark.set(qn('w:id'), '1')
    bookmark.set(qn('w:name'), 'recovery')
    heading._p.addprevious(bookmark)
    document.save(path)
    result = decoded(path)
    assert result.disposition == 'parsed', result.reason
    outline = explicit_text_outline(result.result)
    assert any(item.target == 'guide.pdf' and item.fragment == 'page-1' for item in outline.links)
    assert any(item.target_kind == 'self' and item.fragment == 'recovery' for item in outline.links)
    bookmark = next(item for item in outline.anchors if item.name == 'recovery')
    assert outline.entries[bookmark.entry].title == 'Recovery'


def test_powerpoint_shape_and_text_slide_links_keep_original_document_targets(tmp_path):
    from pptx import Presentation
    from pptx.opc.constants import RELATIONSHIP_TYPE
    from pptx.oxml.xmlchemy import OxmlElement
    from pptx.util import Inches

    path = tmp_path / 'links.pptx'
    presentation = Presentation()
    first, second = [presentation.slides.add_slide(presentation.slide_layouts[6]) for _ in range(2)]
    box = first.shapes.add_textbox(0, 0, Inches(6), Inches(2))
    box.text = 'Read the recovery slide.'
    box.click_action.target_slide = second
    run = box.text_frame.paragraphs[0].add_run()
    run.text = 'Recovery'
    element = OxmlElement('a:hlinkClick')
    element.set('action', 'ppaction://hlinksldjump')
    element.set('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id',
                first.part.relate_to(second.part, RELATIONSHIP_TYPE.SLIDE))
    run._r.get_or_add_rPr().append(element)
    second.shapes.add_textbox(0, 0, Inches(6), Inches(2)).text = 'Restore the previous deployment.'
    presentation.save(path)
    result = decoded(path)
    assert result.disposition == 'parsed', result.reason
    outline = explicit_text_outline(result.result)
    assert len([item for item in outline.links if item.target_kind == 'self' and item.fragment == 'slide-2']) == 2
    assert any(entry.slug == 'slide-2' for entry in outline.entries)
