from __future__ import annotations

import hashlib
import json
import re
import zipfile

import pytest

from daecore.parsers.auto import parse_auto_outcome
from tests._helpers import extracted_documents as fixtures

pytestmark = pytest.mark.ci


@pytest.mark.parametrize('suffix,unused_module', [('html', 'pypdf.errors'), ('pdf', 'lxml.etree')])
def test_worker_imports_only_the_required_decoder(tmp_path, monkeypatch, suffix, unused_module):
    import sys

    from daecore.document_extraction import worker

    source = getattr(fixtures, suffix)(tmp_path / f'guide.{suffix}')
    output = tmp_path / 'result.json'
    monkeypatch.setattr(worker.logging, 'disable', lambda *_: None)
    monkeypatch.setitem(sys.modules, unused_module, None)
    worker.extract(str(source), f'.{suffix}', hashlib.sha256(source.read_bytes()).hexdigest(), str(output))
    assert json.loads(output.read_text(encoding='utf-8'))['disposition'] == 'parsed'


def test_the_decoder_memory_limit_holds_on_this_operating_system():
    import subprocess

    from daecore.subprocesses import python_command

    probe = '''
from daecore.document_extraction.limits import WORKER_BYTES
from daecore.document_extraction.worker import limit_memory
owner = limit_memory()
room = bytearray(WORKER_BYTES // 4)
del room
try:
    bytearray(2 * WORKER_BYTES)
except MemoryError:
    print('limited')
'''
    result = subprocess.run(python_command(probe), capture_output=True, text=True, timeout=60)
    assert (result.returncode, result.stdout.strip()) == (0, 'limited'), result.stderr


@pytest.mark.parametrize('suffix', ['pdf', 'html', 'htm', 'docx', 'pptx'])
def test_document_text_keeps_original_identity_and_locations(tmp_path, suffix):
    factory = getattr(fixtures, 'html' if suffix == 'htm' else suffix)
    path = factory(tmp_path / f'guide.{suffix}')
    outcome = parse_auto_outcome(path, 'guides', {}, tmp_path)

    assert outcome.disposition == 'parsed', outcome.to_dict()
    assert outcome.input_content_hash == hashlib.sha256(path.read_bytes()).hexdigest()
    assert outcome.extraction['format'] == ('html' if suffix == 'htm' else suffix)
    assert fixtures.TEXT in outcome.input_text
    assert outcome.chunks
    assert all(chunk['source_path'] == path.name for chunk in outcome.chunks)
    assert all(chunk['metadata']['source_document']['locations'] for chunk in outcome.chunks)
    assert 'NEVER' not in outcome.input_text


def test_office_tables_headers_footers_and_speaker_notes(tmp_path):
    word = parse_auto_outcome(fixtures.docx(tmp_path / 'word.docx'), 'guides', {}, tmp_path)
    slides = parse_auto_outcome(fixtures.pptx(tmp_path / 'slides.pptx'), 'guides', {}, tmp_path)
    assert 'Operations handbook' in word.input_text
    assert 'Internal procedures' in word.input_text
    assert 'Restore the previous deployment' in word.input_text
    assert 'Speaker notes:' in slides.input_text
    assert 'Confirm the replacement is healthy before switching.' in slides.input_text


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

    outcome = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert 'Keep the rollback package.' in outcome.input_text
    assert 'Inserted paragraph remains current.' in outcome.input_text
    assert 'WITHDRAWN' not in outcome.input_text


def test_pdf_partial_coverage_empty_text_and_passwords(tmp_path):
    from pypdf import PdfReader, PdfWriter

    mixed = fixtures.pdf(tmp_path / 'mixed.pdf', (fixtures.TEXT, ''))
    result = parse_auto_outcome(mixed, 'docs', {}, tmp_path)
    assert result.disposition == 'parsed'
    assert 'pages_without_text' in result.extraction['omissions']
    assert result.extraction['omitted_locations']['pages'] == [2]
    empty = fixtures.pdf(tmp_path / 'empty.pdf', ('',))
    assert parse_auto_outcome(empty, 'docs', {}, tmp_path).reason == 'no_text_layer'
    locked = tmp_path / 'locked.pdf'
    writer = PdfWriter(clone_from=PdfReader(mixed))
    writer.encrypt('test-only-password')
    writer.write(locked)
    refused = parse_auto_outcome(locked, 'docs', {}, tmp_path)
    assert (refused.disposition, refused.reason) == ('unsupported', 'password_protected')
    assert not refused.chunks


@pytest.mark.parametrize('suffix,body', [
    ('pdf', b'This is plain text, not PDF.'),
    ('html', b'This is plain text, not HTML.'),
    ('docx', b'This is not an Office package.'),
    ('pptx', b'This is not an Office package.'),
])
def test_document_filename_does_not_authorize_wrong_media(tmp_path, suffix, body):
    path = tmp_path / f'wrong.{suffix}'
    path.write_bytes(body)
    outcome = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert outcome.disposition == 'malformed'
    assert outcome.reason == 'format_mismatch'
    assert not outcome.chunks


def test_wrong_office_family_and_binary_plaintext_are_refused(tmp_path):
    path = fixtures.docx(tmp_path / 'wrong.pptx')
    result = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert result.reason == 'unsupported_Office_variant'
    renamed = fixtures.pdf(tmp_path / 'renamed.txt')
    assert parse_auto_outcome(renamed, 'docs', {}, tmp_path).disposition == 'unsupported'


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
        outcome = parse_auto_outcome(path, 'docs', {}, tmp_path)
        assert (outcome.disposition, outcome.chunks) == ('unsupported', [])
        assert outcome.reason == 'Office XML part size limit exceeded (8 MiB)'
        return
    result = parse_auto_outcome(path, 'docs', {}, tmp_path)
    if case == 'external':
        assert result.disposition == 'parsed'
        assert 'Office_external_resources' in result.extraction['omissions']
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
    outcome = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert (outcome.disposition, outcome.reason, outcome.chunks) == ('malformed', 'malformed_document', [])


def test_html_keeps_written_links_without_loading_resources(tmp_path):
    secret = tmp_path / 'secret.txt'
    secret.write_text('DO_NOT_READ_EXTERNAL_RESOURCE', encoding='utf-8')
    path = tmp_path / 'local.htm'
    path.write_text(f'<html><body><h1>Guide</h1><p>{fixtures.TEXT}</p>'
                    f'<iframe src="{secret.as_uri()}"></iframe><object data="{secret.as_uri()}"></object>'
                    f'<img src="{secret.as_uri()}"><p hidden>HIDDEN_WORDS</p>'
                    '<p><a href="guide.pdf#page-1">Deployment guide</a></p></body></html>', encoding='utf-8')
    outcome = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert 'DO' not in outcome.input_text
    assert 'HIDDEN' not in outcome.input_text
    assert '[Deployment guide](<guide.pdf#page-1>)' in outcome.input_text
    assert 'HTML_nontext_or_hidden_content' in outcome.extraction['omissions']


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
    outcome = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert 'First line\n[Second line](<guide.pdf>)' in outcome.input_text


def test_document_outcome_diagnostics_do_not_include_document_text(tmp_path):
    path = fixtures.docx(tmp_path / 'private.docx')
    result = parse_auto_outcome(path, 'docs', {}, tmp_path)
    diagnostic = json.dumps(result.to_dict())
    assert fixtures.TEXT not in diagnostic
    assert 'Release policy' not in diagnostic


def test_input_size_and_worker_timeout_leave_only_that_document_out(tmp_path, monkeypatch):
    from daecore.document_extraction import limits

    path = tmp_path / 'large.pdf'
    with path.open('wb') as output:
        output.truncate(64 * 1024 * 1024 + 1)
    outcome = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert (outcome.disposition, outcome.chunks) == ('unsupported', [])
    assert outcome.reason == 'input byte limit exceeded (64 MiB)'
    path = fixtures.pdf(tmp_path / 'slow.pdf')
    monkeypatch.setattr(limits, 'WORKER_SECONDS', .001)
    outcome = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert (outcome.disposition, outcome.chunks) == ('unsupported', [])
    assert outcome.reason == 'document extraction time limit exceeded (0.001 seconds)'


@pytest.mark.parametrize('encoding,meta', [('utf-8', ''), ('utf-16', ''),
                                          ('cp1252', '<meta charset="windows-1252">')])
def test_html_encoding_and_inline_links_preserve_authored_text(tmp_path, encoding, meta):
    path = tmp_path / 'names.html'
    path.write_bytes((f'<html><head>{meta}</head><body><h1>Guide</h1>'
                      '<div>Café Zürich — <a href="policy.pdf">deployment policy</a>.</div>'
                      '<table><tr hidden><td>HIDDEN_TABLE_TEXT</td></tr>'
                      '<tr><td><p>Keep</p><p>rollback</p></td></tr></table></body></html>').encode(encoding))
    result = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert result.disposition == 'parsed', result.to_dict()
    assert 'Café Zürich — [deployment policy](<policy.pdf>).' in result.input_text
    assert 'HIDDEN' not in result.input_text
    assert 'Keeprollback' not in result.input_text
    assert 'Keep' in result.input_text and 'rollback' in result.input_text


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
    result = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert 'Current row' in result.input_text
    assert 'DELETED' not in result.input_text


def test_document_literal_syntax_cannot_create_false_headings_or_hide_locations(tmp_path):
    from daecore.documents.outline import outline_document

    path = tmp_path / 'literal.html'
    path.write_text('<html><body><h1>Cost *limit* &lt;value&gt; {#authored} ###</h1>'
                    '<p>Line one<br/>---<br/>Line two<br/>&lt;!-- literal comment</p>'
                    '<h2>Second section</h2><p>Visible current text.</p></body></html>', encoding='utf-8')
    result = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert result.disposition == 'parsed', result.to_dict()
    outline = outline_document(result.input_text, markdown=True, heading_attributes=False)
    assert [entry.title for entry in outline.entries[1:]] == [
        item['heading'] for item in result.extraction['sections']
    ]
    assert len(outline.entries) == 3
    assert 'Cost *limit* <value> {#authored} ###' in outline.entries[1].title
    assert all(chunk['metadata']['source_document']['locations'] for chunk in result.chunks)


@pytest.mark.parametrize('suffix', ['html', 'docx'])
@pytest.mark.parametrize('split', [False, True])
def test_authored_part_suffix_keeps_locations_before_and_after_chunk_splitting(tmp_path, suffix, split):
    from daecore.chunking.structural import MAX_SECTION_CHARS

    heading = 'Recovery (part 1/2)'
    body = fixtures.TEXT * (2 * MAX_SECTION_CHARS // len(fixtures.TEXT) if split else 1)
    path = tmp_path / f'parts.{suffix}'
    if suffix == 'html':
        path.write_text(f'<html><body><h1>{heading}</h1><p>{body}</p></body></html>', encoding='utf-8')
    else:
        from docx import Document

        document = Document()
        document.add_heading(heading, 1)
        document.add_paragraph(body)
        document.save(path)
    result = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert result.disposition == 'parsed'
    assert (len(result.chunks) > 1) is split
    for chunk in result.chunks:
        assert heading in chunk['section_path']
        assert chunk['metadata']['source_document']['locations'] == [result.extraction['sections'][0]['location']]


@pytest.mark.parametrize('suffix', ['docx', 'pptx'])
@pytest.mark.parametrize('depth', [70, 300])
def test_office_xml_depth_is_a_resource_failure(tmp_path, suffix, depth):
    path = getattr(fixtures, suffix)(tmp_path / f'deep.{suffix}')
    with zipfile.ZipFile(path, 'a') as package:
        package.writestr('deep.xml', '<node>' * depth + 'Text' + '</node>' * depth)
    outcome = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert (outcome.disposition, outcome.chunks) == ('unsupported', [])
    assert re.search(r'(?:nesting|XML parser resource) limit exceeded', outcome.reason)


def test_html_fragment_targets_survive_without_creating_active_markup(tmp_path):
    from daecore.documents.outline import outline_document

    path = tmp_path / 'anchors.html'
    path.write_text('<html><body><h1 id="install">Install</h1>'
                    '<p>See <a href="#recovery">recovery</a> or <a href="">this file</a>.</p>'
                    '<h2 id="recovery">Recover</h2><p id="step">Keep the old release.</p>'
                    '<a name="legacy"></a><span id="x&quot;&gt;&lt;script&gt;">Safe text.</span>'
                    '<div hidden id="private">HIDDEN_CONTENT</div></body></html>', encoding='utf-8')
    result = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert result.disposition == 'parsed', result.to_dict()
    outline = outline_document(result.input_text, markdown=True, heading_attributes=False)
    anchors = {anchor.name: outline.entries[anchor.entry].title for anchor in outline.anchors}
    assert anchors['install'] == 'Section 1 — Install'
    assert anchors['recovery'] == anchors['step'] == anchors['legacy'] == 'Section 2 — Recover'
    assert 'x"><script>' in anchors
    assert 'private' not in anchors and 'HIDDEN' not in result.input_text
    assert any(link.target_kind == 'self' and link.fragment == 'recovery' for link in outline.links)
    assert any(link.target_kind == 'self' and not link.fragment for link in outline.links)
    assert '<script>' not in result.input_text


def test_html5_containers_and_base_urls_keep_link_meaning(tmp_path):
    from daecore.documents.outline import outline_document

    path = tmp_path / 'modern.html'
    path.write_text('<!doctype html><html><head><base href="https://example.com/docs/"></head>'
                    '<body><main><article><section id="details"><h1>Policy</h1>'
                    '<p>Current details <a href="guide.html#install">installation</a> '
                    '<a href="">base document</a>.</p>'
                    '<figure><figcaption>Written caption.</figcaption></figure>'
                    '<aside>Side note.</aside></section></article></main>'
                    '<nav>Navigation</nav><header>Header</header><footer>Footer</footer>'
                    '</body></html>', encoding='utf-8')
    result = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert result.disposition == 'parsed', result.to_dict()
    outline = outline_document(result.input_text, markdown=True, heading_attributes=False)
    assert len(outline.entries) == 2
    anchor = next(item for item in outline.anchors if item.name == 'details')
    assert outline.entries[anchor.entry].title == 'Section 1 — Policy'
    assert 'Current details' in result.input_text
    assert any(item.target == 'https://example.com/docs/guide.html' and item.fragment == 'install'
               for item in outline.links)
    assert any(item.target_kind == 'address' and item.target == 'https://example.com/docs/'
               for item in outline.links)


def test_html_parser_depth_failure_never_publishes_recovered_text(tmp_path):
    path = tmp_path / 'deep.html'
    path.write_text('<html><body>' + '<div>' * 300 + 'TRUNCATED_TEXT' + '</div>' * 300
                    + '</body></html>', encoding='utf-8')
    outcome = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert (outcome.disposition, outcome.chunks, outcome.input_text) == ('unsupported', [], None)
    assert outcome.reason.startswith('HTML parser resource limit exceeded')


def test_pdf_annotations_preserve_uri_and_page_links_without_running_actions(tmp_path):
    from pypdf import PdfWriter
    from pypdf.annotations import Link
    from pypdf.generic import DictionaryObject, NameObject, TextStringObject

    from daecore.documents.outline import outline_document

    path = fixtures.pdf(tmp_path / 'links.pdf', (fixtures.TEXT, 'Recovery uses the previous deployment.'))
    writer = PdfWriter(clone_from=path)
    writer.add_annotation(0, Link(rect=(0, 0, 20, 20), url='guide.docx#recovery'))
    writer.add_annotation(0, Link(rect=(20, 0, 40, 20), target_page_index=1))
    writer.add_annotation(0, DictionaryObject({NameObject('/Type'): NameObject('/Annot'),
        NameObject('/Subtype'): NameObject('/Link'), NameObject('/A'): DictionaryObject({
            NameObject('/S'): NameObject('/JavaScript'), NameObject('/JS'): TextStringObject('NEVER_EXECUTE')})}))
    writer.write(path)
    result = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert result.disposition == 'parsed', result.to_dict()
    outline = outline_document(result.input_text, markdown=True)
    assert any(item.target == 'guide.docx' and item.fragment == 'recovery' for item in outline.links)
    assert any(item.target_kind == 'self' and item.fragment == 'page-2' for item in outline.links)
    assert 'PDF_unsupported_link_actions' in result.extraction['omissions']
    assert 'NEVER' not in result.input_text


def test_word_bookmarks_and_external_hyperlinks_keep_their_targets(tmp_path):
    from docx import Document
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    from daecore.documents.outline import outline_document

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
    paragraph = document.add_paragraph('Use the previous release.')
    bookmark = OxmlElement('w:bookmarkStart')
    bookmark.set(qn('w:id'), '1')
    bookmark.set(qn('w:name'), 'recovery')
    heading._p.addprevious(bookmark)
    document.save(path)
    result = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert result.disposition == 'parsed', result.to_dict()
    outline = outline_document(result.input_text, markdown=True)
    assert any(item.target == 'guide.pdf' and item.fragment == 'page-1' for item in outline.links)
    assert any(item.target_kind == 'self' and item.fragment == 'recovery' for item in outline.links)
    bookmark = next(item for item in outline.anchors if item.name == 'recovery')
    assert 'Recovery' in outline.entries[bookmark.entry].title
    assert all(entry.title != 'Section 2' for entry in outline.entries[1:])


def test_powerpoint_shape_and_text_slide_links_keep_original_document_targets(tmp_path):
    from pptx import Presentation
    from pptx.opc.constants import RELATIONSHIP_TYPE
    from pptx.oxml.xmlchemy import OxmlElement
    from pptx.util import Inches

    from daecore.documents.outline import outline_document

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
    result = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert result.disposition == 'parsed', result.to_dict()
    outline = outline_document(result.input_text, markdown=True)
    assert len([item for item in outline.links if item.target_kind == 'self' and item.fragment == 'slide-2']) == 2
    assert any(entry.slug == 'slide-2' for entry in outline.entries)
