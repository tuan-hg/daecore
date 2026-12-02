"""Small authored documents, including deliberate unsupported content."""
from __future__ import annotations

from pathlib import Path

TEXT = 'Orchid keeps the previous deployment available until the replacement is healthy.'


def pdf(path: Path, texts=(TEXT,)) -> Path:
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    for text in texts:
        page = writer.add_blank_page(width=612, height=792)
        if not text:
            continue
        font = DictionaryObject({NameObject('/Type'): NameObject('/Font'),
                                 NameObject('/Subtype'): NameObject('/Type1'),
                                 NameObject('/BaseFont'): NameObject('/Helvetica')})
        page[NameObject('/Resources')] = DictionaryObject({
            NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
        stream = DecodedStreamObject()
        escaped = text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
        stream.set_data(f'BT /F1 12 Tf 40 700 Td ({escaped}) Tj ET'.encode('ascii'))
        page[NameObject('/Contents')] = writer._add_object(stream)
    writer.write(path)
    return path


def linked_pdf(path: Path, addresses, *, base: str | None = None, uri_entry: str | None = None) -> Path:
    """A one-page PDF of one sentence with a web link annotation to each address, and the document base URL
    ``base`` when given; ``uri_entry`` instead sets the catalog's URI entry to a string, which is no dictionary."""
    from pypdf import PdfWriter
    from pypdf.generic import (
        ArrayObject,
        DictionaryObject,
        NameObject,
        NumberObject,
        TextStringObject,
    )

    pdf(path)
    writer = PdfWriter(clone_from=str(path))
    links = [writer._add_object(DictionaryObject({
        NameObject('/Type'): NameObject('/Annot'), NameObject('/Subtype'): NameObject('/Link'),
        NameObject('/Rect'): ArrayObject([NumberObject(0)] * 4),
        NameObject('/A'): DictionaryObject({NameObject('/S'): NameObject('/URI'),
                                            NameObject('/URI'): TextStringObject(address)})}))
        for address in addresses]
    writer.pages[0][NameObject('/Annots')] = ArrayObject(links)
    if base is not None:
        writer._root_object[NameObject('/URI')] = DictionaryObject({NameObject('/Base'): TextStringObject(base)})
    if uri_entry is not None:
        writer._root_object[NameObject('/URI')] = TextStringObject(uri_entry)
    writer.write(path)
    return path


def damaged_map_pdf(path: Path) -> Path:
    """A PDF whose font map turns the letter X into half a character, as a damaged ToUnicode map does."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    cmap = DecodedStreamObject()
    cmap.set_data(b'begincmap 1 begincodespacerange <00> <FF> endcodespacerange\n'
                  b'1 beginbfchar <58> <D800> endbfchar endcmap\n')
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'),
                             NameObject('/BaseFont'): NameObject('/Helvetica'),
                             NameObject('/ToUnicode'): writer._add_object(cmap)})
    page[NameObject('/Resources')] = DictionaryObject({
        NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(b'BT /F1 12 Tf 40 700 Td (Damaged X glyph in a sentence.) Tj ET')
    page[NameObject('/Contents')] = writer._add_object(stream)
    writer.write(path)
    return path


def docx(path: Path) -> Path:
    from docx import Document

    document = Document()
    document.add_heading('Release policy', level=1)
    document.add_paragraph(TEXT)
    document.add_paragraph('Restart the replacement before switching.', style='List Bullet')
    table = document.add_table(rows=2, cols=2)
    for row, values in zip(table.rows, (('Stage', 'Action'), ('Rollback', 'Restore the previous deployment')), strict=True):
        for cell, text in zip(row.cells, values, strict=True):
            cell.text = text
    document.sections[0].header.paragraphs[0].text = 'Operations handbook'
    document.sections[0].footer.paragraphs[0].text = 'Internal procedures'
    document.save(path)
    return path


def pptx(path: Path) -> Path:
    from pptx import Presentation
    from pptx.util import Inches

    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(8), Inches(2))
    box.text = TEXT
    table = slide.shapes.add_table(2, 2, Inches(1), Inches(3), Inches(6), Inches(1)).table
    table.cell(0, 0).text = 'Stage'
    table.cell(0, 1).text = 'Action'
    table.cell(1, 0).text = 'Recovery'
    table.cell(1, 1).text = 'Use the previous deployment'
    slide.notes_slide.notes_text_frame.text = 'Confirm the replacement is healthy before switching.'
    presentation.save(path)
    return path


def html(path: Path) -> Path:
    path.write_text(f'<!doctype html><html><head><title>Release policy</title></head><body>'
                    f'<h1>Release policy</h1><p>{TEXT}</p><ul><li>Keep the rollback package.</li></ul>'
                    '<table><tr><th>Stage</th><th>Action</th></tr>'
                    '<tr><td>Recovery</td><td>Restore the previous deployment</td></tr></table>'
                    '<p><a href="guide.pdf#page-1">Read the deployment guide</a>.</p>'
                    '<script>NEVER_INDEX_SCRIPT_CONTENT</script></body></html>', encoding='utf-8')
    return path


def decoded(path: Path):
    """A native document as a build reads it: decoded in a decoder process of its own and checked by the parent.

    ``disposition`` and ``reason`` are the decoder's, or ``limit`` and the limit's reason; ``result`` is the checked
    reader result when the decoder read the document, with its ``text`` and the reasons of its omissions.
    """
    import hashlib
    from types import SimpleNamespace

    from daecore.document_extraction import extract_document
    from daecore.document_extraction.providers import document_format
    from daecore.documents.native import read_native
    from daecore.input_budget import DocumentLimitExceeded

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        extracted = extract_document(path, suffix=path.suffix.lower(), sha256=digest)
    except DocumentLimitExceeded as limit:
        return SimpleNamespace(disposition='limit', reason=limit.reason, cause=limit.cause, result=None, text='',
                               omissions=set(), recovered=set())
    result = None if extracted.document is None else read_native(
        extracted.document, format=document_format(path.suffix), input_digest=bytes.fromhex(digest), stem=path.stem)
    notes = result.notes if result is not None else ()
    return SimpleNamespace(disposition=extracted.disposition, reason=extracted.reason, cause=extracted.cause,
                           result=result, text=result.document.text if result is not None else '',
                           omissions={note.reason for note in notes if note.kind == 'omission'},
                           recovered={note.reason for note in notes if note.kind == 'recovered'})


def native_outline(format: str, heading: str, body: str, location: dict):
    """The outline a native document holding one heading and its body is stored with."""
    from daecore.documents.native import NativeBuilder, read_native
    from daecore.documents.outline import explicit_text_outline

    builder = NativeBuilder(format)
    builder.heading(heading, 1, location)
    builder.block('paragraph', [body], location)
    return explicit_text_outline(read_native(builder.finish(), format=format, input_digest=bytes(32), stem='native'))


# A stand-in decoder that answers each request in one way, chosen by name: `crash` ends the process, `hang`
# outlasts the deadline, `memory` reports the memory limit, `reply` answers what the parent refuses,
# `unavailable` cannot load its reader, `unformed` answers a document outside the native form, `textless` says
# it read text and gives a document with none, `limit_with_document` reports a limit yet gives the document,
# and any other name decodes for real.
ANSWERING_DECODER = '''
import json, sys, time
request, mode = sys.argv[1], sys.argv[2]
if mode == 'unavailable':
    sys.modules['lxml'] = sys.modules['lxml.etree'] = None
from daecore.document_extraction import worker
while sys.stdin.buffer.read(1) == b'.':
    path, suffix, digest, output = json.loads(open(request, 'rb').read())
    if len(sys.argv) > 3:
        with open(sys.argv[3], 'a', encoding='utf-8') as calls:
            print(mode, file=calls)
    if mode == 'crash':
        sys.exit(9)
    if mode == 'hang':
        time.sleep(120)
    if mode in ('memory', 'reply'):
        with open(output, 'x', encoding='utf-8') as result:
            json.dump({'input_sha256': digest, 'document': None, 'disposition': 'limit',
                       'cause': 'memory', 'reason': 'document extraction memory limit exceeded (512 MiB)'}
                      if mode == 'memory' else {'input_sha256': digest, 'disposition': 'parsed'}, result)
    elif mode in ('unformed', 'textless', 'limit_with_document'):
        worker.extract(path, suffix, digest, output)
        with open(output, encoding='utf-8') as result:
            payload = json.load(result)
        if mode == 'unformed':
            payload['document']['units'][0]['end'] = 10 ** 9
        elif mode == 'textless':
            payload['document'].update(text='', units=[], links=[], anchors=[], notes=[])
        else:
            payload.update(disposition='limit', reason='document page limit exceeded')
        with open(output, 'w', encoding='utf-8') as result:
            json.dump(payload, result)
    else:
        worker.extract(path, suffix, digest, output)
    sys.stdout.buffer.write(b'.')
    sys.stdout.buffer.flush()
'''


def answer_with(monkeypatch, mode: str, *, calls: Path | None = None) -> None:
    """Start each decoder from here on as the stand-in that answers in ``mode``."""
    from daecore.document_extraction import session
    from daecore.subprocesses import python_command

    args = [mode] if calls is None else [mode, str(calls)]
    monkeypatch.setattr(session, 'python_module_command',
                        lambda _module, request: [*python_command(ANSWERING_DECODER), request, *args])
