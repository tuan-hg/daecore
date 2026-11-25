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


# A stand-in decoder that answers each request in one way, chosen by name: `crash` ends the process, `hang`
# outlasts the deadline, `memory` reports the memory limit, `reply` answers what the parent refuses,
# `unavailable` cannot load its reader, and any other name decodes for real.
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
            json.dump({'input_sha256': digest, 'text': '', 'extraction': {}, 'disposition': 'limit',
                       'cause': 'memory', 'reason': 'document extraction memory limit exceeded (512 MiB)'}
                      if mode == 'memory' else {'input_sha256': digest, 'disposition': 'parsed'}, result)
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
