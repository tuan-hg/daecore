"""Small authored documents, including deliberate unsupported content."""
from __future__ import annotations

from pathlib import Path

TEXT = 'Orchid keeps the previous deployment available until the replacement is healthy.'


def _pdf_string(value):
    # A hex string preserves the exact bytes of an address or text operand, including controls.
    return b'<' + value.encode('latin-1').hex().encode() + b'>'


def _stream(data):
    return b'<< /Length %d >>\nstream\n' % len(data) + data + b'\nendstream'


def pdf(path: Path, texts=(TEXT,), *, font='Helvetica', mappings=(), annotations=(), catalog=b'') -> Path:
    """Small, uncompressed PDF with genuine xref offsets and a non-embedded Type 1 font.

    Pages start at object 3. Optional annotations belong to the first page. ToUnicode pairs
    let tests spell characters that a standard font cannot represent in its text operands.
    """
    count = len(texts)
    pages = ' '.join(f'{3 + i} 0 R' for i in range(count)).encode()
    objects = [b'<< /Type /Catalog /Pages 2 0 R ' + catalog + b' >>',
               b'<< /Type /Pages /Count %d /Kids [' % count + pages + b'] >>'] + [b''] * count

    def add(data):
        objects.append(data)
        return b'%d 0 R' % len(objects)

    font_dict = b'<< /Type /Font /Subtype /Type1 /BaseFont /' + font.encode()
    if mappings:
        pairs = b'\n'.join(b'<%02X> <%04X>' % pair for pair in mappings)
        cmap = b'begincmap 1 begincodespacerange <00> <FF> endcodespacerange\n'
        font_dict += b' /ToUnicode ' + add(_stream(cmap + b'%d beginbfchar\n' % len(mappings) + pairs
                                                   + b'\nendbfchar endcmap\n'))
    font_ref = add(font_dict + b' >>')
    refs = b' '.join(add(annotation) for annotation in annotations)
    for i, text in enumerate(texts):
        lines = b' 0 -14 Td '.join(_pdf_string(line) + b' Tj' for line in text.split('\n'))
        content = add(_stream(b'BT /F1 12 Tf 40 700 Td ' + lines + b' ET'))
        objects[2 + i] = (b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 '
                          + font_ref + b' >> >> /Contents ' + content
                          + (b' /Annots [' + refs + b']' if refs and i == 0 else b'') + b' >>')
    data = bytearray(b'%PDF-1.7\n')
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(b'%d 0 obj\n' % index + obj + b'\nendobj\n')
    xref = len(data)
    size = len(objects) + 1
    data.extend(b'xref\n0 %d\n0000000000 65535 f \n' % size)
    for offset in offsets:
        data.extend(b'%010d 00000 n \n' % offset)
    data.extend(b'trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n' % (size, xref))
    path.write_bytes(data)
    return path


def linked_pdf(path: Path, addresses, *, base=None, uri_entry=None) -> Path:
    uri = b''
    if base is not None:
        uri = b'/URI << /Base ' + _pdf_string(base) + b' >>'
    elif uri_entry is not None:
        uri = b'/URI ' + _pdf_string(uri_entry)
    annotations = [b'<< /Type /Annot /Subtype /Link /Rect [0 0 20 20] /A << /S /URI /URI ' +
                   _pdf_string(address) + b' >> >>' for address in addresses]
    return pdf(path, annotations=annotations, catalog=uri)


def damaged_map_pdf(path: Path) -> Path:
    return pdf(path, ('Damaged X glyph in a sentence.',), mappings=((ord('X'), 0xD800),))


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


_OPEN_XML = 'http://schemas.openxmlformats.org/'
_LINK_TYPES = _OPEN_XML + 'officeDocument/2006/relationships/'
_NAMESPACES = ' '.join(f'xmlns:{prefix}="{_OPEN_XML}{name}"' for prefix, name in {
    'w': 'wordprocessingml/2006/main', 'p': 'presentationml/2006/main', 'a': 'drawingml/2006/main',
    'r': 'officeDocument/2006/relationships', 'm': 'officeDocument/2006/math',
    'mc': 'markup-compatibility/2006'}.items())


def _links(links) -> str:
    """The links part of ``(id, type, target)`` links; a target with a colon is an address outside the file."""
    return f'<Relationships xmlns="{_OPEN_XML}package/2006/relationships">' + ''.join(
        f'<Relationship Id="{name}" Type="{_LINK_TYPES}{kind}" Target="{target}"'
        f'{' TargetMode="External"' if ":" in target else ""}/>' for name, kind, target in links) + '</Relationships>'


def _office_file(parts: dict[str, str], types: dict[str, str]) -> bytes:
    """An Office file of these parts, and nothing else its format does not ask for."""
    import io
    import zipfile

    saved = io.BytesIO()
    with zipfile.ZipFile(saved, 'w') as package:
        package.writestr('[Content_Types].xml', f'<Types xmlns="{_OPEN_XML}package/2006/content-types">'
                         '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                         '<Default Extension="xml" ContentType="application/xml"/>' + ''.join(
                             f'<Override PartName="/{name}" ContentType="application/vnd.openxmlformats-officedocument.'
                             f'{type}+xml"/>' for name, type in types.items()) + '</Types>')
        for name, xml in parts.items():
            package.writestr(name, xml)
    return saved.getvalue()


def word_file(body: str, *, styles: str = '', links=()) -> bytes:
    """A Word file that holds this markup, for what python-docx does not write."""
    return _office_file({
        '_rels/.rels': _links([('main', 'officeDocument', 'word/document.xml')]),
        'word/document.xml': f'<w:document {_NAMESPACES}><w:body>{body}</w:body></w:document>',
        'word/_rels/document.xml.rels': _links([('styles', 'styles', 'styles.xml'), *links]),
        'word/styles.xml': f'<w:styles {_NAMESPACES}>{styles}</w:styles>',
    }, {'word/document.xml': 'wordprocessingml.document.main', 'word/styles.xml': 'wordprocessingml.styles'})


def slides_file(*slides: str, notes: str = '', links=()) -> bytes:
    """A PowerPoint file whose slides hold these shapes, each with the same links; ``notes`` are the shapes of the
    first slide's notes page."""
    parts = {'_rels/.rels': _links([('main', 'officeDocument', 'ppt/presentation.xml')])}
    names = [f'slide{number}' for number in range(1, len(slides) + 1)]
    parts['ppt/_rels/presentation.xml.rels'] = _links((name, 'slide', f'slides/{name}.xml') for name in names)
    parts['ppt/presentation.xml'] = f'<p:presentation {_NAMESPACES}><p:sldIdLst>' + ''.join(
        f'<p:sldId id="{number}" r:id="{name}"/>' for number, name in enumerate(names, 256)) + '</p:sldIdLst></p:presentation>'
    types = {'ppt/presentation.xml': 'presentationml.presentation.main'}
    for name, shapes in zip(names, slides, strict=True):
        parts[f'ppt/slides/{name}.xml'] = (
            f'<p:sld {_NAMESPACES}><p:cSld><p:spTree>{shapes}</p:spTree></p:cSld></p:sld>')
        types[f'ppt/slides/{name}.xml'] = 'presentationml.slide'
        noted = [('notes', 'notesSlide', '../notesSlides/notes.xml')] if notes and name == names[0] else []
        parts[f'ppt/slides/_rels/{name}.xml.rels'] = _links([*links, *noted])
    if notes:
        parts['ppt/notesSlides/notes.xml'] = (
            f'<p:notes {_NAMESPACES}><p:cSld><p:spTree>{notes}</p:spTree></p:cSld></p:notes>')
        types['ppt/notesSlides/notes.xml'] = 'presentationml.notesSlide'
    return _office_file(parts, types)


def html(path: Path) -> Path:
    path.write_text(f'<!doctype html><html><head><title>Release policy</title></head><body>'
                    f'<h1>Release policy</h1><p>{TEXT}</p><ul><li>Keep the rollback package.</li></ul>'
                    '<table><tr><th>Stage</th><th>Action</th></tr>'
                    '<tr><td>Recovery</td><td>Restore the previous deployment</td></tr></table>'
                    '<p><a href="guide.pdf#page-1">Read the deployment guide</a>.</p>'
                    '<script>NEVER_INDEX_SCRIPT_CONTENT</script></body></html>', encoding='utf-8')
    return path


def sample(path: Path) -> Path:
    """A document of this path's format that holds TEXT, written with the standard library alone: checks write it inside
    an installation, which has neither python-docx nor python-pptx."""
    if path.suffix == '.docx':
        path.write_bytes(word_file(f'<w:p><w:r><w:t>{TEXT}</w:t></w:r></w:p>'))
    elif path.suffix == '.pptx':
        path.write_bytes(slides_file(f'<p:sp><p:txBody><a:p><a:r><a:t>{TEXT}</a:t></a:r></a:p></p:txBody></p:sp>'))
    else:
        (pdf if path.suffix == '.pdf' else html)(path)
    return path


def decoded(path: Path):
    """A native document as a build reads it: decoded in a decoder process of its own and checked by the parent.

    ``disposition`` and ``reason`` are the decoder's, or ``limit`` and the limit's reason; ``result`` is the checked
    reader result when the decoder read the document, with its ``text`` and the reasons of its omissions.
    """
    import hashlib
    from types import SimpleNamespace

    from daecore.document_extraction import extract_document
    from daecore.document_formats import document_format
    from daecore.documents.native.check import read_native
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
    from daecore.documents.native.builder import NativeBuilder
    from daecore.documents.native.check import read_native
    from daecore.documents.outline import explicit_text_outline

    builder = NativeBuilder(format)
    builder.heading(heading, 1, location)
    builder.block('paragraph', [body], location)
    return explicit_text_outline(read_native(builder.finish(), format=format, input_digest=bytes(32), stem='native'))


def answer_with(monkeypatch, mode: str, *, calls: Path | None = None) -> None:
    """Replace the launched process, keeping the parent's complete transport and cleanup route."""
    from daecore.subprocesses import python_command
    from tests._helpers import decoder_program

    args = [mode] if calls is None else [mode, str(calls)]
    # Isolated imports include the source directory. Select this test script by absolute path.
    peer = Path(__file__).with_name('decoder_peer.py')
    monkeypatch.setattr(decoder_program, 'command', lambda: [
        *python_command(f'import runpy; runpy.run_path({str(peer)!r}, run_name="__main__")'), *args])
