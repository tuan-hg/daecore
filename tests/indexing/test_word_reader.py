"""What the Word reader makes of a document's styles, words and structure."""
from __future__ import annotations

import io
from functools import partial

import pytest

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
    from daecore.document_extraction.readers import word

    documents = [_document(400, styles) for styles in (10, 400)]
    few, many = (python_steps(partial(word.read, document), name='word-styles') for document in documents)
    # 390 more styles are read once: 1.05 times the steps here, against 3.3 times with a search per paragraph.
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
