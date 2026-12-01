"""Packed passages are their own parents: the readers of parent rows still serve them, section by section."""
from __future__ import annotations

from contextlib import closing

import pytest

from daecore.cli.commands.retrieval.search import section_label
from daecore.config import load_config
from daecore.documents.identity import document_id
from daecore.documents.locators import locate_citation, passage_span
from daecore.memory.evidence_inspection import chunk_row, inspect_corpus_occurrence
from daecore.storage.index import connections, document_reads
from daecore.storage.index.payloads import hydrate_text_rows
from tests.indexing.test_file_ingest import _workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')

_LONG = ' '.join(f'Sentence {n} of the long paragraph carries its own words.' for n in range(9))
_CODE = '\n'.join(f'line_{n:03d} = compute({n})  # step {n}' for n in range(70))
# A subtree that fits whole, a short paragraph repeated as overlap, and a fence cut with its marks reopened.
_GUIDE = (
    '# Guide\n\n'
    '## Small\n\nIntro words.\n\n### Part A\n\nOne short note.\n\n### Part B\n\nAnother short note.\n\n'
    f'## Long\n\n{_LONG}\n\nA short line.\n\n{_LONG.replace("long", "second")}\n\n'
    f'## Code\n\n```python\n{_CODE}\n```\n'
)


@pytest.fixture
def packed(tmp_path):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _GUIDE.encode()}})['ws-a']
    index_path = load_config(repo_root=root).index_path
    with closing(connections.open_db(index_path)) as conn:
        rows = hydrate_text_rows(conn, conn.execute(
            "SELECT id, content_ref, header_length, section_path, classifier_input_digest FROM chunks "
            "WHERE source_path = 'docs/guide.md' ORDER BY rowid").fetchall())
        stored, _text = document_reads.read_document_whole(conn, document_id('ws-a', 'docs/guide.md'))
    return index_path, rows, stored.outline()


def test_the_labeler_rebuilds_and_labels_each_packed_passage(packed, tmp_path, monkeypatch):
    from daecore.memory.store import MemoryStore
    from tests._helpers.classification import FakeClassifier, label_owed, use_classifier
    from tests._helpers.memory_store import store_config

    index_path, rows, _outline = packed
    texts = {row['content'] for row in rows}
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    store = MemoryStore(store_config(tmp_path / 'labels'), encryption_key=b'L' * 32)
    try:
        # Each passage's input is rebuilt from the index by its fingerprint; none is left unreadable.
        assert label_owed(store, classifier=classifier, index_path=index_path) == len(texts)
    finally:
        store.close()
    assert set(classifier.calls) == texts


def test_inspection_gives_each_packed_passage_its_neighbours_and_section(packed):
    index_path, rows, _outline = packed
    with closing(connections.open_db(index_path)) as conn:
        for row in rows:
            inspected = inspect_corpus_occurrence(conn, chunk_row(conn, row['id']), store=None, contract=None,
                                                  classifier_installed=False)
            context = inspected['context']
            assert context['section_path'] == row['section_path'] and context['siblings']
            assert (inspected['occurrence']['passage_ordinal'], inspected['occurrence']['passage_count']) == (0, 1)


def test_search_shows_a_packed_passage_by_its_heading_titles(packed):
    _index_path, rows, _outline = packed
    # The title has no text of its own, so it makes no passage: each section's label names it.
    assert {section_label(row['section_path'], verbose=True, dot='·') for row in rows} == {
        'Guide > Small', 'Guide > Long', 'Guide > Code'}


def test_a_packed_passage_whose_words_are_the_documents_own_is_placed_by_them(packed):
    _index_path, rows, outline = packed
    bodies = [row['content'][row['header_length']:] for row in rows]
    literal = [(row, body) for row, body in zip(rows, bodies, strict=True) if body in outline.text]
    # The whole subtree and the passage that repeats a short paragraph are placed by their words.
    assert any('### Part B' in body for _row, body in literal)
    assert any(body.startswith('A short line.') for _row, body in literal)
    for row, body in literal:
        start, end = passage_span(outline, body)
        assert outline.text.encode('utf-8')[start:end].decode('utf-8').strip() == body.strip()
        # Placed under the heading of the passage's own section.
        locator = locate_citation(outline, scope='ws-a', path='docs/guide.md', near=body)
        assert locator.heading.path == tuple(row['section_path'].split(' > '))
    # A cut fence closes and reopens with marks the document does not hold there, so its words are not found
    # until passages keep their source ranges. Each piece still shows its fence, so it reads as code.
    cut = [body for body in bodies if body not in outline.text]
    assert len(cut) == 3 and all(body.startswith('```python\nline_') for body in cut)
    assert all(passage_span(outline, body) is None for body in cut)
