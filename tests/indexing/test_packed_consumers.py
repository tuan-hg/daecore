"""Packed passages through their readers: the labeler, inspection, the search label and the citation locator."""
from __future__ import annotations

import json
from contextlib import closing

import pytest

from daecore.chunking.packer import pack_text
from daecore.classifier.inputs import label_inputs
from daecore.cli.commands.retrieval.search import section_label
from daecore.config import load_config
from daecore.documents.identity import document_id
from daecore.documents.locators import locate_citation, mapped_span
from daecore.documents.readers import file_reader
from daecore.memory.evidence_inspection import chunk_row, inspect_corpus_occurrence
from daecore.retrieval import file_ingest
from daecore.storage.index import connections, document_reads
from daecore.storage.index.payloads import hydrate_text_rows
from tests._helpers.chunk_geometry import CharacterCounter
from tests.indexing.test_file_ingest import _ingest, _workspaces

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


def _between(text: str, first: str, last: str) -> str:
    """The document's text from the first words given to the end of the last."""
    start = text.index(first)
    return text[start:text.index(last, start) + len(last)]


_LAST_LONG = 'Sentence 8 of the second paragraph carries its own words.\n'
# Each section's own text in the document, from its heading to the end of its last line: the overlap the long
# section repeats and the fence marks its cut pieces reopen are read once, as the document writes them.
_SECTIONS = {
    'Guide > Small': _between(_GUIDE, '## Small', 'Another short note.\n'),
    'Guide > Long': _between(_GUIDE, '## Long', _LAST_LONG),
    'Guide > Code': _between(_GUIDE, '## Code', '\n```\n'),
}


def _read(index_path):
    """The file's passages in their file's order, and its stored outline."""
    with closing(connections.open_db(index_path)) as conn:
        rows = hydrate_text_rows(conn, conn.execute(
            "SELECT id, content_ref, header_length, section_path, section_occurrence, position, source_map, "
            "classifier_input_digest FROM chunks WHERE source_path = 'docs/guide.md' ORDER BY position").fetchall())
        stored, _text = document_reads.read_document_whole(conn, document_id('ws-a', 'docs/guide.md'))
    return rows, stored.outline()


@pytest.fixture
def packed(tmp_path):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _GUIDE.encode()}})['ws-a']
    index_path = load_config(repo_root=root).index_path
    return index_path, *_read(index_path)


def test_the_labeler_rebuilds_and_labels_each_section_instance(packed, tmp_path, monkeypatch):
    from daecore.memory.store import MemoryStore
    from tests._helpers.classification import FakeClassifier, label_owed, use_classifier
    from tests._helpers.memory_store import store_config

    index_path, rows, _outline = packed
    # A section of several passages is one input: its own text in the document, not its passages joined.
    assert any(len([row for row in rows if row['section_path'] == path]) > 1 for path in _SECTIONS)
    texts = set(_SECTIONS.values())
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    store = MemoryStore(store_config(tmp_path / 'labels'), encryption_key=b'L' * 32)
    try:
        # Each section's input is rebuilt from the index by its fingerprint; none is left unreadable.
        assert label_owed(store, classifier=classifier, index_path=index_path) == len(texts)
    finally:
        store.close()
    assert set(classifier.calls) == texts


def test_the_labeler_reads_a_records_files_passages_one_at_a_time(tmp_path, monkeypatch):
    from daecore.memory.store import MemoryStore
    from tests._helpers.classification import FakeClassifier, label_owed, use_classifier
    from tests._helpers.memory_store import store_config

    rows = 'name,value\n' + ''.join(f'row{n},{"value words " * 40}\n' for n in range(40))
    root = _workspaces(tmp_path, **{'ws-a': {'rows.csv': rows.encode()}})['ws-a']
    index_path = load_config(repo_root=root).index_path
    with closing(connections.open_db(index_path)) as conn:
        passages = hydrate_text_rows(conn, conn.execute(
            "SELECT content_ref FROM chunks WHERE source_path = 'docs/rows.csv'").fetchall())
    assert len(passages) > 1
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    store = MemoryStore(store_config(tmp_path / 'labels'), encryption_key=b'L' * 32)
    try:
        assert label_owed(store, classifier=classifier, index_path=index_path) == len(passages)
    finally:
        store.close()
    assert set(classifier.calls) == {passage['content'] for passage in passages}


def test_inspection_gives_each_packed_passage_its_neighbours_and_section(packed):
    index_path, rows, _outline = packed
    with closing(connections.open_db(index_path)) as conn:
        for row in rows:
            inspected = inspect_corpus_occurrence(conn, chunk_row(conn, row['id']), store=None, contract=None,
                                                  classifier_installed=False)
            context = inspected['context']
            assert context['section_path'] == row['section_path'] and context['siblings']
            # A section of several passages is read from the document, whole when it is short; a section of one
            # passage is that passage, shown already.
            section = _SECTIONS[row['section_path']]
            if sum(other['section_path'] == row['section_path'] for other in rows) == 1:
                assert 'section' not in context
            elif len(section) <= 1200:
                assert context['section'] == {'content': section}
            else:
                assert section.startswith(context['section']['content'])
                assert context['section']['original_chars'] == len(section)
    # Each kind is met: a section of one passage, one shown whole and one shortened.
    assert sum(row['section_path'] == 'Guide > Small' for row in rows) == 1
    assert {len(_SECTIONS['Guide > Long']) <= 1200, len(_SECTIONS['Guide > Code']) <= 1200} == {True, False}


def test_a_sections_label_input_is_the_same_however_it_is_cut():
    result = file_reader('docs/guide.md', declared=True).read(_GUIDE.encode(), 'docs/guide.md', {})
    inputs = []
    for limit in (200, 400):
        packed = pack_text(result, counter=CharacterCounter(), max_total_tokens=limit, workspace_id='ws-a',
                           source_path='docs/guide.md')
        rows = [{'section_path': ' > '.join(passage.section_path) or None,
                 'section_occurrence': passage.section_occurrence, 'content': passage.passage.text,
                 'source_map': file_ingest.packed_files.source_map(passage.passage)} for passage in packed.passages]
        texts = [text for _members, text in label_inputs(rows, records=False, document_text=result.document.text)]
        inputs.append((len(rows), sorted(texts)))
    (cuts_small, small), (cuts_large, large) = inputs
    # The two limits cut the sections into different passages, yet every section reads the same.
    assert cuts_small != cuts_large
    assert small == large == sorted(_SECTIONS.values())


def test_a_files_own_indentation_stays_in_its_label_input_however_it_is_cut():
    text = ' ' * 100 + 'alpha.\n'
    result = file_reader('docs/notes.txt', declared=True).read(text.encode(), 'docs/notes.txt', {})
    inputs = []
    for limit in (120, 32):
        packed = pack_text(result, counter=CharacterCounter(), max_total_tokens=limit, workspace_id='ws-a',
                           source_path='docs/notes.txt')
        rows = [{'section_path': ' > '.join(passage.section_path) or None,
                 'section_occurrence': passage.section_occurrence, 'content': passage.passage.text,
                 'source_map': file_ingest.packed_files.source_map(passage.passage)} for passage in packed.passages]
        inputs.append((len(rows), [text for _members, text in label_inputs(rows, records=False,
                                                                            document_text=result.document.text)]))
    (cuts_large, large), (cuts_small, small) = inputs
    assert cuts_small > cuts_large
    assert small == large and large[0].startswith(' ' * 100)


def test_a_damaged_passage_map_leaves_only_its_section_unlabeled_and_unshown(packed, tmp_path, monkeypatch):
    from daecore.classifier.inputs import section_input
    from daecore.memory.store import MemoryStore
    from tests._helpers.classification import FakeClassifier, label_owed, use_classifier
    from tests._helpers.memory_store import store_config

    index_path, rows, _outline = packed
    damaged = next(row for row in rows if row['section_path'] == 'Guide > Long')
    for runs in ([[0, 3, 0.5, 3]], [[]], [None], [[0, 3, 0, 3, 'kind']]):
        with pytest.raises(ValueError, match='source map'):
            section_input(_GUIDE, [runs])
    with closing(connections.open_db(index_path)) as conn:
        conn.execute('UPDATE chunks SET source_map = ? WHERE id = ?', ('[[0,3,0.5,3]]', damaged['id']))
        conn.commit()
        context = inspect_corpus_occurrence(conn, chunk_row(conn, damaged['id']), store=None, contract=None,
                                            classifier_installed=False)['context']
    assert context['siblings'] and 'section' not in context
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    store = MemoryStore(store_config(tmp_path / 'labels'), encryption_key=b'L' * 32)
    try:
        # The damaged section waits; its healthy siblings in the same file are labeled.
        healthy = {text for path, text in _SECTIONS.items() if path != 'Guide > Long'}
        assert label_owed(store, classifier=classifier, index_path=index_path) == len(healthy)
    finally:
        store.close()
    assert set(classifier.calls) == healthy


def test_a_heading_written_with_the_path_mark_stays_a_section_of_its_own(tmp_path, monkeypatch):
    from daecore.memory.store import MemoryStore
    from tests._helpers.classification import FakeClassifier, label_owed, use_classifier
    from tests._helpers.memory_store import store_config

    # A heading ``B`` under ``A`` whose words do not fit one passage with it; then a heading titled ``A > B`` is
    # written above it.
    nested = f'## A\n\n### B\n\n{_LONG}\n\n{_LONG.replace("long", "second")}\n'
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': f'# Guide\n\nWhy.\n\n{nested}'.encode()}})['ws-a']
    index_path = load_config(repo_root=root).index_path

    def stored():
        with closing(connections.open_db(index_path)) as conn:
            return conn.execute("SELECT id, section_occurrence, classifier_input_digest FROM chunks WHERE source_path "
                                "= 'docs/guide.md' AND section_path = 'Guide > A > B' ORDER BY position").fetchall()

    before = stored()
    text = f'# Guide\n\nWhy.\n\n## A > B\n\nThe first section.\n\n{nested}'
    (root / 'docs' / 'guide.md').write_bytes(text.encode())
    assert _ingest(root, 'guide.md').action == 'indexed'
    rows = stored()
    # Both store one written path; they are numbered apart, and each is labeled on its own words. The nested
    # section's passages are kept and take its new number.
    assert len(before) > 1 and [row[1] for row in rows] == [0] + [1] * len(before)
    assert [row[0] for row in rows[1:]] == [row[0] for row in before] and len({row[2] for row in rows}) == 2
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    store = MemoryStore(store_config(tmp_path / 'labels'), encryption_key=b'L' * 32)
    try:
        assert label_owed(store, classifier=classifier, index_path=index_path) == 3
    finally:
        store.close()
    assert set(classifier.calls) == {
        '# Guide\n\nWhy.\n', '## A > B\n\nThe first section.\n', _between(text, '### B', _LAST_LONG)}


def test_search_shows_a_packed_passage_by_its_heading_titles(packed):
    _index_path, rows, _outline = packed
    # The title has no text of its own, so it makes no passage: each section's label names it.
    assert {section_label(row['section_path']) for row in rows} == {
        'Guide > Small', 'Guide > Long', 'Guide > Code'}


def test_every_packed_passage_is_placed_by_its_source_map_and_binds_a_quote_of_its_own(packed):
    _index_path, rows, outline = packed
    encoded = outline.text.encode('utf-8')
    for row in rows:
        start, end = mapped_span(outline, row['source_map'])
        # Placed under the heading of the passage's own section, as a section or the subtree it holds.
        locator = locate_citation(outline, scope='ws-a', path='docs/guide.md', passage=(start, end))
        assert locator.heading.path == tuple(row['section_path'].split(' > '))
        # The words of its last literal run are the document's own at that place, and quoting them binds there.
        last = [run for run in json.loads(row['source_map']) if len(run) == 4][-1]
        words = row['content'][last[0]:last[1]].strip()
        assert words and words in encoded[start:end].decode('utf-8')
        quoted = locate_citation(outline, scope='ws-a', path='docs/guide.md', passage=(start, end), quote=words)
        assert start <= quoted.span[0] < quoted.span[1] <= end
    # A cut fence reopens with marks the document does not hold there; the map still places every piece.
    cut = [row for row in rows if row['content'][row['header_length']:] not in outline.text]
    assert len(cut) == 3 and all(row['content'][row['header_length']:].startswith('```python\nline_') for row in cut)


def test_an_inserted_section_takes_its_place_and_moves_the_passages_after_it(packed, tmp_path):
    index_path, before, _outline = packed
    root = tmp_path / 'ws-a'
    edited = _GUIDE.replace('## Long\n\n', '## Inserted\n\nA new section before the long one.\n\n## Long\n\n')
    (root / 'docs' / 'guide.md').write_bytes(edited.encode())
    assert _ingest(root, 'guide.md').action == 'indexed'

    after, outline = _read(index_path)
    # The new passage stands between the sections around it, and every passage after it moved down one place.
    assert [row['position'] for row in after] == list(range(len(after)))
    inserted = next(row for row in after if row['section_path'] == 'Guide > Inserted')
    kept = {row['id']: row for row in after}
    assert [row['id'] for row in after if row['id'] != inserted['id']] == [row['id'] for row in before]
    long = next(row for row in after if row['section_path'] == 'Guide > Long')
    assert long['position'] == inserted['position'] + 1
    # A kept passage's map now names where its words lie in the edited text.
    for row in before:
        start, end = mapped_span(outline, kept[row['id']]['source_map'])
        assert edited.encode('utf-8')[start:end].decode('utf-8').strip() in row['content']
    # Its neighbours are its file's: the inserted passage is beside the passages around it. Search's copy of each
    # place moved with it.
    with closing(connections.open_db(index_path)) as conn:
        context = inspect_corpus_occurrence(conn, chunk_row(conn, long['id']), store=None, contract=None,
                                            classifier_installed=False)['context']
        copies = {row[0]: row[1] for row in conn.execute('SELECT chunk_id, position FROM chunk_search_atoms')}
    assert inserted['id'] in [sibling['id'] for sibling in context['siblings']]
    assert {row['id']: copies[row['id']] for row in after} == {row['id']: row['position'] for row in after}
