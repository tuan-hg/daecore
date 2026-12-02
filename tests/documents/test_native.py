"""The parent's check of a native decoder result: one closed form, and every near miss refused."""
from __future__ import annotations

import copy
import hashlib

import pytest

from daecore.documents import native
from daecore.documents.native import (
    Cell,
    NativeBuilder,
    NativeLimit,
    NativeResultRefused,
    read_native,
)

_DIGEST = hashlib.sha256(b'the captured file').digest()


def _wire() -> dict:
    """A document of every kind of part: a page heading, prose with a link and an anchor, a table with a spanning
    cell, and a note."""
    builder = NativeBuilder('pdf')
    builder.heading('Page 1', 1, {'page': 1}, role='page')
    builder.block('paragraph', ['Read ', ('link', 'the guide', 'guide.pdf#page-2'), ('anchor', 'start'), '.'],
                  {'page': 1})
    builder.table([[Cell(['Region']), Cell(['Total'])], [Cell(['North'], rows=2), Cell(['40'])], [Cell(['55'])]],
                  {'page': 1})
    builder.omit('PDF_annotations', {'page': 1}, extent=1, measure='annotations')
    return builder.finish()


def _read(wire, **kwargs):
    return read_native(wire, format=kwargs.pop('format', 'pdf'), input_digest=_DIGEST, stem='guide', **kwargs)


def test_a_result_in_the_form_becomes_the_document_it_describes():
    result = _read(_wire())
    text = result.document.text
    assert text == 'Page 1\n\nRead the guide.\n\nRegion | Total\nNorth | 40\nNorth | 55'
    assert (result.storage_kind, result.disposition, result.title) == ('text', 'parsed', 'guide')
    assert [(u.kind, u.level, u.generated_role, u.location.page) for u in result.units] == [
        ('heading', 1, 'page', 1), ('paragraph', None, None, 1), ('table', None, None, 1)]
    [link] = result.links
    assert (text[link.span.start:link.span.end], link.target, link.fragment) == ('the guide', 'guide.pdf', 'page-2')
    [anchor] = result.anchors
    assert (anchor.name, anchor.section, text[anchor.offset:]) == ('start', 0, '.\n\nRegion | Total\nNorth | 40\nNorth | 55')
    table = result.units[2]
    assert [(text[c.span.start:c.span.end], c.row, c.column, c.row_span, c.inherited) for c in table.cells] == [
        ('Region', 0, 0, 1, False), ('Total', 0, 1, 1, False), ('North', 1, 0, 2, False), ('40', 1, 1, 1, False),
        ('North', 1, 0, 2, True), ('55', 2, 1, 1, False)]
    [note] = result.notes
    assert (note.kind, note.reason, note.extent, note.measure, note.location.page) == (
        'omission', 'PDF_annotations', 1, 'annotations', 1)
    # A generated page heading is not a title: the file's name is.
    assert [s.title for s in result.outline] == ['Page 1']


def _set(path, value):
    def change(wire):
        target = wire
        for step in path[:-1]:
            target = target[step]
        if value is _DELETE:
            del target[path[-1]]
        else:
            target[path[-1]] = value
    return change


_DELETE = object()


NEAR_MISSES = {
    'an unknown field': _set(['extra'], 1),
    'a missing field': _set(['anchors'], _DELETE),
    'another format': _set(['format'], 'docx'),
    'a carriage return': _set(['text'], 'Page 1\r\n\nRead the guide.'),
    'a NUL': lambda w: w.update(text=w['text'].replace('Read', 'Re\x00d')),
    'half a character': lambda w: w.update(text=w['text'].replace('Read', 'Re\ud800d')),
    'an unknown unit kind': _set(['units', 1, 'kind'], 'figure'),
    'a unit ending past the text': _set(['units', 2, 'end'], 10_000),
    'an empty unit': lambda w: w['units'][1].update(end=w['units'][1]['start']),
    'overlapping units': lambda w: w['units'][2].update(start=w['units'][1]['end'] - 2),
    'text outside every unit': lambda w: w.update(text=w['text'][:6] + 'X\n' + w['text'][8:]),
    'text after the last unit': lambda w: w.update(text=w['text'] + '\n\nstray'),
    'a heading without its level': _set(['units', 0, 'level'], _DELETE),
    'a paragraph with a level': _set(['units', 1, 'level'], 2),
    'a table without its cells': _set(['units', 2, 'cells'], _DELETE),
    'a heading of two lines': lambda w: w.update(text='Page\n1' + w['text'][6:]),
    'an unknown role': _set(['units', 0, 'role'], 'banner'),
    'a level of zero': _set(['units', 0, 'level'], 0),
    'a level past the bound': _set(['units', 0, 'level'], 65),
    'a level written as true': _set(['units', 0, 'level'], True),
    'a location naming nothing': _set(['units', 1, 'location'], {}),
    'an unknown location field': _set(['units', 1, 'location'], {'page': 1, 'path': 'C:/secret'}),
    'a part name out of form': _set(['units', 1, 'location'], {'part': '../word document.xml', 'block': 1}),
    'page zero': _set(['units', 1, 'location', 'page'], 0),
    'a cell outside its table': lambda w: w['units'][2]['cells'][0].update(start=0),
    'overlapping cells': lambda w: w['units'][2]['cells'][1].update(start=w['units'][2]['cells'][0]['start']),
    'a cell spanning no rows': _set(['units', 2, 'cells', 2, 'rows'], 0),
    'a cell spanning past the bound': _set(['units', 2, 'cells', 2, 'columns'], native.SPAN + 1),
    'an inheritance that is not true or false': _set(['units', 2, 'cells', 4, 'inherited'], 1),
    'a copied cell with no authored cell': _set(['units', 2, 'cells', 4, 'column'], 5),
    'a copied cell unlike its authored cell': _set(['units', 2, 'cells', 4, 'column'], 1),
    'a copied cell with other spans': _set(['units', 2, 'cells', 4, 'rows'], 1),
    'a copied cell before its authored cell': lambda w: w['units'][2]['cells'][2].update(inherited=True),
    'a link leaving its unit': lambda w: w['links'][0].update(end=w['units'][2]['start'] + 1),
    'a link before the one before it': lambda w: w['links'].append(dict(w['links'][0], start=0, end=1)),
    'a link with a control character': _set(['links', 0, 'target'], 'guide\x07.pdf'),
    'a link with half a character': _set(['links', 0, 'target'], 'guide\ud800.pdf'),
    'an anchor with half a character': _set(['anchors', 0, 'name'], 'st\udc00art'),
    'a link with no target': _set(['links', 0, 'target'], ''),
    'an anchor without a name': _set(['anchors', 0, 'name'], ''),
    'an anchor past the text': _set(['anchors', 0, 'offset'], 10_000),
    'an unknown note kind': _set(['notes', 0, 'kind'], 'warning'),
    'a note reason out of form': _set(['notes', 0, 'reason'], 'see <script>'),
    'an unknown measure': _set(['notes', 0, 'measure'], 'bytes'),
    'a negative extent': _set(['notes', 0, 'extent'], -1),
    'a list where a field belongs': _set(['units'], {'0': {}}),
}


@pytest.mark.parametrize('miss', NEAR_MISSES, ids=list(NEAR_MISSES))
def test_a_near_miss_of_the_form_is_refused_whole(miss):
    wire = copy.deepcopy(_wire())
    NEAR_MISSES[miss](wire)
    with pytest.raises(NativeResultRefused):
        _read(wire)


@pytest.mark.parametrize(('bound', 'field', 'value'), [
    ('UNITS', 'units', 2), ('LINKS', 'links', 0), ('ANCHORS', 'anchors', 0), ('NOTES', 'notes', 0),
])
def test_a_count_over_its_bound_is_refused(monkeypatch, bound, field, value):
    wire = _wire()
    monkeypatch.setattr(native, bound, value)
    with pytest.raises(NativeResultRefused, match=field):
        _read(wire)


def test_text_over_its_limit_is_refused_by_the_parent_and_stopped_in_the_decoder(monkeypatch):
    wire = _wire()
    monkeypatch.setattr(native, 'TEXT_BYTES', len(wire['text'].encode()) - 1)
    with pytest.raises(NativeResultRefused, match='limit'):
        _read(wire)
    with pytest.raises(NativeLimit):
        NativeBuilder('pdf').block('paragraph', ['x' * len(wire['text'])], {'page': 1})


@pytest.mark.perf
def test_a_long_table_with_spanning_cells_is_built_in_time():
    """Covered cells are found by row, so a long table's cost grows with its size, not with its square."""
    import time

    builder = NativeBuilder('html')
    rows = [[Cell(['Group'], rows=2), Cell([f'{n}'])] if n % 2 == 0 else [Cell([f'{n}'])] for n in range(20_000)]
    started = time.perf_counter()
    builder.table(rows, {'block': 1})
    assert time.perf_counter() - started < 1.0


def test_past_the_note_bound_a_note_adds_to_its_reasons_note_with_no_place(monkeypatch):
    monkeypatch.setattr(native, 'NOTES', native.UNPLACED_NOTES + 2)
    part = 'word/document.xml'
    builder = NativeBuilder('docx')
    for block in range(1, 5):
        builder.omit('Word_hidden_text', {'part': part, 'block': block}, extent=3, measure='characters')
    builder.omit('Word_equations', {'part': part, 'block': 9}, measure='elements')
    # Two notes keep their places; the rest still count, under their reasons, with no place.
    assert builder.finish()['notes'] == [
        {'kind': 'omission', 'reason': 'Word_hidden_text', 'measure': 'characters', 'extent': 3,
         'location': {'part': part, 'block': 1}},
        {'kind': 'omission', 'reason': 'Word_hidden_text', 'measure': 'characters', 'extent': 3,
         'location': {'part': part, 'block': 2}},
        {'kind': 'omission', 'reason': 'Word_hidden_text', 'measure': 'characters', 'extent': 6},
        {'kind': 'omission', 'reason': 'Word_equations', 'measure': 'elements', 'extent': None},
    ]
    # A document with more reasons than notes kept back is over its limit, never cut short.
    monkeypatch.setattr(native, 'UNPLACED_NOTES', 0)
    monkeypatch.setattr(native, 'NOTES', 1)
    builder = NativeBuilder('docx')
    builder.omit('Word_hidden_text', {'part': part, 'block': 1}, extent=3, measure='characters')
    with pytest.raises(NativeLimit, match='note limit'):
        builder.omit('Word_equations', {'part': part, 'block': 9}, measure='elements')


def test_the_decoder_replaces_characters_text_cannot_hold_and_counts_them():
    """Half a character, such as a damaged PDF font map gives, or a NUL becomes U+FFFD, counted in one recovered
    note; a link target or anchor name holding one is dropped, and its words stay."""
    import json

    builder = NativeBuilder('pdf')
    builder.heading('Page 1', 1, {'page': 1}, role='page')
    builder.block('paragraph', ['Da\ud835maged ', ('link', 'li\x00nk', 'guide.pdf'), ' text.'], {'page': 1})
    builder.block('paragraph', ['Kept ', ('link', 'words', 'gu\ud800ide.pdf'), ('anchor', 'na\udc00me'),
                                ('anchor', 'kept')], {'page': 1})
    builder.anchor('be\udc00tween')
    builder.table([[Cell(['Ce\ud800ll'])]], {'page': 1})
    wire = builder.finish()
    # The decoder's reply is written as UTF-8, which half a character would stop.
    json.dumps(wire, ensure_ascii=False).encode('utf-8')

    result = _read(wire)
    assert result.document.text == 'Page 1\n\nDa�maged li�nk text.\n\nKept words\n\nCe�ll'
    assert [link.target for link in result.links] == ['guide.pdf']
    assert [anchor.name for anchor in result.anchors] == ['kept']
    [note] = result.notes
    assert (note.kind, note.reason, note.extent, note.measure) == (
        'recovered', native.REPLACED_CHARACTERS, 3, 'characters')


def _replaced_wire() -> dict:
    """A page with one replaced character and one U+FFFD its author wrote."""
    builder = NativeBuilder('pdf')
    builder.block('paragraph', ['Da\ud800maged, with an authored � too.'], {'page': 1})
    return builder.finish()


REPLACED_MISSES = {
    'more than the text holds': lambda note: note.update(extent=3),
    'none': lambda note: note.update(extent=0),
    'no count': lambda note: note.update(extent=None),
    'an omission': lambda note: note.update(kind='omission'),
    'counted in pages': lambda note: note.update(measure='pages'),
    'with a place': lambda note: note.update(location={'page': 1}),
}


def test_a_replaced_character_count_may_reach_every_replacement_character_the_text_holds():
    wire = _replaced_wire()
    [note] = _read(wire).notes
    assert (note.reason, note.extent) == (native.REPLACED_CHARACTERS, 1)
    # The authored one cannot be told from a replaced one, so it may be counted too.
    wire['notes'][0]['extent'] = 2
    assert [note.extent for note in _read(wire).notes] == [2]


@pytest.mark.parametrize('miss', REPLACED_MISSES, ids=list(REPLACED_MISSES))
def test_a_replaced_character_count_out_of_form_is_refused(miss):
    wire = _replaced_wire()
    REPLACED_MISSES[miss](wire['notes'][0])
    with pytest.raises(NativeResultRefused, match='replaced character count'):
        _read(wire)


def test_a_second_replaced_character_count_is_refused():
    wire = _replaced_wire()
    wire['notes'].append(dict(wire['notes'][0]))
    with pytest.raises(NativeResultRefused, match='replaced character count'):
        _read(wire)


def test_spanning_cells_count_toward_the_decoders_cell_limit(monkeypatch):
    monkeypatch.setattr(native, 'CELLS', 10)
    rows = [[Cell(['Label'], rows=6, columns=2)]] + [[] for _ in range(5)]
    with pytest.raises(NativeLimit, match='cell limit'):
        NativeBuilder('html').table(rows, {'block': 1})


# A reply outside the native form; one that says it read text yet holds none; and one that reports a limit yet
# gives the document.
@pytest.mark.parametrize('answer', ['unformed', 'textless', 'limit_with_document'])
@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
def test_a_decoder_result_outside_the_form_records_an_attempt_and_keeps_the_last_passages(tmp_path, monkeypatch,
                                                                                         answer):
    """The ingestion step reads the refusal as the decoder's fault of the moment, never as the file's content."""
    from tests._helpers import extracted_documents as fixtures
    from tests.indexing.test_file_ingest import _ingest, _workspaces

    root = _workspaces(tmp_path, **{'ws-a': {'guide.html': fixtures.html(tmp_path / 'guide.html').read_bytes()}})['ws-a']
    (root / 'docs' / 'guide.html').write_bytes(b'<html><body><h1>Changed</h1><p>New words.</p></body></html>')
    fixtures.answer_with(monkeypatch, answer)
    result = _ingest(root, 'guide.html')
    assert (result.action, result.cause) == ('attempt', 'decoder_reply')
    assert result.row.stored_fingerprint == result.row.verdict_fingerprint != result.row.attempt_fingerprint


def test_a_generated_page_heading_has_no_place_in_the_passage_map():
    from daecore.chunking.packer import pack_text
    from daecore.retrieval import file_ingest
    from tests._helpers.chunk_geometry import CharacterCounter

    builder = NativeBuilder('pdf')
    builder.heading('Page 1', 1, {'page': 1}, role='page')
    builder.block('paragraph', ['Page 1 of the report lists the totals.'], {'page': 1, 'block': 1})
    result = _read(builder.finish(), format='pdf')
    (packed,) = pack_text(result, counter=CharacterCounter(), max_total_tokens=240, workspace_id='ws',
                          source_path='report.pdf').passages
    placed = [result.document.text[run[2]:run[3]] for run in file_ingest.packed_files.source_map(packed.passage)]
    # The generated heading has no place: the passage's own words are the authored paragraph and the blank line
    # the document sets between units.
    assert [text for text in placed if text.strip()] == ['Page 1 of the report lists the totals.']


def test_a_native_table_split_by_row_repeats_its_first_row_and_marks_each_copied_cell():
    from daecore.chunking.packer import pack_text
    from tests._helpers.chunk_geometry import CharacterCounter

    builder = NativeBuilder('html')
    notes = [f'Row {n} keeps its own note about the release.' for n in range(12)]
    builder.table([[Cell(['Region']), Cell(['Note'])], [Cell(['North'], rows=12), Cell([notes[0]])],
                   *([Cell([note])] for note in notes[1:])], {'block': 1})
    result = _read(builder.finish(), format='html')
    text = result.document.text
    packed = pack_text(result, counter=CharacterCounter(), max_total_tokens=240, workspace_id='ws', source_path='t.html')

    assert len(packed.passages) > 1
    origin = result.units[0].cells[2].span
    rows = []
    for passage in packed.passages:
        # The frame names the file; the table follows it, its first row repeated at the top of each part.
        frame, header, *lines = passage.passage.text.rstrip('\n').split('\n')
        assert (frame, header) == ('guide', 'Region | Note')
        assert all(line.startswith('North | Row ') for line in lines)
        rows.extend(lines)
        # Each written copy of the spanning cell is generated text that names the cell it copies.
        copies = [run for run in passage.passage.runs if run.role == 'inherited cell']
        assert copies and all(run.text == 'North' and run.origin == origin for run in copies)
    assert rows == [f'North | {note}' for note in notes]
    assert text[origin.start:origin.end] == 'North'
