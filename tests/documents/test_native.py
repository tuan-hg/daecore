"""The parent's check of a native decoder result: one closed form, and every near miss refused."""
from __future__ import annotations

import copy
import hashlib

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from daecore.documents.native import builder as native_builder
from daecore.documents.native import form
from daecore.documents.native.builder import NativeBuilder, NativeLimit
from daecore.documents.native.check import NativeResultRefused, read_native
from daecore.documents.native.pieces import Cell
from tests._helpers.python_steps import python_steps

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
    'a table with a generated role': _set(['units', 2, 'role'], 'links'),
    'a role written as a list': _set(['units', 0, 'role'], ['page']),
    'a role written as null': _set(['units', 0, 'role'], None),
    'a role written as an object': _set(['units', 0, 'role'], {'page': 1}),
    'a heading with a line role': _set(['units', 0, 'role'], 'links'),
    'a paragraph with a heading role': _set(['units', 1, 'role'], 'page'),
    'a level of zero': _set(['units', 0, 'level'], 0),
    'a level past the bound': _set(['units', 0, 'level'], 65),
    'a level written as true': _set(['units', 0, 'level'], True),
    'a location naming nothing': _set(['units', 1, 'location'], {}),
    'an unknown location field': _set(['units', 1, 'location'], {'page': 1, 'path': 'C:/secret'}),
    'a part name out of form': _set(['units', 1, 'location'], {'part': '../word document.xml', 'block': 1}),
    'a part name from the root': _set(['units', 1, 'location'], {'part': '/word/document.xml', 'block': 1}),
    'a part name with a backslash': _set(['units', 1, 'location'], {'part': 'word\\doc.xml', 'block': 1}),
    'a part name with a control character': _set(['units', 1, 'location'], {'part': 'word/a\nb.xml', 'block': 1}),
    'a part name past the bound': _set(['units', 1, 'location'], {'part': 'w' * 257, 'block': 1}),
    'a part name with a C1 control': _set(['units', 1, 'location'], {'part': 'word/a\x85b.xml', 'block': 1}),
    'a link with a C1 control': _set(['links', 0, 'target'], 'gu\x85ide.pdf'),
    'a link naming a C1 control once decoded': _set(['links', 0, 'target'], 'guide%C2%85.pdf'),
    'page zero': _set(['units', 1, 'location', 'page'], 0),
    'a cell outside its table': lambda w: w['units'][2]['cells'][0].update(start=0),
    'overlapping cells': lambda w: w['units'][2]['cells'][1].update(start=w['units'][2]['cells'][0]['start']),
    'a cell spanning no rows': _set(['units', 2, 'cells', 2, 'rows'], 0),
    'a cell spanning past the bound': _set(['units', 2, 'cells', 2, 'columns'], form.SPAN + 1),
    'an inheritance that is not true or false': _set(['units', 2, 'cells', 4, 'inherited'], 1),
    'a copied cell with no authored cell': _set(['units', 2, 'cells', 4, 'column'], 5),
    'a copied cell unlike its authored cell': _set(['units', 2, 'cells', 4, 'column'], 1),
    'a copied cell with other spans': _set(['units', 2, 'cells', 4, 'rows'], 1),
    'a copied cell before its authored cell': lambda w: w['units'][2]['cells'][2].update(inherited=True),
    'a link leaving its unit': lambda w: w['links'][0].update(end=w['units'][2]['start'] + 1),
    'a link before the one before it': lambda w: w['links'].append(dict(w['links'][0], start=0, end=1)),
    'a link overlapping the one before it': lambda w: w['links'].append(
        dict(w['links'][0], start=w['links'][0]['start'] + 1)),
    'a link with a control character': _set(['links', 0, 'target'], 'guide\x07.pdf'),
    'a link with half a character': _set(['links', 0, 'target'], 'guide\ud800.pdf'),
    'a link with a tab': _set(['links', 0, 'target'], 'gu\tide.pdf'),
    'a link with a line break': _set(['links', 0, 'target'], 'gu\nide.pdf'),
    'a link naming a NUL once decoded': _set(['links', 0, 'target'], 'guide%00.pdf'),
    'a link fragment naming a line break once decoded': _set(['links', 0, 'target'], 'guide.pdf#a%0Ab'),
    'an anchor with a line break': _set(['anchors', 0, 'name'], 'st\nart'),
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


def _fields(value, path=()):
    """Every field of a decoder reply, at any depth, as the path of keys and indexes that reaches it."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield (*path, key)
            yield from _fields(item, (*path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield (*path, index)
            yield from _fields(item, (*path, index))


# The substitutions that give a field another value of its own form: a copied cell, and a note with no extent.
_STILL_IN_FORM = (('inherited', True), ('extent', None))


def _wrong_types():
    builder = NativeBuilder('pdf')
    builder.heading('Page 1', 1, {'page': 1}, role='page')
    builder.block('paragraph', ['Read ', ('link', 'the guide', 'guide.pdf'), ('anchor', 'start'), '.'], {'page': 1})
    builder.table([[Cell(['Region']), Cell(['Total'])], [Cell(['North'], rows=2), Cell(['40'])], [Cell(['55'])]],
                  {'page': 1})
    builder.omit('PDF_annotations', {'page': 1}, extent=1, measure='annotations')
    wire = builder.finish()
    for field in _fields(wire):
        for value in (None, ['x'], {'x': 1}, True, 1.5):
            yield field, value, wire


@pytest.mark.parametrize(('field', 'value', 'wire'), list(_wrong_types()),
                         ids=[f'{"/".join(map(str, field))}={type(value).__name__}' for field, value, _ in _wrong_types()])
def test_a_field_of_the_wrong_type_is_refused_as_out_of_form(field, value, wire):
    broken = copy.deepcopy(wire)
    holder = broken
    for key in field[:-1]:
        holder = holder[key]
    holder[field[-1]] = value
    if any(field[-1] == name and value is allowed for name, allowed in _STILL_IN_FORM):
        _read(broken)
    else:
        # Refused as a reply out of form; never another error, which would lose the reply's retry.
        with pytest.raises(NativeResultRefused):
            _read(broken)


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
    monkeypatch.setattr(form, bound, value)
    with pytest.raises(NativeResultRefused, match=field):
        _read(wire)


def test_text_over_its_limit_is_refused_by_the_parent_and_stopped_in_the_decoder(monkeypatch):
    wire = _wire()
    monkeypatch.setattr(form, 'TEXT_BYTES', len(wire['text'].encode()) - 1)
    with pytest.raises(NativeResultRefused, match='limit'):
        _read(wire)
    with pytest.raises(NativeLimit):
        NativeBuilder('pdf').block('paragraph', ['x' * len(wire['text'])], {'page': 1})


_CELLS = st.builds(lambda text, rows, columns: Cell([text], rows, columns), st.sampled_from(['', ' ', 'a', 'b c']),
                   st.integers(0, 4), st.integers(0, 3))


@given(st.lists(st.lists(_CELLS, max_size=4), max_size=5))
@example([[Cell([''], rows=2), Cell([''])], [Cell(['Words'])]])
def test_every_table_the_decoder_builds_passes_the_parents_check(rows):
    """A row with no text is left out, so a cell it starts is written first in a later row and copies nothing."""
    builder = NativeBuilder('html')
    built = builder.table(rows, {'block': 1})
    result = _read(builder.finish(), format='html')
    authored = [cell.pieces[0] for row in rows for cell in row if cell.pieces[0].strip()]
    assert built == (result.disposition == 'parsed') == bool(authored)
    text = result.document.text
    written = [text[cell.span.start:cell.span.end] for unit in result.units for cell in unit.cells if not cell.inherited]
    assert [words for words in written if words] == authored


def _table_steps(count: int) -> int:
    """The Python steps of building a ``count``-row table in which every other row starts a two-row cell."""
    builder = NativeBuilder('html')
    rows = [[Cell(['Group'], rows=2), Cell([f'{n}'])] if n % 2 == 0 else [Cell([f'{n}'])] for n in range(count)]
    return python_steps(lambda: builder.table(rows, {'block': 1}), name='table-work')


def test_a_long_table_with_spanning_cells_takes_linear_work():
    """Covered cells are found by row, so a long table's work grows with its size, not with its square."""
    # Four times the rows takes four times the Python steps (4.0 here). Counting, not timing, keeps a busy machine
    # from changing the answer: finding each row's covered cells among all placed cells took 14.9 times the steps.
    _table_steps(10)
    small, large = _table_steps(2_000), _table_steps(8_000)
    assert large / small < 5


def test_past_the_note_bound_a_note_adds_to_its_reasons_note_with_no_place(monkeypatch):
    monkeypatch.setattr(form, 'NOTES', native_builder.UNPLACED_NOTES + 2)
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
    monkeypatch.setattr(native_builder, 'UNPLACED_NOTES', 0)
    monkeypatch.setattr(form, 'NOTES', 1)
    builder = NativeBuilder('docx')
    builder.omit('Word_hidden_text', {'part': part, 'block': 1}, extent=3, measure='characters')
    with pytest.raises(NativeLimit, match='note limit'):
        builder.omit('Word_equations', {'part': part, 'block': 9}, measure='elements')


def test_a_link_target_or_anchor_name_holding_a_control_character_is_dropped_and_its_words_stay():
    builder = NativeBuilder('pdf')
    builder.heading('Page 1', 1, {'page': 1}, role='page')
    builder.block('paragraph', [
        ('link', 'tab', 'gu\tide.pdf'), ' ', ('link', 'break', 'gu\nide.pdf'), ' ',
        ('link', 'nul', 'guide%00.pdf'), ' ', ('link', 'fragment', 'guide.pdf#a%0Ab'), ' ',
        ('link', 'mail', 'mailto:team@example.com?body=one%0Atwo'), ' ', ('link', 'kept', 'guide.pdf#a%20b'),
        ('anchor', 'ta\tb'), ('anchor', 'line\nbreak'), ('anchor', 'kept')], {'page': 1})
    result = _read(builder.finish())
    assert result.document.text == 'Page 1\n\ntab break nul fragment mail kept'
    # An address keeps its encoded query, which names no file; a path or fragment naming a control character, once
    # decoded, is dropped like one written out.
    assert [(link.target, link.fragment) for link in result.links] == [
        ('mailto:team@example.com?body=one%0Atwo', None), ('guide.pdf', 'a b')]
    assert [anchor.name for anchor in result.anchors] == ['kept']


def test_a_word_written_with_soft_hyphens_is_stored_whole():
    """The search index would split a word at each soft hyphen, though a reader sees it whole."""
    builder = NativeBuilder('html')
    builder.heading('Char\u00adac\u00adter', 1, {'block': 1})
    builder.block('paragraph', ['co\u00ad', ('link', 'op\u00ader\u00adate', 'a\u00adb.html'), ('anchor', 'na\u00adme'), '.'],
                  {'block': 2})
    builder.table([[Cell(['one\u00adtwo'])]], {'block': 3})
    assert not builder.block('paragraph', ['\u00ad ', '\u00ad'], {'block': 4})
    result = _read(builder.finish(), format='html')
    assert result.document.text == 'Character\n\ncooperate.\n\nonetwo'
    # An address and a name are matched as written, so they keep theirs.
    assert [(link.target, link.span.end - link.span.start) for link in result.links] == [('a\u00adb.html', len('operate'))]
    assert [anchor.name for anchor in result.anchors] == ['na\u00adme']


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
        'recovered', form.REPLACED_CHARACTERS, 3, 'characters')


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
    assert (note.reason, note.extent) == (form.REPLACED_CHARACTERS, 1)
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
    monkeypatch.setattr(form, 'CELLS', 10)
    rows = [[Cell(['Label'], rows=6, columns=2)]] + [[] for _ in range(5)]
    with pytest.raises(NativeLimit, match='cell limit'):
        NativeBuilder('html').table(rows, {'block': 1})


# A reply outside the native form; one that says it read text yet holds none; and one that reports a limit yet
# gives the document.
@pytest.mark.parametrize('answer', ['unformed', 'textless', 'limit_with_document', 'oversized', 'truncated_body'])
@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
@pytest.mark.usefixtures('held_decoder')
def test_a_decoder_result_outside_the_form_records_an_attempt_and_keeps_the_last_passages(tmp_path, monkeypatch,
                                                                                         answer):
    """The ingestion step reads the refusal as the decoder's fault of the moment, never as the file's content."""
    from daecore.retrieval.file_ingest import FileRun
    from tests._helpers import extracted_documents as fixtures
    from tests.indexing.test_file_ingest import _ingest, _workspaces

    root = _workspaces(tmp_path, **{'ws-a': {'guide.html': fixtures.html(tmp_path / 'guide.html').read_bytes()}})['ws-a']
    (root / 'docs' / 'guide.html').write_bytes(b'<html><body><h1>Changed</h1><p>New words.</p></body></html>')
    # Hold the surrounding session open across both reads. A refused frame or native result retires its stream.
    with FileRun('ws-a') as run:
        fixtures.answer_with(monkeypatch, answer)
        result = _ingest(root, 'guide.html', run=run)
        assert (result.action, result.cause) == ('attempt', 'decoder_reply')
        assert result.row.stored_fingerprint == result.row.verdict_fingerprint != result.row.attempt_fingerprint
        fixtures.answer_with(monkeypatch, 'ok')
        assert _ingest(root, 'guide.html', run=run).action == 'indexed'


@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
@pytest.mark.usefixtures('held_decoder')
def test_a_valid_reply_reporting_the_result_limit_leaves_the_changed_file_out(tmp_path, monkeypatch):
    from tests._helpers import extracted_documents as fixtures
    from tests.indexing.test_file_ingest import _ingest, _stored, _workspaces

    raw = fixtures.html(tmp_path / 'guide.html').read_bytes()
    root = _workspaces(tmp_path, **{'ws-a': {'guide.html': raw}})['ws-a']
    assert _stored(root, 'guide.html')['chunks']
    (root / 'docs' / 'guide.html').write_bytes(raw + b'<!-- changed -->')
    fixtures.answer_with(monkeypatch, 'result_limit')
    result = _ingest(root, 'guide.html')
    assert (result.action, result.cause) == ('left_out', 'file_limit')
    assert 'result byte limit' in result.row.detail
    assert _stored(root, 'guide.html')['chunks'] == []


_PARAGRAPH = 'Page 1 of the report lists the totals.'


def _packed_page(targets, *, limit):
    """A PDF page of one paragraph and the line listing its links, packed into passages of ``limit`` characters,
    each with its stored source map and its place in the page's outline."""
    import json

    from daecore.chunking.packer import pack_text
    from daecore.documents.locators import mapped_place
    from daecore.documents.outline import explicit_text_outline
    from daecore.retrieval import file_ingest
    from tests._helpers.chunk_geometry import CharacterCounter

    builder = NativeBuilder('pdf')
    builder.heading('Page 1', 1, {'page': 1}, role='page')
    builder.block('paragraph', [_PARAGRAPH], {'page': 1, 'block': 1})
    pieces: list = ['Links: ']
    for index, target in enumerate(targets):
        if index:
            pieces.append(' · ')
        pieces.append(('link', target, target))
    builder.block('paragraph', pieces, {'page': 1}, role='links')
    result = _read(builder.finish())
    outline = explicit_text_outline(result)
    packed = pack_text(result, counter=CharacterCounter(), max_total_tokens=limit, workspace_id='ws',
                       source_path='report.pdf').passages
    maps = [file_ingest.packed_files.source_map(item.passage) for item in packed]
    return result, outline, [(item, stored, mapped_place(outline, json.dumps(stored))) for item, stored in
                             zip(packed, maps, strict=True)]


def _link_bytes(result):
    """Each link's written range in the document, in UTF-8 bytes, as the index stores it."""
    text = result.document.text
    return [(len(text[:link.span.start].encode()), len(text[:link.span.end].encode())) for link in result.links]


def _page_text(result, passages):
    """The page's own text, from its passages' stored maps."""
    from daecore.documents.source_maps import section_text

    return section_text(result.document.text, [stored for _item, stored, _place in passages])


def test_a_line_the_decoder_wrote_places_its_passage_but_is_never_quoted():
    from daecore.documents.locators import LocatorError, locate_citation

    result, outline, passages = _packed_page(['guide.pdf'], limit=400)
    [(_packed, stored, place)] = passages
    text = result.document.text
    # The page heading and the links line keep their places, marked as the decoder's; the paragraph is the
    # passage's own words, with the blank lines the document sets between units.
    assert [text[run[2]:run[3]] for run in stored if run[4:] == ['generated']] == ['Page 1', 'Links: guide.pdf']
    assert [text[run[2]:run[3]] for run in stored if not run[4:] and text[run[2]:run[3]].strip()] == [_PARAGRAPH]
    # A walk from the passage reaches its page's link, whose written range lies on the links line.
    (link,) = _link_bytes(result)
    assert place.span[0] < link[1] and link[0] < place.span[1]

    # Cited by the passage, by the whole file or by the page's heading, a quote never binds to the decoder's lines.
    targets = {'passage': {'passage': place.span, 'runs': place.own}, 'file': {'entry': 0}, 'heading': {'entry': 1}}
    for target, where in targets.items():
        def quote(words, where=where):
            return locate_citation(outline, scope='ws', path='report.pdf', quote=words, **where)

        for words in ('Links: guide.pdf', 'guide.pdf', 'Page 1\n\nPage 1', 'totals.\n\nLinks'):
            with pytest.raises(LocatorError) as refused:
                quote(words)
            assert refused.value.code == 'quote_not_found', (target, words)
        # The heading's words bind once, where the author wrote them, never on the heading the decoder wrote.
        bound = quote('Page 1')
        assert bound.span[0] == len(text[:text.index(_PARAGRAPH)].encode()) and bound.heading.path == ('Page 1',)
    # The page's own text is its own words exactly, however the page is cut.
    assert _page_text(result, passages) == _PARAGRAPH
    assert _page_text(result, _packed_page(['guide.pdf'], limit=45)[2]) == _PARAGRAPH


def test_a_saved_quote_is_not_current_once_the_decoder_writes_its_words():
    """A slide's own text box reading 'Link: guide.pdf' is cited; then the text box becomes a shape linked to
    guide.pdf, which the decoder writes as the same line. The citation no longer finds the author's words."""
    from daecore.documents.locators import locate_citation, read_locator
    from daecore.documents.outline import explicit_text_outline

    def deck(line):
        builder = NativeBuilder('pptx')
        builder.heading('Slide 1', 1, {'slide': 1}, role='slide')
        builder.block('paragraph', ['Ship the release notes first.'], {'slide': 1})
        if line == 'authored':
            builder.block('paragraph', ['Link: guide.pdf'], {'slide': 1})
        else:
            builder.block('paragraph', ['Link: ', ('link', 'guide.pdf', 'guide.pdf')], {'slide': 1}, role='links')
        return explicit_text_outline(read_native(builder.finish(), format='pptx', input_digest=_DIGEST, stem='deck'))

    authored, written = deck('authored'), deck('decoder')
    assert authored.text == written.text and len(written.generated) == len(authored.generated) + 1
    locator = locate_citation(authored, scope='ws', path='deck.pptx', quote='Link: guide.pdf')
    assert read_locator(locator, authored, _DIGEST).status == 'current'
    assert read_locator(locator, written, hashlib.sha256(b'the edited deck').digest()).status == 'stale'


def test_a_saved_quote_is_not_current_once_its_words_change_hands():
    """The same words, once the author's and once the decoder's, swap places on a slide, or the author's copies are
    left only on other slides: the cited slide reads the same, but its words are no longer where the author wrote
    them, so the citation is not current."""
    from daecore.documents.locators import locate_citation, read_locator
    from daecore.documents.outline import explicit_text_outline

    box = 'Link: guide.pdf'

    def deck(*slides):
        builder = NativeBuilder('pptx')
        for number, lines in enumerate(slides, 1):
            builder.heading(f'Slide {number}', 1, {'slide': number}, role='slide')
            for line in lines:
                if line == 'shape':
                    builder.block('paragraph', ['Link: ', ('link', 'guide.pdf', 'guide.pdf')], {'slide': number},
                                  role='links')
                else:
                    builder.block('paragraph', [line], {'slide': number})
        return explicit_text_outline(read_native(builder.finish(), format='pptx', input_digest=_DIGEST, stem='deck'))

    edited = hashlib.sha256(b'the edited deck').digest()
    swapped = (deck(['Ship the notes.', box, 'Then the shape.', 'shape']),
               deck(['Ship the notes.', 'shape', 'Then the shape.', box]))
    elsewhere = (deck([box, 'Ship the notes.'], ['Other words.'], ['More words.']),
                 deck(['shape', 'Ship the notes.'], [box, 'Other words.'], [box, 'More words.']))
    # A heading's own words the author wrote, then the decoder: the author's copies elsewhere do not vouch for it.
    heading = (deck([box, 'Ship the notes.'], ['Other words.']),
               deck(['shape', 'Ship the notes.'], [box, 'Other words.', box]))
    for before, after in (swapped, elsewhere, heading):
        locator = locate_citation(before, scope='ws', path='deck.pptx', quote=box)
        assert locator.heading.path == ('Slide 1',)
        assert read_locator(locator, before, _DIGEST).status == 'current'
        assert read_locator(locator, after, edited).status == 'modified'


def test_a_quote_refused_under_a_heading_blames_the_decoder_only_for_lines_it_wrote_there():
    from daecore.documents.locators import LocatorError, locate_citation
    from daecore.documents.outline import explicit_text_outline

    builder = NativeBuilder('pptx')
    for number, words in enumerate(('Agenda.', 'The release date is set.', 'Move the release date.'), 1):
        builder.heading(f'Slide {number}', 1, {'slide': number}, role='slide')
        builder.block('paragraph', [words], {'slide': number})
    # A fourth slide's linked shape: the decoder writes the same words on a line of its own there.
    builder.heading('Slide 4', 1, {'slide': 4}, role='slide')
    builder.block('paragraph', ['Link: ', ('link', 'the release date', 'dates.pdf')], {'slide': 4}, role='links')
    outline = explicit_text_outline(read_native(builder.finish(), format='pptx', input_digest=_DIGEST, stem='deck'))

    def refusal(quote):
        with pytest.raises(LocatorError) as refused:
            locate_citation(outline, scope='ws', path='deck.pptx', entry=1, quote=quote)
        assert refused.value.code == 'quote_not_found'
        return str(refused.value)

    # The words lie under other slides, all written by the author: the refusal does not blame the decoder.
    assert 'does not occur in the cited heading' in refusal('release date')
    assert "only where the file's reader wrote it" in refusal('Slide 1')


def test_a_links_line_cut_across_passages_places_each_piece_on_its_own_part():
    from daecore.documents.locators import locate_citation

    targets = [f'https://example.com/reports/guide-{number}.pdf' for number in range(12)]
    result, outline, passages = _packed_page(targets, limit=120)
    text = result.document.text
    heading = text.index('\n')
    links = _link_bytes(result)
    [line] = [unit.span for unit in result.units if unit.generated_role == 'links']
    holding, followed, alone = 0, set(), 0
    for item, stored, place in passages:
        # Every placed run reads in the document as it reads in the passage, so each piece covers its own part.
        assert all(text[run[2]:run[3]] == item.passage.text[run[0]:run[1]] for run in stored)
        # Every run on the links line is marked as the decoder's, so no run of the passage's own lies on it.
        on_line = [run for run in stored if run[2] < line.end and line.start < run[3]]
        assert all(run[4:] == ['generated'] for run in on_line)
        holding += bool(on_line)
        # A later piece repeats the page heading in its frame, which has no place: its map starts on its own part.
        roles = {run.role for run in item.passage.runs}
        assert 'heading path' in roles
        if 'page' not in roles:
            assert min(run[2] for run in stored) > heading
        # Its place is exactly its runs' range, so the place a caller reads leaves no character out.
        chars = [(len(text[:run[2]].encode()), len(text[:run[3]].encode())) for run in stored]
        assert place.span == (min(start for start, _end in chars), max(end for _start, end in chars))
        # A walk from each piece follows exactly the links it holds part of.
        held = {n for n, (start, end) in enumerate(links) if any(s < end and start < e for s, e in chars)}
        touched = {n for n, (start, end) in enumerate(links) if place.span[0] < end and start < place.span[1]}
        assert touched == held
        followed |= touched
        if not any(text[run[2]:run[3]].strip() for run in stored if not run[4:]):
            # A piece holding only part of the decoder's line has no words of its own; it is cited by its place.
            alone += 1
            located = locate_citation(outline, scope='ws', path='report.pdf', passage=place.span, runs=place.own)
            assert located.heading.path == ('Page 1',)
    assert holding > 2 and alone and followed == set(range(len(targets)))
    # Together the pieces place the whole line: no character of it is left without a place.
    at = line.start
    for start, end in sorted((run[2], run[3]) for _item, stored, _place in passages for run in stored
                             if run[2] < line.end and line.start < run[3]):
        assert start <= at, f'characters {at} to {start} of the links line have no place'
        at = max(at, end)
    assert at >= line.end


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
