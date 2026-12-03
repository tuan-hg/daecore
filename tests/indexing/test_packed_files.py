"""Text files read through their document readers and packed: what the index stores and the ledger records."""
from __future__ import annotations

import hashlib
import json
import logging
from contextlib import closing
from datetime import UTC, datetime
from itertools import pairwise, takewhile
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore import input_budget
from daecore.chunking.packer import PackedFile, PackingLimit, pack_text
from daecore.chunking.record_packer import pack_records
from daecore.classifier.inputs import input_digest
from daecore.config import load_config
from daecore.documents.identity import document_id
from daecore.documents.readers import file_reader
from daecore.documents.record_units import document_dependency_texts, record_dependency_texts
from daecore.inference import passage_geometry
from daecore.retrieval import embedders, file_ingest, rebuild
from daecore.storage.index import connections, document_reads, file_ledger
from daecore.storage.index.payloads import hydrate_text_rows
from daecore.workspace.registry import load_registry
from tests.indexing.test_file_ingest import _Embedder, _ingest, _served, _workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')

_FILES = {
    'guide.md': b'# Guide\n\nWhy this guide exists.\n\n## Install\n\nRun the installer once.\n',
    'notes.rst': b'Notes\n=====\n\nThe notes open here.\n\nDetails\n-------\n\nDetailed words.\n',
    'deep.org': (b'* One\nFirst level.\n** Two\n*** Three\n**** Four\n***** Five\n****** Six\n'
                 b'******* Seven\nThe seventh level keeps its place.\n'),
    'plain.txt': b'A plain note.\n\nA second paragraph of plain words.\n',
    'manual.texinfo': b'@node Top\nThe manual opens here.\n\nA second block of words.\n',
    'rows.csv': b'name,value\nalpha,  spaced  \n,\nbeta,2\n',
    'object.json': b'{"title": "Release", "steps": [{"name": "build"}, {"name": "ship", "done": null}]}\n',
    'events.jsonl': b'{"event": "start"}\n{}\n{"event": "stop", "code": 0}\n',
    'run.log': b'12:00 started the run\n\n12:05 finished the run\n',
}
# What each file is read with and stored as.
_READ = {
    'guide.md': ('markdown', 'markdown'), 'notes.rst': ('markup', 'text'), 'deep.org': ('markup', 'text'),
    'plain.txt': ('plaintext', 'text'), 'manual.texinfo': ('declared_prose', 'records'),
    'rows.csv': ('csv', 'records'), 'object.json': ('json', 'records'), 'events.jsonl': ('json', 'records'),
    'run.log': ('plaintext', 'records'),
}


def _passages(root, name: str) -> list[dict]:
    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        return hydrate_text_rows(conn, conn.execute(
            'SELECT id, content_ref, qrel_target_id, header_length, section_path, section_occurrence, position, '
            'source_map, classifier_input_digest FROM chunks WHERE source_path = ?', (f'docs/{name}',)).fetchall())


def _document(root, name: str):
    """The file's stored document, and everything it says: its text, or a records file's units in order."""
    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        return document_reads.read_document_whole(conn, document_id('ws-a', f'docs/{name}'))


def _retained(root, name: str) -> list[tuple[str, str, str]]:
    """The file's units as the index keeps them for correction proofs: unit ID, digest and text."""
    doc = document_id('ws-a', f'docs/{name}')
    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        return [(unit, digest, text) for unit, owner, _format, digest, text in document_reads.retained_document_texts(conn)
                if owner == doc]


def _frame_length(passage) -> int:
    """The characters of a passage's leading title lead and heading path."""
    frame = takewhile(lambda run: run.kind == 'generated' and run.role in {'title lead', 'heading path'}, passage.runs)
    return sum(len(run.text) for run in frame)


def _fresh_pack(root, name: str):
    """The passages the reader and the packer give for the file's bytes now, read apart from any build."""
    config = _served(root)
    geometry = passage_geometry.passage_geometry_for_config(config)
    reader = file_reader(f'docs/{name}', declared=True)
    result = reader.read((root / 'docs' / name).read_bytes(), f'docs/{name}', {})
    pack = pack_records if reader.records else pack_text
    return result, pack(result, counter=geometry.counter, max_total_tokens=geometry.max_total_tokens,
                        workspace_id='ws-a', source_path=f'docs/{name}')


@pytest.mark.parametrize('name', sorted(_FILES))
def test_each_text_format_is_stored_as_its_reader_and_the_packer_give_it(tmp_path, name):
    root = _workspaces(tmp_path, **{'ws-a': _FILES})['ws-a']
    reader, storage = _READ[name]

    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        row = file_ledger.read_file(conn, 'ws-a', f'docs/{name}')
    assert (row.verdict, row.attempt_cause) == ('indexed', None)
    assert json.loads(row.verdict_reader)['reader'] == reader
    stored = _passages(root, name)
    result, packed = _fresh_pack(root, name)
    # Every unit reaches a passage, and the build stores exactly the packer's passages, in the packer's order, each
    # with its section instance.
    assert {(row['id'], row['content']) for row in stored} == {(p.passage_id, p.passage.text) for p in packed.passages}
    assert [row['id'] for row in sorted(stored, key=lambda row: row['position'])] == [
        p.passage_id for p in packed.passages]
    assert {row['id']: row['section_occurrence'] for row in stored} == {
        p.passage_id: p.section_occurrence for p in packed.passages}
    # Each passage's map places its own text: a literal run's words are the document's words at the range it names,
    # and the runs follow one another through the passage.
    for passage in stored:
        runs = json.loads(passage['source_map'])
        assert runs and all(a[1] <= b[0] for a, b in pairwise(runs))
        assert all(passage['content'][run[0]:run[1]] == result.document.text[run[2]:run[3]]
                   for run in runs if len(run) == 4)
    # The stored frame is exactly the passage's leading title lead and heading path.
    frames = {p.passage_id: _frame_length(p.passage) for p in packed.passages}
    assert all(row['header_length'] == frames[row['id']] for row in stored)
    if not file_reader(f'docs/{name}', declared=True).records:
        assert all(row['content'][row['header_length']:] in result.document.text for row in stored)
    document, whole = _document(root, name)
    assert document.format == storage
    assert document.input_sha256 == result.document.input_digest.hex() == row.stored_fingerprint
    if storage == 'records':
        # A records file has no sections and its records are never joined: each passage is a label input of its own.
        assert all(passage['classifier_input_digest'] == input_digest(passage['content']) for passage in stored)
        # Each retained record is a unit of its own, numbered as correction proofs number them.
        doc = document_id('ws-a', f'docs/{name}')
        assert _retained(root, name) == list(record_dependency_texts(doc, tuple(result.retained_units)))
    else:
        assert whole == result.document.text


@pytest.mark.usefixtures('held_decoder')
def test_a_native_documents_record_keeps_each_omission_with_its_measure_extent_and_place(tmp_path):
    import io

    from docx import Document

    document = Document()
    document.add_paragraph('Visible words ').add_run('SECRET').font.hidden = True
    document.add_paragraph('More words ').add_run('HIDDEN_TOO').font.hidden = True
    saved = io.BytesIO()
    document.save(saved)
    root = _workspaces(tmp_path, **{'ws-a': {'hidden.docx': saved.getvalue()}})['ws-a']
    stored, _whole = _document(root, 'hidden.docx')
    assert stored.extraction['omissions'] == ['Word_hidden_text']
    assert stored.extraction['omission_notes'] == [
        {'reason': 'Word_hidden_text', 'measure': 'characters', 'extent': len('SECRET'),
         'location': {'part': 'word/document.xml', 'block': 1}},
        {'reason': 'Word_hidden_text', 'measure': 'characters', 'extent': len('HIDDEN_TOO'),
         'location': {'part': 'word/document.xml', 'block': 2}},
    ]


_W_NS = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
_SEPARATORS = ('<w:{0} w:type="separator" w:id="-1"><w:p><w:r><w:separator/></w:r></w:p></w:{0}>'
               '<w:{0} w:type="continuationSeparator" w:id="0"><w:p><w:r><w:continuationSeparator/></w:r></w:p>'
               '</w:{0}>')


def _with_notes(saved: bytes, *, suffix: str = '.xml', doctype: str = '', links: int = 1, **parts: str) -> bytes:
    """A saved Word file with a footnotes or endnotes part added, as Word writes one: its separator lines, then
    the given notes. The part's name ends with ``suffix``, its XML can open with a ``doctype``, and the document
    can name it ``links`` times."""
    import io
    import zipfile

    package = {}
    with zipfile.ZipFile(io.BytesIO(saved)) as source:
        for name in source.namelist():
            package[name] = source.read(name).decode('utf-8') if name.endswith(('.xml', '.rels')) else source.read(name)
    for kind, notes in parts.items():
        tag = kind.removesuffix('s')
        package[f'word/{kind}{suffix}'] = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>{doctype}'
                                           f'<w:{kind} xmlns:w="{_W_NS}">{_SEPARATORS.format(tag)}{notes}</w:{kind}>')
        package['[Content_Types].xml'] = package['[Content_Types].xml'].replace('</Types>', (
            f'<Override PartName="/word/{kind}{suffix}" ContentType="application/vnd.openxmlformats-officedocument.'
            f'wordprocessingml.{kind}+xml"/></Types>'))
        for number in range(links):
            package['word/_rels/document.xml.rels'] = package['word/_rels/document.xml.rels'].replace(
                '</Relationships>', f'<Relationship Id="rId{kind}{number}" Type="http://schemas.openxmlformats.org/'
                                    f'officeDocument/2006/relationships/{kind}" Target="{kind}{suffix}"/>'
                                    '</Relationships>')
    written = io.BytesIO()
    with zipfile.ZipFile(written, 'w', zipfile.ZIP_DEFLATED) as target:
        for name, content in package.items():
            target.writestr(name, content.encode('utf-8') if isinstance(content, str) else content)
    return written.getvalue()


@pytest.mark.usefixtures('held_decoder')
def test_word_notes_are_reported_left_out_only_when_someone_wrote_them(tmp_path):
    import io

    from docx import Document

    document = Document()
    document.add_paragraph('Body words.')
    saved = io.BytesIO()
    document.save(saved)
    note = '<w:{0} w:id="{1}"><w:p><w:r><w:t>A written note.</w:t></w:r></w:p></w:{0}>'
    files = {'separators.docx': _with_notes(saved.getvalue(), footnotes='', endnotes=''),
             'notes.docx': _with_notes(saved.getvalue(), footnotes=note.format('footnote', 1) + note.format(
                 'footnote', 2), endnotes=note.format('endnote', 1))}
    root = _workspaces(tmp_path, **{'ws-a': files})['ws-a']

    # Word's separator lines are no note: nothing is reported left out.
    separators, _text = _document(root, 'separators.docx')
    assert separators.extraction['omissions'] == []
    # Written notes are counted, footnotes and endnotes together.
    notes, _text = _document(root, 'notes.docx')
    assert notes.extraction['omission_notes'] == [
        {'reason': 'Word_footnotes_and_endnotes', 'measure': 'elements', 'extent': 3}]


@pytest.mark.usefixtures('held_decoder')
def test_a_word_notes_part_is_counted_once_and_read_within_the_package_limits(tmp_path):
    import io

    from docx import Document

    document = Document()
    document.add_paragraph('Body words.')
    saved = io.BytesIO()
    document.save(saved)
    note = '<w:footnote w:id="1"><w:p><w:r><w:t>A written note.</w:t></w:r></w:p></w:footnote>'
    files = {'twice.docx': _with_notes(saved.getvalue(), links=2, footnotes=note),
             'doctype.docx': _with_notes(saved.getvalue(), suffix='.XML', doctype='<!DOCTYPE w:footnotes>',
                                         footnotes=note)}
    root = _workspaces(tmp_path, **{'ws-a': files})['ws-a']

    # Two relationships to one notes part count its note once.
    twice, _text = _document(root, 'twice.docx')
    assert twice.extraction['omission_notes'] == [
        {'reason': 'Word_footnotes_and_endnotes', 'measure': 'elements', 'extent': 1}]
    # A part whose name the package check does not read as XML is still refused for its DTD.
    row = _ledger(root, 'doctype.docx')
    assert (row.verdict, row.reason) == ('left_out', 'malformed')


def test_a_heading_past_the_sixth_level_keeps_its_level(tmp_path):
    root = _workspaces(tmp_path, **{'ws-a': {'deep.org': _FILES['deep.org']}})['ws-a']

    document, _text = _document(root, 'deep.org')

    # Explicit structure keeps every level, and each heading takes the GitHub anchor of its title.
    assert [(entry.level, entry.title, entry.slug) for entry in document.entries[1:]][-1] == (7, 'Seven', 'seven')


@pytest.mark.usefixtures('held_decoder')
def test_a_native_document_names_its_reader_and_its_decoder(tmp_path):
    from daecore.document_extraction.level import decoder_identity

    page = b'<html><body><h1>Guide</h1><p>A page the document reader reads.</p></body></html>'
    root = _workspaces(tmp_path, **{'ws-a': {'guide.html': page}})['ws-a']

    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        row = file_ledger.read_file(conn, 'ws-a', 'docs/guide.html')
    reader = json.loads(row.verdict_reader)
    assert row.verdict == 'indexed' and (reader['reader'], reader['decoder']) == ('native', decoder_identity('html'))
    assert 'parser' not in reader


def _ledger(root, name: str):
    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        return file_ledger.read_file(conn, 'ws-a', f'docs/{name}')


def test_json_lines_left_out_are_counted_as_records_not_read(tmp_path):
    lines = b'{"event": "start"}\n{"event": broken\n[1, 2]\n{"event": also broken\n{"event": "stop"}\n'
    root = _workspaces(tmp_path, **{'ws-a': {'events.jsonl': lines}})['ws-a']

    row = _ledger(root, 'events.jsonl')

    # A malformed line is damaged and a line that is not an object is skipped, as the parsers counted them. Two
    # damaged lines and one skipped line, so the counts tell the two apart.
    assert row.verdict == 'indexed'
    assert json.loads(row.notes) == {'malformed_records': 2, 'skipped_records': 1}


def test_a_csv_row_of_another_width_is_kept_and_named(tmp_path):
    root = _workspaces(tmp_path, **{'ws-a': {'rows.csv': b'name,value\nalpha,1\nbeta,2,extra\ngamma,3\n'}})['ws-a']

    row = _ledger(root, 'rows.csv')

    assert row.verdict == 'indexed'
    assert json.loads(row.notes) == {'recovered': '1 row kept with the wrong number of columns'}
    assert any('extra' in passage['content'] for passage in _passages(root, 'rows.csv'))


def test_an_empty_log_is_left_out_as_a_file_with_no_text(tmp_path):
    root = _workspaces(tmp_path, **{'ws-a': {'blank.log': b'\n  \n\n', 'guide.md': _FILES['guide.md']}})['ws-a']

    row = _ledger(root, 'blank.log')

    assert (row.verdict, row.reason) == ('left_out', 'empty') and _passages(root, 'blank.log') == []


def test_a_record_reader_limit_reaches_the_ledger_with_its_cause(tmp_path, monkeypatch):
    root = _workspaces(tmp_path, **{'ws-a': {'events.jsonl': _FILES['events.jsonl']}})['ws-a']
    (root / 'docs' / 'events.jsonl').write_bytes(_FILES['events.jsonl'] * 4)
    monkeypatch.setattr(input_budget, 'PARSE_ALLOCATION_BYTES', 256)

    result = _ingest(root, 'events.jsonl')

    assert (result.action, result.row.reason) == ('left_out', 'file_limit')
    assert 'parser allocation limit exceeded' in result.row.detail


def test_equal_passages_in_one_section_share_their_relevance_target(tmp_path):
    paragraph = ' '.join(f'Repeated sentence {n} keeps the same words in both places.' for n in range(10))
    # The first passage opens with the heading; the two after it hold the same words under the same frame.
    note = f'# Repeat\n\n{paragraph}\n\n{paragraph}\n\n{paragraph}\n'.encode()
    root = _workspaces(tmp_path, **{'ws-a': {'repeat.md': note}})['ws-a']

    stored = _passages(root, 'repeat.md')

    equal = [row for row in stored if row['content'][row['header_length']:] == paragraph + '\n']
    assert len(equal) == 2 and equal[0]['content'] == equal[1]['content']
    assert equal[0]['id'] != equal[1]['id'] and equal[0]['qrel_target_id'] == equal[1]['qrel_target_id']


def test_replaced_characters_are_counted_in_the_ledger(tmp_path):
    root = _workspaces(tmp_path, **{'ws-a': {'damaged.md': b'# Notes\n\nCaf\xe9 and \xff bytes.\n'}})['ws-a']

    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        row = file_ledger.read_file(conn, 'ws-a', 'docs/damaged.md')

    # The decoder's own positions, in the text it produced.
    assert row.verdict == 'indexed'
    assert json.loads(row.notes) == {'replaced_count': 2, 'first_replacements': [12, 18]}


@pytest.mark.usefixtures('held_decoder')
def test_a_pdf_whose_font_map_gives_half_a_character_is_read_with_it_replaced_and_counted(tmp_path):
    from tests._helpers import extracted_documents as fixtures

    data = fixtures.damaged_map_pdf(tmp_path / 'damaged.pdf').read_bytes()
    root = _workspaces(tmp_path, **{'ws-a': {'damaged.pdf': data}})['ws-a']

    row = _ledger(root, 'damaged.pdf')
    _stored, text = _document(root, 'damaged.pdf')
    # The ledger counts it as a text file's replaced characters, with no positions, which only a byte decoder
    # gives; nothing is refused.
    assert row.verdict == 'indexed' and json.loads(row.notes) == {'replaced_count': 1, 'first_replacements': []}
    assert 'Damaged � glyph in a sentence.' in text


def test_a_marked_utf16_file_takes_its_date_from_the_text_its_reader_decoded(tmp_path):
    note = '﻿---\ndate: 2025-03-04\n---\n# Dated\n\nWords in a marked file.\n'.encode('utf-16-le')
    root = _workspaces(tmp_path, **{'ws-a': {'dated.md': note}})['ws-a']

    document, text = _document(root, 'dated.md')

    assert (document.recorded_at, document.time_basis) == ('2025-03-04', 'dated_in_document')
    assert text.startswith('---\ndate: 2025-03-04\n---\n# Dated')


def test_a_sources_date_options_date_the_stored_file_and_its_proof_alike(tmp_path):
    from tests._authority_fixtures import sync_authority_with_registry
    from tests.indexing.test_file_ingest import _DOCS, _build

    files = {'2024-05-06-dated.md': b'---\nwhen: 2025-03-04\ndate: 2020-01-01\n---\n# Dated\n\nWords.\n',
             '2024-05-06-plain.md': b'# Plain\n\nWords.\n',
             # Only the Markdown reader reads a leading block as front matter; in a text file it is text.
             'notes.txt': b'---\ndate: 2020-01-01\n---\nWords.\n',
             # An empty block is front matter too: the date lines are sought after it.
             'empty.md': b'---\n---\n' + b'x' * 4070 + b'\n\nUpdated 2024-07-08.\n'}
    root = _workspaces(tmp_path, **{'ws-a': files})['ws-a']
    assert [_document(root, name)[0].time_basis for name in files] == [
        'dated_in_document', 'dated_in_document', 'first_indexed', 'dated_in_document']
    assert _document(root, 'empty.md')[0].recorded_at == '2024-07-08'
    assert [_document(root, name)[0].recorded_at for name in list(files)[:2]] == ['2020-01-01', '2024-05-06']
    sync_authority_with_registry({'ws-a': _DOCS.format(id='ws-a') + '[workspace."ws-a".sources.parser_options]\n'
                                  'date_field = "when"\ndate_from_filename = false\n'})

    _build(root)

    stored = {name: _document(root, name)[0] for name in files}
    assert (stored['2024-05-06-dated.md'].recorded_at, stored['2024-05-06-dated.md'].time_basis) == (
        '2025-03-04', 'dated_in_document')
    assert stored['2024-05-06-plain.md'].time_basis == 'first_indexed'
    # A proof reads the file under the same options, so it dates the file as the index does.
    config = _served(root)
    source = next(source for source in config.sources if source.name == 'docs')
    corpus = file_ingest.CorpusPass.without_history(at=datetime.now(UTC).timestamp())
    live = {name: file_ingest.read_document(config, source, root / 'docs' / name, corpus=corpus) for name in files}
    assert (live['2024-05-06-dated.md'].recorded_at, live['2024-05-06-dated.md'].time_basis) == (
        '2025-03-04', 'dated_in_document')
    assert live['2024-05-06-plain.md'].time_basis == 'first_indexed'


@pytest.mark.parametrize(('cause', 'action'), [('file_limit', 'left_out'), ('time_limit', 'attempt')])
def test_a_packing_limit_leaves_the_file_out_or_reads_it_again(tmp_path, cause, action):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _FILES['guide.md']}})['ws-a']
    before = _passages(root, 'guide.md')
    (root / 'docs' / 'guide.md').write_bytes(_FILES['guide.md'] + b'\nAn edit.\n')
    limited = PackedFile((), PackingLimit(12, cause, 'no advancing source prefix fits the passage limit'))

    with mock.patch.object(file_ingest.packed_files, 'pack_text', return_value=limited):
        result = _ingest(root, 'guide.md')

    assert result.action == action
    if action == 'left_out':
        assert (result.row.reason, result.row.detail) == (
            'file_limit', 'no advancing source prefix fits the passage limit')
        assert _passages(root, 'guide.md') == []
    else:
        # The last good passages stay until the read succeeds.
        assert result.row.attempt_cause == 'time_limit' and _passages(root, 'guide.md') == before


@pytest.mark.parametrize('cause', ['input_changed', 'input_unreadable'])
def test_a_copy_that_cannot_be_read_now_is_read_again(tmp_path, cause):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _FILES['guide.md']}})['ws-a']
    before = _passages(root, 'guide.md')
    (root / 'docs' / 'guide.md').write_bytes(_FILES['guide.md'] + b'\nAn edit.\n')

    with mock.patch.object(file_ingest.packed_files, 'read_file', side_effect=file_ingest.ReadFailed(cause)):
        result = _ingest(root, 'guide.md')

    # What the file says now is not known: nothing is stored from the read, and the last good passages stay.
    assert (result.action, result.row.attempt_cause) == ('attempt', cause)
    assert _passages(root, 'guide.md') == before


def _read(name: str, copy, captured: bytes):
    """Read a copy of docs/<name> whose capture hashed ``captured``."""
    return file_ingest.packed_files.read_file(
        file_reader(f'docs/{name}', declared=True), copy, size=len(captured),
        sha256=hashlib.sha256(captured).hexdigest(), source=SimpleNamespace(origin='declared', parser_options={}),
        source_path=f'docs/{name}', workspace_id='ws-a')


def test_a_copy_holding_other_bytes_is_read_again_before_a_limit_judges_them(tmp_path, monkeypatch):
    copy = tmp_path / 'guide.md'
    copy.write_bytes(b'# Guide\n\n' + b'A paragraph of its own.\n\n' * 8)
    monkeypatch.setattr(input_budget, 'PARSE_OBJECTS', 3)

    # The capture hashed other bytes, so these say nothing about the file and no limit judges them.
    with pytest.raises(file_ingest.ReadFailed) as failed:
        _read('guide.md', copy, b'# Guide\n\nOne paragraph.\n')
    assert failed.value.cause == 'input_changed'


@pytest.mark.parametrize('name', ['events.jsonl', 'guide.md'])
def test_a_copy_larger_than_its_budget_is_refused_before_it_is_read(tmp_path, monkeypatch, name):
    monkeypatch.setattr(input_budget, 'PARSE_ALLOCATION_BYTES', 1024)

    # No copy is there to read: the charge for its bytes refuses it first.
    with pytest.raises(input_budget.DocumentLimitExceeded, match='allocation'):
        _read(name, tmp_path / 'absent', b'x' * 4096)


def test_a_text_file_with_more_units_than_its_budget_holds_is_left_out(tmp_path, monkeypatch):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _FILES['guide.md']}})['ws-a']
    (root / 'docs' / 'guide.md').write_bytes(b'# Guide\n\n' + b'A paragraph of its own.\n\n' * 12)
    monkeypatch.setattr(input_budget, 'PARSE_OBJECTS', 10)

    result = _ingest(root, 'guide.md')

    # The units a reader made count as the parsers' objects did.
    assert (result.action, result.row.reason) == ('left_out', 'file_limit')
    assert 'object limit' in result.row.detail and _passages(root, 'guide.md') == []


def test_a_file_a_reader_read_in_part_is_logged_as_not_clean(tmp_path, caplog):
    raw = b'{"event": "start"}\n{"event": broken\n'
    copy = tmp_path / 'events.jsonl'
    copy.write_bytes(raw)

    with caplog.at_level(logging.WARNING, logger=file_ingest.packed_files.__name__):
        read = _read('events.jsonl', copy, raw)

    assert read.outcome.disposition == 'parsed'
    assert [record.getMessage() for record in caplog.records if 'malformed=1' in record.getMessage()]


@pytest.mark.parametrize('name', sorted(_FILES))
def test_a_proof_reads_the_document_the_index_stores(tmp_path, name):
    root = _workspaces(tmp_path, **{'ws-a': _FILES})['ws-a']
    config = _served(root)
    source = next(source for source in config.sources if source.name == 'docs')

    live = file_ingest.read_document(config, source, root / 'docs' / name,
                                     corpus=file_ingest.CorpusPass.without_history(at=datetime.now(UTC).timestamp()))

    stored, _whole = _document(root, name)
    assert (live.format, live.input_sha256) == (stored.format, stored.input_sha256)
    # The proof reads each unit the index keeps, under the same identity.
    assert [(unit, digest, text) for unit, _doc, _format, digest, text in document_dependency_texts(live)] == (
        _retained(root, name))
    if live.outline is not None:
        assert [entry.path for entry in live.outline.entries] == [entry.path for entry in stored.entries]


def test_a_cold_rebuild_keeps_each_passage_first_seen_time_while_the_bytes_stay(tmp_path):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _FILES['guide.md']}})['ws-a']

    def first_seen() -> dict[str, str]:
        with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
            return dict(conn.execute("SELECT id, updated_at FROM chunks WHERE source_path = 'docs/guide.md'"))

    before = first_seen()
    with mock.patch.object(embedders, 'make_embedder', return_value=_Embedder()):
        rebuild.build_global_index(load_config(repo_root=root), load_registry(), cold=True)

    # The time comes with the file's bytes, so a rebuild that cuts them again does not make them new.
    assert before and first_seen() == before


def test_a_csv_source_keeps_its_rows_per_passage(tmp_path):
    from tests._authority_fixtures import sync_authority_with_registry
    from tests.indexing.test_file_ingest import _DOCS, _build

    rows = b'name,value\n' + b''.join(f'row{n},value {n}\n'.encode() for n in range(6))
    root = _workspaces(tmp_path, **{'ws-a': {'rows.csv': rows}})['ws-a']
    together = len(_passages(root, 'rows.csv'))
    sync_authority_with_registry({'ws-a': _DOCS.format(id='ws-a')
                                  + '[workspace."ws-a".sources.parser_options]\ncsv_rows_per_chunk = 2\n'})

    _build(root)

    # The option changes the passages, never the rows the file keeps.
    assert together == 1 and len(_passages(root, 'rows.csv')) == 3
    assert _document(root, 'rows.csv')[1].count('row: ') == 6


@pytest.mark.parametrize('name', ['events.jsonl', 'rows.csv', 'run.log', 'guide.md'])
def test_a_read_charges_its_parse_budget_once_for_what_it_holds(tmp_path, name):
    reader = file_reader(f'docs/{name}', declared=True)
    raw = _FILES[name] * 4
    copy = tmp_path / name
    copy.write_bytes(raw)
    with input_budget.parsing_budget('alone') as alone:
        result = reader.read(raw, f'docs/{name}', {})
    with input_budget.parsing_budget('read') as read:
        _read(name, copy, raw)

    # A CSV or JSON reader charges for the records it makes and is charged here for the bytes it is given. Any other
    # reader charges nothing, so it is charged here as the parsers charged, its units counted as their objects.
    spent = {field: getattr(alone, field) - getattr(read, field) for field in ('allocation', 'output', 'objects')}
    expected = ({'allocation': len(raw), 'output': 0, 'objects': 0} if name.endswith(('.csv', '.jsonl'))
                else {'allocation': 4 * len(raw), 'output': len(raw), 'objects': len(result.units)})
    assert spent == expected
