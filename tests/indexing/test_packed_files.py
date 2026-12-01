"""Text files read through their document readers and packed: what the index stores and the ledger records."""
from __future__ import annotations

import json
from contextlib import closing
from datetime import UTC, datetime
from unittest import mock

import pytest

from daecore.chunking.packer import PackedFile, PackingLimit, pack_text
from daecore.config import load_config
from daecore.documents.identity import document_id
from daecore.documents.readers import file_reader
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
}
# What each file is read with and stored as.
_READ = {
    'guide.md': ('markdown', 'markdown'), 'notes.rst': ('markup', 'text'), 'deep.org': ('markup', 'text'),
    'plain.txt': ('plaintext', 'text'), 'manual.texinfo': ('declared_prose', 'records'),
}


def _passages(root, name: str) -> list[dict]:
    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        return hydrate_text_rows(conn, conn.execute(
            'SELECT id, content_ref, qrel_target_id, parent_id, passage_ordinal, passage_count, header_length, '
            'section_path FROM chunks WHERE source_path = ?', (f'docs/{name}',)).fetchall())


def _document(root, name: str):
    """The file's stored document, and everything it says: its text, or a records file's units in order."""
    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        return document_reads.read_document_whole(conn, document_id('ws-a', f'docs/{name}'))


def _fresh_pack(root, name: str):
    """The passages the reader and the packer give for the file's bytes now, read apart from any build."""
    config = _served(root)
    geometry = passage_geometry.passage_geometry_for_config(config)
    reader = file_reader(f'docs/{name}', declared=True)
    result = reader.read((root / 'docs' / name).read_bytes(), f'docs/{name}', {})
    return result, pack_text(result, counter=geometry.counter, max_total_tokens=geometry.max_total_tokens,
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
    # Every unit reaches a passage, and the build stores exactly the packer's passages, each its own parent.
    assert {(row['id'], row['content']) for row in stored} == {(p.passage_id, p.passage.text) for p in packed.passages}
    assert all((row['parent_id'], row['passage_ordinal'], row['passage_count']) == (row['id'], 0, 1) for row in stored)
    assert all(row['content'][row['header_length']:] in result.document.text for row in stored)
    document, whole = _document(root, name)
    assert document.format == storage
    assert document.input_sha256 == result.document.input_digest.hex() == row.stored_fingerprint
    assert whole == ('\n\n'.join(result.retained_units) if storage == 'records' else result.document.text)


def test_a_heading_past_the_sixth_level_keeps_its_level(tmp_path):
    root = _workspaces(tmp_path, **{'ws-a': {'deep.org': _FILES['deep.org']}})['ws-a']

    document, _text = _document(root, 'deep.org')

    # Explicit structure keeps every level; its headings take no generated slug.
    assert [(entry.level, entry.title, entry.slug) for entry in document.entries[1:]][-1] == (7, 'Seven', None)


def test_a_parser_format_keeps_its_parser_reader(tmp_path):
    root = _workspaces(tmp_path, **{'ws-a': {'rows.csv': b'name,value\nalpha,1\n', 'guide.md': _FILES['guide.md']}})['ws-a']

    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        row = file_ledger.read_file(conn, 'ws-a', 'docs/rows.csv')
    assert row.verdict == 'indexed' and json.loads(row.verdict_reader)['parser'] == 'auto'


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


def test_a_marked_utf16_file_takes_its_date_from_the_text_its_reader_decoded(tmp_path):
    note = '﻿---\ndate: 2025-03-04\n---\n# Dated\n\nWords in a marked file.\n'.encode('utf-16-le')
    root = _workspaces(tmp_path, **{'ws-a': {'dated.md': note}})['ws-a']

    document, text = _document(root, 'dated.md')

    assert (document.recorded_at, document.time_basis) == ('2025-03-04', 'dated_in_document')
    assert text.startswith('---\ndate: 2025-03-04\n---\n# Dated')


@pytest.mark.parametrize(('cause', 'action'), [('file_limit', 'left_out'), ('time_limit', 'attempt')])
def test_a_packing_limit_leaves_the_file_out_or_reads_it_again(tmp_path, cause, action):
    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _FILES['guide.md']}})['ws-a']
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
        assert result.row.attempt_cause == 'time_limit' and _passages(root, 'guide.md')


def test_a_read_of_other_bytes_than_the_capture_hashed_is_read_again(tmp_path):
    from dataclasses import replace

    root = _workspaces(tmp_path, **{'ws-a': {'guide.md': _FILES['guide.md']}})['ws-a']
    before = _passages(root, 'guide.md')
    (root / 'docs' / 'guide.md').write_bytes(_FILES['guide.md'] + b'\nAn edit.\n')
    read = file_ingest.packed_files.read_file

    def other_bytes(*args, **kwargs):
        result = read(*args, **kwargs)
        return replace(result, outcome=replace(result.outcome, input_content_hash='0' * 64))

    with mock.patch.object(file_ingest.packed_files, 'read_file', other_bytes):
        result = _ingest(root, 'guide.md')

    # The private copy no longer holds what the capture hashed: nothing is stored from it.
    assert (result.action, result.row.attempt_cause) == ('attempt', 'input_changed')
    assert _passages(root, 'guide.md') == before


@pytest.mark.parametrize('name', sorted(_FILES))
def test_a_proof_reads_the_document_the_index_stores(tmp_path, name):
    root = _workspaces(tmp_path, **{'ws-a': _FILES})['ws-a']
    config = _served(root)
    source = next(source for source in config.sources if source.name == 'docs')

    live = file_ingest.read_document(config, source, root / 'docs' / name,
                                     corpus=file_ingest.CorpusPass.without_history(at=datetime.now(UTC).timestamp()))

    stored, whole = _document(root, name)
    assert (live.format, live.input_sha256) == (stored.format, stored.input_sha256)
    if live.outline is None:
        assert '\n\n'.join(live.record_units) == whole
    else:
        assert live.outline.text == whole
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
    assert first_seen() == before
