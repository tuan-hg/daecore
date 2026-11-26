"""A proof that builds nothing reads each eligible file as it is now, as a ledger build reads and stores it."""
from __future__ import annotations

from contextlib import closing

import pytest

from daecore.documents.identity import document_id
from daecore.retrieval.build.ledger_candidate import ProofIncomplete
from daecore.retrieval.build.source_selection import live_sources
from daecore.storage.index import connections
from daecore.storage.index.document_reads import retained_document_texts
from daecore.workspace.registry import load_registry
from tests._helpers.held_files import held_open
from tests.indexing.test_ledger_candidate import _ROWS, _TWO_CUTS, _note, _unlistable, _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def _live(workspaces: _Workspaces) -> list[tuple]:
    return sorted(live_sources(workspaces.config, load_registry()).dependency_texts())


@pytest.mark.parametrize('declarations', [None, _TWO_CUTS], ids=['one declaration', 'two that cut a file apart'])
def test_a_live_proof_reads_what_a_ledger_build_stores_for_the_same_bytes(tmp_path, declarations):
    from tests._authority_fixtures import sync_authority_with_registry

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'rows.csv': _ROWS, 'empty.md': b''}})
    if declarations is not None:
        # The file is read under its first declaration, which cuts a unit per row.
        sync_authority_with_registry({'ws-a': declarations})
    candidate, _result = workspaces.candidate('ws-a', cold=True)
    with closing(connections.open_db(candidate)) as conn:
        stored = sorted(retained_document_texts(conn))

    assert {unit[2] for unit in stored} == {'markdown', 'records'}
    assert _live(workspaces) == stored


def test_a_live_proof_reads_a_file_as_it_is_now(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    workspaces.write('ws-a', 'a.md', _note('a.md') + b'Edited after the build.')

    assert any('Edited after the build' in text for *_unit, text in _live(workspaces))


def test_a_live_proof_refuses_a_workspace_it_cannot_see_whole(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'private/b.md': _note('b.md')}})

    with _unlistable(workspaces.roots['ws-a'] / 'docs' / 'private'), \
            pytest.raises(ProofIncomplete, match='ws-a: .*docs/private'):
        _live(workspaces)


def test_a_live_proof_raises_the_error_of_a_read_that_failed(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md')}})

    with held_open(workspaces.roots['ws-a'] / 'docs' / 'b.md'), pytest.raises(PermissionError):
        _live(workspaces)


class _DecoderGone(Exception):
    """A reader's own failure, which names no cause."""


@pytest.mark.parametrize('stop', ['a time limit', 'an error of its own'])
def test_a_live_proof_refuses_a_file_whose_parse_stopped_for_the_moment(tmp_path, monkeypatch, stop):
    from dataclasses import replace

    from daecore.retrieval import file_ingest
    from daecore.retrieval.build import source as build_source

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md')}})
    parse = build_source.parse_source_path

    def stopped(source, path, repo_root):
        chunks, outcome = parse(source, path, repo_root)
        if path.name != 'b.md':
            return chunks, outcome
        if stop == 'an error of its own':
            raise _DecoderGone()
        return [], replace(outcome, chunks=[], disposition='unreadable', cause='time_limit')

    monkeypatch.setattr(build_source, 'parse_source_path', stopped)
    with pytest.raises(_DecoderGone if stop == 'an error of its own' else file_ingest.ReadFailed):
        _live(workspaces)


def test_a_live_proof_leaves_out_a_workspace_whose_folder_is_unavailable(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    root = workspaces.roots['ws-b']
    root.rename(root.with_name('moved'))

    assert {document for _unit, document, *_rest in _live(workspaces)} == {document_id('ws-a', 'docs/a.md')}
