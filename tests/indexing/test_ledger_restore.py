"""A restore's proof against the documents a ledger candidate sealed, before its memories are projected."""
from __future__ import annotations

import pytest

from daecore.retrieval.build.ledger_candidate import ProofIncomplete, sealed_document_texts
from daecore.retrieval.build.state import BuildStateIntegrityError
from tests._helpers.held_files import held_open
from tests.indexing.test_ledger_candidate import _note, _texts, _unlistable, _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def test_a_restore_candidate_is_continued_only_by_its_own_restore(tmp_path):
    from daecore.retrieval.build.candidate import CandidateCompatibility, assess_ledger_candidate
    from daecore.retrieval.build.ledger_candidate import CandidateRequest, ledger_start

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    workspaces.candidate('ws-a', restore='checkpoint-1', documents_sealed=lambda _conn: None)

    def assessed(restore):
        request = CandidateRequest((workspaces.workspace('ws-a'),), workspaces.served_path(), restore=restore)
        begun = ledger_start(workspaces.config, request)
        return assess_ledger_candidate(workspaces.target, expected_contract=begun.contract,
                                       expected_basis_sha256=begun.basis_sha256).compatibility

    assert assessed('checkpoint-1') is CandidateCompatibility.EXACT
    assert assessed(None) is CandidateCompatibility.REJECT
    assert assessed('checkpoint-2') is CandidateCompatibility.REJECT


@pytest.mark.parametrize('given', ['a restore without its proof', 'a proof without its restore'])
def test_a_restore_build_names_its_restore_and_gives_its_proof_together(tmp_path, given):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    how = ({'restore': 'checkpoint-1'} if given == 'a restore without its proof'
           else {'documents_sealed': lambda _conn: None})

    with pytest.raises(ValueError, match='names its restore and gives its proof together'):
        workspaces.candidate('ws-a', **how)


def test_a_memory_only_restore_refuses_while_a_workspace_is_enabled(tmp_path):
    from daecore.retrieval import rebuild
    from daecore.storage.index import generations
    from daecore.workspace.registry import load_registry

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    served = workspaces.served_path()

    with (generations.generation_lease(workspaces.config.index_path),
          pytest.raises(ValueError, match='a memory-only restore requires no enabled workspaces')):
        rebuild.rebuild_index_leased(workspaces.config, load_registry(), restore_memory_only=True)
    assert workspaces.served_path() == served


def test_a_restore_proof_reads_the_documents_the_candidate_sealed_not_a_later_edit(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    read = []

    def proof(conn):
        workspaces.write('ws-a', 'a.md', _note('a.md') + b'Edited after the seal.')
        read.extend(text for _unit, _document, _format, _digest, text in sealed_document_texts(conn))

    candidate, _result = workspaces.candidate('ws-a', cold=True, restore='checkpoint', documents_sealed=proof)

    assert read and not any('Edited after the seal' in text for text in read)
    assert not any('Edited after the seal' in text for text in _texts(candidate, 'docs/a.md'))


def test_a_restore_proof_runs_before_the_memories_it_converges_are_projected(tmp_path, monkeypatch):
    from daecore.testing import crashpoints

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    order = []
    monkeypatch.setattr(crashpoints, 'crashpoint', order.append)

    workspaces.candidate('ws-a', cold=True, restore='checkpoint', documents_sealed=lambda _conn: order.append('proof'))

    assert order.index('proof') < order.index('build-corpus-complete')


def test_a_candidate_whose_documents_changed_after_its_proof_is_not_sealed(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})

    def proof(conn):
        # Another text under the same passage: its id stays, so only the stored values can tell.
        conn.execute('UPDATE chunks SET passage_content_hash_bytes = ? WHERE memory_id IS NULL', (bytes(32),))
        conn.commit()

    with pytest.raises(BuildStateIntegrityError, match='changed after its proof read them'):
        workspaces.candidate('ws-a', cold=True, restore='checkpoint', documents_sealed=proof)


def test_a_restore_proof_refuses_a_candidate_holding_a_file_it_could_not_read(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md')}})
    workspaces.write('ws-a', 'b.md', _note('b.md') + b'edited')

    with held_open(workspaces.roots['ws-a'] / 'docs' / 'b.md'), pytest.raises(ProofIncomplete, match='docs/b.md'):
        workspaces.candidate('ws-a', restore='checkpoint',
                             documents_sealed=lambda conn: list(sealed_document_texts(conn)))


def test_a_restore_proof_refuses_a_candidate_whose_look_could_not_list_a_folder(tmp_path):
    from tests.indexing.test_ledger_publication import _settle_served

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'private/b.md': _note('b.md')}})
    _settle_served(workspaces)
    workspaces.write('ws-a', 'private/c.md', _note('c.md'))

    # Every row is current, but nothing under the folder was seen: a document there could rely on what the restore
    # removes.
    with _unlistable(workspaces.roots['ws-a'] / 'docs' / 'private'), \
            pytest.raises(ProofIncomplete, match='ws-a: its last look could not list or examine everything'):
        workspaces.candidate('ws-a', restore='checkpoint',
                             documents_sealed=lambda conn: list(sealed_document_texts(conn)))
