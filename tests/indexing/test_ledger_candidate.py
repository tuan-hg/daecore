"""A private candidate built on the file ledger: what it reads, what it keeps, and what it refuses."""
from __future__ import annotations

import hashlib
import json
import re
from contextlib import closing, contextmanager, nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from daecore.config import load_authority_document, load_config, resolve_workspace_policy
from daecore.memory.projection_outbox import IndexQueryWithdrawalJournal
from daecore.retrieval import embedders, rebuild
from daecore.retrieval.build import candidate_seal, global_build, state
from daecore.retrieval.build.candidate_start import CandidateRequest, CannotContinue
from daecore.retrieval.build.ledger_candidate import build_ledger_candidate
from daecore.retrieval.build.loss_checks import LossNotProven
from daecore.retrieval.build.state import BuildStateIntegrityError
from daecore.retrieval.build.workspaces import CandidateWorkspace
from daecore.storage.index import (
    chunk_projection,
    connections,
    file_ledger,
    index_copy,
    lexical,
    metadata,
    vector_encoding,
)
from daecore.storage.index.generations import candidates, publication
from daecore.storage.index.payloads import hydrate_text_rows
from daecore.storage.index.schema import digest_column
from daecore.workspace.registry import WorkspaceEntry, load_registry
from tests._helpers.earlier_words import earlier_word_rule, forget_word_rule, held_and_wanted_words
from tests._helpers.held_files import held_open
from tests._helpers.workspace_registry import register_workspace
from tests.indexing.build.equivalence import assert_semantic_equivalent

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')

_NOW = datetime(2026, 11, 25, 12, 0, tzinfo=UTC)
_DOCS = '[[workspace."{id}".sources]]\nname = "docs"\npath = "docs"\nfiles = ["*"]\n'


def _note(name: str) -> bytes:
    return f'# {name}\n\nThe {name} note records a decision and the reason for it, for a person to read.\n'.encode()


def _vector(text: str) -> np.ndarray:
    """A vector that depends on the text alone, so reusing one for another text would show."""
    seed = int.from_bytes(hashlib.sha256(text.encode('utf-8')).digest()[:8], 'little')
    return np.random.default_rng(seed).standard_normal(768).astype(np.float32)


class _Embedder:
    def __init__(self):
        self.texts: list[str] = []

    def embed(self, texts, batch_size=None):
        texts = list(texts)
        self.texts.extend(texts)
        return [_vector(text) for text in texts]

    def close(self):
        """No native model allocation to release."""


class _Workspaces:
    """Registered workspaces whose declared source takes every file under docs/, built once by a full build."""

    def __init__(self, tmp_path: Path, files: dict[str, dict[str, bytes]]):
        from tests._authority_fixtures import sync_authority_with_registry

        self.tmp_path = tmp_path
        self.roots = {}
        for workspace_id, contents in files.items():
            root = self.roots[workspace_id] = tmp_path / workspace_id
            (root / 'docs').mkdir(parents=True)
            for name, data in contents.items():
                (root / 'docs' / name).parent.mkdir(parents=True, exist_ok=True)
                (root / 'docs' / name).write_bytes(data)
            register_workspace(WorkspaceEntry(workspace_id, workspace_id, str(root),
                                              added_at='2026-11-25T00:00:00Z'))
        sync_authority_with_registry({workspace_id: _DOCS.format(id=workspace_id) for workspace_id in files})
        self.full_build()
        self.embedded: list[str] = []
        self.built = 0

    @property
    def config(self):
        return load_config(repo_root=next(iter(self.roots.values())))

    def full_build(self, *, cold: bool = False) -> dict:
        with mock.patch.object(embedders, 'make_embedder', return_value=_Embedder()):
            return rebuild.build_global_index(self.config, load_registry(), cold=cold)

    def served_path(self) -> Path:
        return global_build.resolve_rebuild_source(self.config.index_path)[0]

    def workspace(self, workspace_id: str) -> CandidateWorkspace:
        config = self.config
        entry = load_registry().get(workspace_id)
        return CandidateWorkspace.from_policy(config, entry, resolve_workspace_policy(load_authority_document(), workspace_id))

    def embed(self, chunks: list[dict]) -> dict[str, bytes]:
        self.embedded.extend(chunk['content'] for chunk in chunks)
        return {chunk_projection.resolve_chunk_id(chunk, workspace_id=str(chunk['workspace_id'])):
                vector_encoding.pack_embedding(_vector(chunk['content'])) for chunk in chunks}

    def candidate(self, *workspace_ids: str, prepared: tuple[CandidateWorkspace, ...] = (),
                  cold: bool = False, approvals=None, restore=None, documents_sealed=None,
                  root_config=None, scope=None) -> tuple[Path, dict]:
        """Build a candidate for the named workspaces, resolved now, or for workspaces resolved earlier, and return
        a copy of it. ``memory_embedded`` then holds the texts it embedded for memories, and ``target`` the
        candidate itself, which a build that stops leaves in place.

        An unpublished candidate sits at the next generation's path, which the next build reserves and clears, so
        the tests read a copy that no later build can replace.
        """
        self.target = candidates.begin_generation(self.config.index_path)
        return self._build(prepared or tuple(self.workspace(workspace_id) for workspace_id in workspace_ids),
                           cold=cold, adopted=False, approvals=approvals, restore=restore,
                           documents_sealed=documents_sealed, root_config=root_config, scope=scope)

    def resume(self, *workspace_ids: str, prepared: tuple[CandidateWorkspace, ...] = (),
               cold: bool = False, root_config=None, scope=None) -> tuple[Path, dict]:
        """Continue the candidate an earlier build left at ``target``, for the named workspaces resolved now or for
        workspaces resolved earlier, and return a copy of it."""
        return self._build(prepared or tuple(self.workspace(workspace_id) for workspace_id in workspace_ids),
                           cold=cold, adopted=True, root_config=root_config, scope=scope)

    def _build(self, workspaces: tuple[CandidateWorkspace, ...], *, cold: bool, adopted: bool,
               approvals=None, restore=None, documents_sealed=None, root_config=None, scope=None) -> tuple[Path, dict]:
        memory_embedder = _Embedder()
        self.memory_embedded = memory_embedder.texts
        with mock.patch.object(embedders, 'make_embedder', return_value=_Embedder()):
            request = CandidateRequest(workspaces, self.served_path(), reuse_inference_artifacts=not cold,
                                       approvals=approvals or {}, restore=restore, scope=scope)
            result = build_ledger_candidate(
                root_config or self.config, request, candidate_path=self.target, embed=self.embed,
                embedder=memory_embedder, now=_NOW, adopted=adopted, documents_sealed=documents_sealed)
        self.built += 1
        kept = self.tmp_path / f'candidate-{self.built}-{self.target.name}'
        index_copy.copy_index(self.target, kept)
        return kept, result

    def add(self, workspace_id: str, files: dict[str, bytes]) -> None:
        """Register another workspace after the index was built, so the index holds nothing of it yet."""
        from tests._authority_fixtures import sync_authority_with_registry

        root = self.roots[workspace_id] = self.tmp_path / workspace_id
        for name, data in files.items():
            (root / 'docs' / name).parent.mkdir(parents=True, exist_ok=True)
            (root / 'docs' / name).write_bytes(data)
        register_workspace(WorkspaceEntry(workspace_id, workspace_id, str(root), added_at='2026-11-25T00:00:00Z'))
        sync_authority_with_registry({known: _DOCS.format(id=known) for known in self.roots})

    def write(self, workspace_id: str, name: str, data: bytes) -> None:
        (self.roots[workspace_id] / 'docs' / name).write_bytes(data)


def _rows(path: Path, workspace_id: str) -> dict:
    """Everything a generation holds for one workspace's files: passage rows, ledger rows, its ledger record and
    the source metadata pinned to the generation."""
    with closing(connections.open_db(path)) as conn:
        return {
            'chunks': sorted(tuple(row) for row in conn.execute(
                'SELECT * FROM chunks WHERE workspace_id = ? AND memory_id IS NULL', (workspace_id,))),
            'ledger': file_ledger.read_files(conn, workspace_id),
            'record': file_ledger.read_workspace(conn, workspace_id),
        }


def _passage_ids(path: Path, workspace_id: str, source_path: str | None = None) -> set[str]:
    with closing(connections.open_db(path)) as conn:
        return {str(row[0]) for row in conn.execute(
            'SELECT id FROM chunks WHERE workspace_id = ? AND memory_id IS NULL AND (? IS NULL OR source_path = ?)',
            (workspace_id, source_path, source_path))}


def _sources(path: Path, passage_ids: set[str]) -> set[str]:
    with closing(connections.open_db(path)) as conn:
        return {str(row[1]) for row in conn.execute('SELECT id, source FROM chunks') if row[0] in passage_ids}


def test_a_ledger_candidate_holds_what_a_full_build_of_the_same_files_holds(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in ('a.md', 'b.md', 'c.md')}})
    workspaces.write('ws-a', 'a.md', _note('a.md') + b'\n## Later\n\nA section added after the first build.\n')
    workspaces.write('ws-a', 'new.md', _note('new.md'))
    (workspaces.roots['ws-a'] / 'docs' / 'b.md').unlink()
    # Outside the declared folder, so discovery takes it.
    (workspaces.roots['ws-a'] / 'notes').mkdir()
    (workspaces.roots['ws-a'] / 'notes' / 'plan.md').write_bytes(_note('plan.md'))

    candidate, result = workspaces.candidate('ws-a')
    workspaces.full_build()

    # A full reread and a candidate that read just the changes store the same source on the same passages.
    discovered = _passage_ids(candidate, 'ws-a', 'notes/plan.md')
    assert discovered and _sources(candidate, discovered) == {'discovered'}
    assert _sources(workspaces.served_path(), discovered) == {'discovered'}
    assert_semantic_equivalent(candidate, workspaces.served_path(), exact_vector_ids=frozenset(_passage_ids(candidate, 'ws-a')))
    assert result['embedded'] == len(workspaces.embedded) > 0
    assert all('b.md' not in text for text in workspaces.embedded)


def test_an_unchanged_workspace_reads_embeds_and_splits_nothing(tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in ('a.md', 'b.md')}})
    monkeypatch.setattr(lexical, 'recut', None)  # Words this version split stay as they are.

    candidate, result = workspaces.candidate('ws-a')

    assert (result['embedded'], workspaces.embedded) == (0, [])
    assert_semantic_equivalent(candidate, workspaces.served_path())


def test_a_passage_the_copy_holds_without_a_vector_gets_one(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in ('a.md', 'b.md')}})
    with closing(connections.open_db(workspaces.served_path())) as conn:
        # As an older per-file update could leave a passage: bound to its text, which has no vector.
        atom = conn.execute(
            "SELECT r.atom_id FROM chunks c JOIN chunk_search_atoms r ON r.chunk_id = c.id "
            "WHERE c.source_path = 'docs/a.md'").fetchone()[0]
        conn.execute('DELETE FROM vec_chunks WHERE rowid = ?', (atom,))
        conn.execute('DELETE FROM vec_codes WHERE rowid = ?', (atom,))
        conn.commit()

    candidate, result = workspaces.candidate('ws-a')

    # Nothing changed on disk, so no file is read; the one passage without a vector is embedded as a full build would.
    assert (workspaces.embedded, result['embedded']) == ([], 1)
    with closing(connections.open_db(candidate)) as conn:
        vectorless = conn.execute(
            'SELECT COUNT(*) FROM chunks c JOIN chunk_search_atoms r ON r.chunk_id = c.id '
            'LEFT JOIN vec_chunks v ON v.rowid = r.atom_id WHERE c.memory_id IS NULL AND v.rowid IS NULL').fetchone()[0]
    assert vectorless == 0


@pytest.mark.parametrize('cold', [False, True], ids=['a copy', 'an empty start'])
def test_only_a_build_that_reads_every_file_replaces_the_reader_rules_stamp(tmp_path, cold):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    with closing(connections.open_db(workspaces.served_path())) as conn:
        current = metadata.get_meta(conn, 'reader_contract_version')
        # Rules some files not read since would still carry: a build that reads only what changed cannot replace them.
        metadata.set_meta(conn, 'reader_contract_version', 'older')
        conn.commit()

    candidate, _result = workspaces.candidate('ws-a', cold=cold)

    with closing(connections.open_db(candidate)) as conn:
        assert metadata.get_meta(conn, 'reader_contract_version') == (current if cold else 'older')


def test_a_deleted_files_passages_are_journaled_for_the_memory_service_to_drop(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in ('a.md', 'b.md')}})
    held = _passage_ids(workspaces.served_path(), 'ws-a', 'docs/b.md')
    (workspaces.roots['ws-a'] / 'docs' / 'b.md').unlink()

    candidate, _result = workspaces.candidate('ws-a')

    assert held and not _passage_ids(candidate, 'ws-a') & held
    pending = IndexQueryWithdrawalJournal(candidate).pending()
    assert {result_id for item in pending for result_id in item.result_ids} == held


def test_a_workspace_outside_the_build_keeps_what_the_served_generation_holds(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    before = _rows(workspaces.served_path(), 'ws-b')
    workspaces.write('ws-a', 'a.md', _note('a.md') + b'edited')
    workspaces.write('ws-b', 'b.md', _note('b.md') + b'edited')

    candidate, _result = workspaces.candidate('ws-a')

    assert _rows(candidate, 'ws-b') == before
    assert _rows(candidate, 'ws-a')['ledger']['docs/a.md'].verdict_fingerprint == hashlib.sha256(
        _note('a.md') + b'edited').hexdigest()


def _texts(path: Path, source_path: str | None = None) -> list[str]:
    """The exact text of every document passage a generation holds, or of one file's passages."""
    with closing(connections.open_db(path)) as conn:
        return sorted(row['content'] for row in hydrate_text_rows(conn, conn.execute(
            'SELECT content_ref FROM chunks WHERE memory_id IS NULL AND (? IS NULL OR source_path = ?)',
            (source_path, source_path)).fetchall()))


@pytest.mark.parametrize(('key', 'reason', 'lends'), [
    ('schema_version', 'another layout', True),
    ('search_scope_code_atom', 'another embedding contract', True),
    ('embedder_max_seq', 'another embedding contract', False),
    ('passage_total_tokens', 'other passage or document rules: passage_total_tokens', True),
])
def test_a_served_generation_built_under_other_rules_starts_an_empty_candidate_that_reads_every_file(
        tmp_path, key, reason, lends):
    from daecore.memory.store import MemoryStore

    sections = _note('c.md') + b'\n## One\n\nThe first section of c.md.\n\n## Two\n\nThe second section of c.md.\n'
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'c.md': sections},
                                        'ws-b': {'b.md': _note('b.md')}})
    memory = 'Remember the reason for each release decision.'
    MemoryStore(workspaces.config).remember(memory)
    workspaces.full_build()
    # A section no build before this one embedded, beside sections the predecessor holds vectors for.
    workspaces.write('ws-a', 'c.md', sections + b'\n## Three\n\nThe third section of c.md.\n')
    with closing(connections.open_db(workspaces.served_path())) as conn:
        if key == 'schema_version':
            # Layout 39 predates both the file ledger and the keyword completion index.
            metadata.set_meta(conn, key, '39')
            conn.execute('DROP TABLE ledger_files')
            conn.execute('DROP TABLE ledger_workspaces')
            conn.execute('DROP INDEX lexical_file_completion')
        elif key == 'search_scope_code_atom':
            # A copy needs the scope partitions intact. Neither corpus nor memory lending reads their index.
            conn.execute('DROP INDEX search_scope_code_atom')
        else:
            metadata.set_meta(conn, key, '1')
        conn.commit()

    candidate, result = workspaces.candidate('ws-a', 'ws-b')
    workspaces.full_build()

    assert (result['start'], result['outcomes']) == ('fresh', {'ws-a': 'settled', 'ws-b': 'settled'})
    assert reason in result['start_reason']
    # Every file is read; only a text whose vector the predecessor cannot lend reaches the model.
    texts = _texts(candidate)
    embedded = [text for text in texts if 'third section' in text] if lends else texts
    assert sorted(workspaces.embedded) == embedded
    assert (result['embedded'], result['cached']) == (len(embedded), len(texts) - len(embedded))
    assert result['memory_rows'] == 1
    assert workspaces.memory_embedded == ([] if lends else [memory])
    assert_semantic_equivalent(candidate, workspaces.served_path(),
                               exact_vector_ids=frozenset(_passage_ids(candidate, 'ws-a') | _passage_ids(candidate, 'ws-b')))


def test_a_text_the_predecessor_holds_without_a_vector_is_embedded_by_an_empty_candidate(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in ('a.md', 'b.md')}})
    with closing(connections.open_db(workspaces.served_path())) as conn:
        # As an older per-file update could leave a passage: bound to its text, which has no vector.
        atom = conn.execute(
            "SELECT r.atom_id FROM chunks c JOIN chunk_search_atoms r ON r.chunk_id = c.id "
            "WHERE c.source_path = 'docs/a.md'").fetchone()[0]
        conn.execute('DELETE FROM vec_chunks WHERE rowid = ?', (atom,))
        conn.execute('DELETE FROM vec_codes WHERE rowid = ?', (atom,))
        metadata.set_meta(conn, 'passage_total_tokens', '1')
        conn.commit()

    candidate, result = workspaces.candidate('ws-a')

    assert result['start'] == 'fresh'
    assert workspaces.embedded == _texts(candidate, 'docs/a.md')


def test_a_cold_candidate_embeds_every_passage_and_memory_as_a_cold_full_build_does(tmp_path):
    from daecore.memory.store import MemoryStore

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    memory = 'Durable note: webhook retries need idempotency keys to avoid duplicate ledger writes.'
    MemoryStore(workspaces.config).remember(memory)
    workspaces.full_build()

    candidate, result = workspaces.candidate('ws-a', 'ws-b', cold=True)
    workspaces.full_build(cold=True)

    assert (result['start'], result['start_reason']) == ('cold', None)
    assert sorted(workspaces.embedded) == _texts(candidate)
    assert memory in workspaces.memory_embedded
    assert_semantic_equivalent(candidate, workspaces.served_path(),
                               exact_vector_ids=frozenset(_passage_ids(candidate, 'ws-a') | _passage_ids(candidate, 'ws-b')))


@pytest.mark.parametrize('start', ['fresh', 'cold'])
@pytest.mark.parametrize('how', ['unavailable', 'unlistable'])
def test_an_empty_candidate_refuses_a_workspace_it_cannot_read_before_reading_any_file(tmp_path, start, how):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    if start == 'fresh':
        with closing(connections.open_db(workspaces.served_path())) as conn:
            metadata.set_meta(conn, 'passage_total_tokens', '1')
            conn.commit()
    if how == 'unavailable':
        workspaces.roots['ws-b'].rename(tmp_path / 'ws-b-away')
        unreadable = nullcontext()
    else:
        unreadable = _unlistable(workspaces.roots['ws-b'])

    with unreadable, pytest.raises(LossNotProven, match='ws-b'):
        workspaces.candidate('ws-a', 'ws-b', cold=start == 'cold')

    assert workspaces.embedded == []


def test_the_operator_can_let_an_empty_candidate_drop_a_workspace_it_cannot_read(tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    workspaces.roots['ws-b'].rename(tmp_path / 'ws-b-away')
    monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')

    candidate, result = workspaces.candidate('ws-a', 'ws-b', cold=True)

    assert (result['outcomes'], result['dropped']) == ({'ws-a': 'settled', 'ws-b': 'unavailable'},
                                                       ['ws-b (unavailable)'])
    assert _passage_ids(candidate, 'ws-a') and not _passage_ids(candidate, 'ws-b')


@pytest.mark.parametrize('allowed', [False, True], ids=['refused', 'allowed by the operator'])
def test_an_empty_candidate_does_not_drop_a_served_workspace_the_build_leaves_out(tmp_path, monkeypatch, allowed):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    if not allowed:
        with pytest.raises(LossNotProven, match='ws-b is not part of this build'):
            workspaces.candidate('ws-a', cold=True)
        return
    monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')

    candidate, result = workspaces.candidate('ws-a', cold=True)

    assert result['dropped'] == ['ws-b (not in this build)']
    assert _passage_ids(candidate, 'ws-a') and not _passage_ids(candidate, 'ws-b')


def test_an_empty_candidate_does_not_drop_a_served_workspace_that_holds_no_passages(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'empty.md': b' \n'}})
    # The served generation holds only the record of a file it left out for this workspace.
    served = _rows(workspaces.served_path(), 'ws-b')
    assert not served['chunks'] and served['ledger']['docs/empty.md'].verdict == 'left_out'

    with pytest.raises(LossNotProven, match='ws-b is not part of this build'):
        workspaces.candidate('ws-a', cold=True)


def test_an_empty_candidate_finds_the_workspaces_a_generation_without_a_file_ledger_serves(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    with closing(connections.open_db(workspaces.served_path())) as conn:
        # As an index written before the file ledger existed holds them: by its passages alone.
        metadata.set_meta(conn, 'schema_version', '1')
        conn.execute('DROP TABLE ledger_files')
        conn.execute('DROP TABLE ledger_workspaces')
        conn.commit()

    with pytest.raises(LossNotProven, match='ws-b is not part of this build'):
        workspaces.candidate('ws-a', cold=True)


def test_a_write_to_the_served_generation_while_a_copy_builds_does_not_fail_a_kept_workspace(tmp_path, monkeypatch):
    from daecore.retrieval import sweep
    from daecore.retrieval.build import settling

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    served = workspaces.served_path()
    copied = _rows(served, 'ws-b')
    real = settling.settle_candidate

    def settle(*args, **kwargs):
        result = real(*args, **kwargs)
        # As lost watcher events would while the build runs: the served generation now owes ws-b a sweep.
        with closing(connections.open_db(served)) as conn:
            sweep.owe_sweep(conn, 'ws-b', 'events were lost', _NOW)
            conn.commit()
        return result

    monkeypatch.setattr(settling, 'settle_candidate', settle)
    candidate, result = workspaces.candidate('ws-a')

    assert result['start'] == 'copy'
    # The copy keeps ws-b as it was copied; the served generation's later request is handed over at publication.
    assert _rows(served, 'ws-b')['record'] != copied['record']
    assert _rows(candidate, 'ws-b') == copied


_DOCS_AND_DATA = ('[[workspace."ws-a".sources]]\nname = "docs"\npath = "docs"\nfiles = ["*.md"]\n\n'
                  '[[workspace."ws-a".sources]]\nname = "data"\npath = "data"\nfiles = ["*.csv"]\n')
# What an empty candidate cannot see of what the generation before it serves, and why it is not proven gone.
_UNSEEN = {
    'a folder it cannot list': ('docs/private/b.md', 'a folder above it could not be listed'),
    'a declaration that now matches nothing': ('data/rows.csv', "declaration 'data' held passages and now matches "
                                                                'nothing'),
    'more than ten files gone at once': ('docs/n0.md', 'the workspace lost all of its 12 files at once'),
    'a file it cannot read': ('docs/private/b.md', 'could not be read'),
}


def _unseen(tmp_path, case: str):
    """A workspace built once, then changed so an empty candidate cannot see part of what it served."""
    from tests._authority_fixtures import sync_authority_with_registry

    many = case == 'more than ten files gone at once'
    files = {f'n{i}.md': _note(f'n{i}.md') for i in range(12)} if many else {'a.md': _note('a.md'),
                                                                               'private/b.md': _note('b.md')}
    workspaces = _Workspaces(tmp_path, {'ws-a': files})
    root = workspaces.roots['ws-a']
    if case == 'a declaration that now matches nothing':
        (root / 'data').mkdir()
        (root / 'data' / 'rows.csv').write_bytes(_ROWS)
        sync_authority_with_registry({'ws-a': _DOCS_AND_DATA})
        workspaces.full_build()
        (root / 'data' / 'rows.csv').unlink()
    elif many:
        for path in (root / 'docs').iterdir():
            path.unlink()
    unseen = nullcontext()
    if case == 'a folder it cannot list':
        unseen = _unlistable(root / 'docs' / 'private')
    elif case == 'a file it cannot read':
        unseen = held_open(root / 'docs' / 'private' / 'b.md')
    return workspaces, unseen


@pytest.mark.parametrize('case', list(_UNSEEN))
def test_an_empty_candidate_refuses_to_drop_what_it_could_not_see(tmp_path, case):
    workspaces, unseen = _unseen(tmp_path, case)
    key, why = _UNSEEN[case]

    with unseen, pytest.raises(LossNotProven, match=re.escape(f'ws-a: {key} ({why})')):
        workspaces.candidate('ws-a', cold=True)


@pytest.mark.parametrize('case', list(_UNSEEN))
def test_the_operator_can_let_an_empty_candidate_drop_what_it_could_not_see(tmp_path, monkeypatch, case):
    workspaces, unseen = _unseen(tmp_path, case)
    key, why = _UNSEEN[case]
    monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')

    with unseen:
        candidate, result = workspaces.candidate('ws-a', cold=True)

    assert f'ws-a: {key} ({why})' in result['dropped']
    assert not _passage_ids(candidate, 'ws-a', key)


@pytest.mark.parametrize('change', ['deleted', 'emptied'])
def test_an_empty_candidate_drops_a_file_proven_to_have_no_passages_without_refusing(tmp_path, change):
    workspaces = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in ('a.md', 'b.md')}})
    if change == 'deleted':
        (workspaces.roots['ws-a'] / 'docs' / 'b.md').unlink()
    else:
        workspaces.write('ws-a', 'b.md', b'')

    candidate, result = workspaces.candidate('ws-a', cold=True)

    assert result['dropped'] == []
    assert _passage_ids(candidate, 'ws-a', 'docs/a.md') and not _passage_ids(candidate, 'ws-a', 'docs/b.md')


def test_an_empty_candidate_publishes_everything_else_around_a_new_file_it_cannot_read(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    # The generation before it never served this file, so leaving it unread drops nothing.
    workspaces.write('ws-a', 'new.md', _note('new.md'))

    with held_open(workspaces.roots['ws-a'] / 'docs' / 'new.md'):
        candidate, result = workspaces.candidate('ws-a', cold=True)

    assert result['dropped'] == []
    assert _passage_ids(candidate, 'ws-a', 'docs/a.md') and not _passage_ids(candidate, 'ws-a', 'docs/new.md')
    row = _rows(candidate, 'ws-a')['ledger']['docs/new.md']
    assert (row.verdict, row.attempt_cause) == (None, 'input_unreadable')


def _history(path: Path, source_path: str) -> dict:
    """What a generation inherits for one file from the builds before it, which the semantic comparison leaves out:
    each passage's revision occurrence, result target and first-seen time, and the document's first-indexed date."""
    with closing(connections.open_db(path)) as conn:
        return {
            'passages': sorted(tuple(row) for row in conn.execute(
                f'SELECT id, {digest_column("revision_occurrence_id")}, {digest_column("qrel_target_id")}, '
                'updated_at FROM chunks '
                'WHERE memory_id IS NULL AND source_path = ?', (source_path,))),
            'documents': sorted(tuple(row) for row in conn.execute(
                "SELECT workspace_id, first_indexed_at FROM documents WHERE origin = 'corpus' AND source_path = ?",
                (source_path,))),
        }


@pytest.mark.parametrize('cold', [False, True], ids=['a fresh start', 'a cold start'])
def test_an_empty_candidate_keeps_an_unchanged_files_history_as_a_copy_does(tmp_path, cold):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md')}})
    inherited = _history(workspaces.served_path(), 'docs/a.md')
    workspaces.write('ws-a', 'b.md', _note('b.md') + b'edited')
    copy, _result = workspaces.candidate('ws-a')
    if not cold:
        with closing(connections.open_db(workspaces.served_path())) as conn:
            metadata.set_meta(conn, 'passage_total_tokens', '1')
            conn.commit()

    empty, result = workspaces.candidate('ws-a', cold=cold)
    workspaces.full_build(cold=cold)

    assert result['start'] == ('cold' if cold else 'fresh')
    assert inherited['passages'] and inherited['documents']
    assert _history(copy, 'docs/a.md') == _history(empty, 'docs/a.md') == inherited
    # The full build inherits the same history from the generation before it.
    assert _history(workspaces.served_path(), 'docs/a.md') == inherited


_ROWS = b'name,value\nalpha,the first row of the table\nbeta,the second row of the table\n'
# One file two declarations select and cut differently, a row a passage and two rows a passage, beside notes.
_TWO_CUTS = ('[[workspace."ws-a".sources]]\nname = "one"\npath = "docs"\nfiles = ["rows.csv"]\n'
             '[workspace."ws-a".sources.parser_options]\ncsv_rows_per_chunk = 1\n\n'
             '[[workspace."ws-a".sources]]\nname = "two"\npath = "docs"\nfiles = ["*.csv"]\n'
             '[workspace."ws-a".sources.parser_options]\ncsv_rows_per_chunk = 2\n\n'
             '[[workspace."ws-a".sources]]\nname = "notes"\npath = "docs"\nfiles = ["*.md"]\n')


def _passages_by_source(path: Path, source_path: str) -> dict[str, int]:
    with closing(connections.open_db(path)) as conn:
        return dict(conn.execute('SELECT source, COUNT(*) FROM chunks WHERE memory_id IS NULL AND source_path = ? '
                                 'GROUP BY source', (source_path,)).fetchall())


@pytest.mark.parametrize('start', ['copy', 'cold', 'fresh'])
def test_a_file_the_predecessor_stored_under_two_declarations_is_read_once_under_its_first(tmp_path, monkeypatch,
                                                                                          start):
    from daecore.documents.readers import file_reader
    from daecore.inference.passage_geometry import passage_geometry_for_config
    from daecore.retrieval import file_ingest
    from tests._authority_fixtures import sync_authority_with_registry

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'rows.csv': _ROWS}})
    sync_authority_with_registry({'ws-a': _TWO_CUTS})
    workspaces.full_build()
    # Seed the other cut in the predecessor. A current build creates only the winning owner's cut.
    workspace = workspaces.workspace('ws-a')
    source = next(source for source in workspace.policy.sources if source.name == 'two')
    key = 'docs/rows.csv'
    read = file_ingest.packed_files.read_file(
        file_reader(key, declared=True), workspace.root / key, size=len(_ROWS),
        sha256=hashlib.sha256(_ROWS).hexdigest(), source=source, source_path=key, workspace_id='ws-a',
        geometry=passage_geometry_for_config(workspace.config))
    with closing(connections.open_db(workspaces.served_path())) as conn:
        corpus = file_ingest.CorpusPass.for_file(conn, workspace_id='ws-a', source_path=key, at=_NOW.timestamp())
        passages, _document = file_ingest.packed_files.stored_file(workspace.config, source, read, corpus=corpus,
                                                                   workspace_id='ws-a', source_path=key)
        for chunk in passages:
            chunk_projection.insert_chunk(conn, chunk=chunk, embedding=_vector(chunk['content']).tolist(),
                                          now_epoch=int(_NOW.timestamp()))
        conn.commit()
    assert _passages_by_source(workspaces.served_path(), 'docs/rows.csv') == {'one': 2, 'two': 1}
    inherited = _history(workspaces.served_path(), 'docs/a.md')
    if start == 'fresh':
        with closing(connections.open_db(workspaces.served_path())) as conn:
            metadata.set_meta(conn, 'schema_version', '1')
            conn.execute('DROP TABLE ledger_files')
            conn.execute('DROP TABLE ledger_workspaces')
            conn.commit()
    rows = _ROWS + (b'gamma,a third row\n' if start == 'copy' else b'')
    workspaces.write('ws-a', 'rows.csv', rows)
    reads = []
    read_file = file_ingest.packed_files.read_file

    def counted(reader, copy, **kwargs):
        reads.append((kwargs['source_path'], kwargs['source'].name))
        return read_file(reader, copy, **kwargs)

    monkeypatch.setattr(file_ingest.packed_files, 'read_file', counted)
    candidate, result = workspaces.candidate('ws-a', cold=start == 'cold')

    # The file is read once, under its first declaration, not once per declaration with one result discarded.
    assert [source for path, source in reads if path == key] == ['one']
    assert result['start'] == start
    if start == 'fresh':
        assert workspaces.embedded == []
    # Neither earlier revision is the file's history, so its passages start a new one.
    assert _passages_by_source(candidate, 'docs/rows.csv') == {'one': rows.count(b'\n') - 1}
    assert _history(candidate, 'docs/a.md') == inherited


def test_how_a_candidate_starts_is_part_of_what_it_is_built_from(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})

    bases = []
    for cold in (False, True):
        candidate, _result = workspaces.candidate('ws-a', cold=cold)
        with closing(connections.open_db(candidate)) as conn:
            bases.append(candidate_seal.read_finalized_build_receipt(conn).source_revision_sha256)

    # A build resumed from this basis must not take a cold candidate for a copy, or a copy for a cold one.
    assert bases[0] != bases[1]


_NEW_OPTIONS = '[workspace."{id}".sources.parser_options]\ncsv_rows_per_chunk = 2\n'


def _change_policy(workspace_id: str) -> None:
    from tests._authority_fixtures import sync_authority_with_registry

    sync_authority_with_registry({workspace_id: _DOCS.format(id=workspace_id) + _NEW_OPTIONS.format(id=workspace_id)})


@contextmanager
def _unlistable(folder: Path):
    from daecore import filesystem_walk
    from daecore.filesystem_walk import logical_path

    real, blocked = filesystem_walk.os.scandir, folder.resolve()

    def scandir(path):
        # Outside Windows, deleting a folder tree lists open folders by number.
        if not isinstance(path, int) and logical_path(path) == blocked:
            raise PermissionError(13, 'denied', str(path))
        return real(path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(filesystem_walk.os, 'scandir', scandir)
        yield


def test_a_policy_change_is_applied_before_the_files_are_brought_up_to_date(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in ('a.md', 'b.md')}})
    workspaces.write('ws-a', 'a.md', _note('a.md') + b'edited')
    _change_policy('ws-a')
    policy = resolve_workspace_policy(load_authority_document(), 'ws-a')

    candidate, result = workspaces.candidate('ws-a')
    workspaces.full_build()

    assert result['outcomes'] == {'ws-a': 'settled'}
    rows = _rows(candidate, 'ws-a')
    assert (rows['record'].policy_sha256, rows['record'].policy_owed) == (policy.policy_hash, None)
    # Every file is read again under the new options, and its vectors are reused by text.
    assert {row.stored_parser_options for row in rows['ledger'].values()} == {'{"csv_rows_per_chunk":2}'}
    assert_semantic_equivalent(candidate, workspaces.served_path(),
                               exact_vector_ids=frozenset(_passage_ids(candidate, 'ws-a')))


@pytest.mark.parametrize('scope', [None, 'ws-a'])
def test_a_warm_build_applies_policy_beside_an_unlisted_folder(tmp_path, scope):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'private/b.md': _note('b.md')}})
    before = _rows(workspaces.served_path(), 'ws-a')
    workspaces.write('ws-a', 'a.md', _note('a.md') + b'edited')
    _change_policy('ws-a')
    policy = resolve_workspace_policy(load_authority_document(), 'ws-a')

    with _unlistable(workspaces.roots['ws-a'] / 'docs' / 'private'):
        candidate, result = workspaces.candidate('ws-a', scope=scope)

    assert result['outcomes'] == {'ws-a': 'settled'}
    rows = _rows(candidate, 'ws-a')
    assert rows['ledger']['docs/private/b.md'] == before['ledger']['docs/private/b.md']
    assert rows['ledger']['docs/a.md'].verdict_fingerprint != before['ledger']['docs/a.md'].verdict_fingerprint
    assert (rows['record'].policy_sha256, rows['record'].policy_owed) == (policy.policy_hash, None)


@pytest.mark.parametrize('waiting', [False, True], ids=['refused', 'waiting'])
def test_an_empty_build_cannot_drop_a_hidden_file_with_no_passages(tmp_path, waiting):
    work = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    folder = work.roots['ws-a'] / 'docs' / 'private'
    folder.mkdir()
    (folder / 'b.md').write_bytes(b'   ')
    key = 'docs/private/b.md'
    with closing(connections.open_db(work.served_path())) as conn:
        row = file_ledger.LedgerFile('ws-a', key, 'declared', 'docs')
        row = (replace(row, pending='read', queued_at='2026-11-27T00:00:00Z') if waiting else
               replace(row, verdict='left_out', reason='empty', verdict_reader='text'))
        file_ledger.write_files(conn, [row])
        conn.commit()
    with _unlistable(folder), pytest.raises(LossNotProven, match=key):
        work.candidate('ws-a', cold=True)


@pytest.mark.parametrize('goes', ['before the build resolves it', 'after the build resolves it'])
def test_a_workspace_whose_folder_is_unavailable_keeps_its_rows(tmp_path, goes):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    before = _rows(workspaces.served_path(), 'ws-b')
    workspaces.write('ws-a', 'a.md', _note('a.md') + b'edited')
    prepared = ()
    if goes == 'after the build resolves it':
        prepared = (workspaces.workspace('ws-a'), workspaces.workspace('ws-b'))
    workspaces.roots['ws-b'].rename(tmp_path / 'ws-b-away')

    candidate, result = workspaces.candidate('ws-a', 'ws-b', prepared=prepared)

    assert result['outcomes'] == {'ws-a': 'settled', 'ws-b': 'unavailable'}
    assert _rows(candidate, 'ws-b') == before


def _split_by_an_earlier_version(tmp_path: Path) -> _Workspaces:
    """Two workspaces and a memory whose served index an earlier version built: it holds each run of Chinese
    characters as one word, and does not say so."""
    from daecore.memory.store import MemoryStore

    with earlier_word_rule():
        workspaces = _Workspaces(tmp_path, {
            'ws-a': {'a.md': '# 升级\n\n升级之前请先备份数据库，然后重启服务。\n'.encode()},
            'ws-b': {'b.md': '# 設定\n\nこの設定ファイルを編集すると再起動が必要です。\n'.encode()}})
        MemoryStore(workspaces.config).remember('发布之前请先确认版本说明。')
        workspaces.full_build()
    forget_word_rule(workspaces.served_path())
    held, wanted = held_and_wanted_words(workspaces.served_path())
    assert held != wanted
    return workspaces


@pytest.mark.parametrize('scope', [None, 'ws-a'])
def test_a_copy_splits_all_the_text_an_earlier_version_stored_again_without_its_files(tmp_path, monkeypatch, scope):
    workspaces = _split_by_an_earlier_version(tmp_path)
    before = [_rows(workspaces.served_path(), workspace_id)['chunks'] for workspace_id in ('ws-a', 'ws-b')]
    with closing(connections.open_db(workspaces.served_path())) as conn:
        # A word an earlier rule found in the whole file alone: this version's rule finds none there.
        conn.execute("INSERT INTO document_loose_words SELECT '升级之前', id FROM documents")
        conn.commit()
    workspaces.roots['ws-b'].rename(tmp_path / 'ws-b-away')
    read = _reads(monkeypatch)

    candidate, result = workspaces.candidate(*(('ws-a', 'ws-b') if scope is None else (scope,)), scope=scope)

    assert (result['start'], result['outcomes']['ws-a']) == ('copy', 'settled')
    assert (read, workspaces.embedded, workspaces.memory_embedded) == ([], [], [])
    assert [_rows(candidate, workspace_id)['chunks'] for workspace_id in ('ws-a', 'ws-b')] == before
    held, wanted = held_and_wanted_words(candidate)
    assert held == wanted
    # A word from inside a longer run of each workspace's file, and of the memory.
    assert {'数据', '設定', '版本'} <= held.keys()
    with closing(connections.open_db(candidate)) as conn:
        assert lexical.word_rule_fault(conn) is None
        assert not conn.execute('SELECT word FROM document_loose_words').fetchall()
        candidate_seal.verify_finalized_build_receipt(conn, candidate_seal.read_finalized_build_receipt(conn))


def test_a_stopped_build_keeps_the_words_it_split_again(tmp_path, monkeypatch):
    workspaces = _split_by_an_earlier_version(tmp_path)
    workspaces.write('ws-a', 'a.md', '# 升级\n\n升级之后请先检查日志文件。\n'.encode())
    _stopped(workspaces, monkeypatch, 'ws-a', at='after a file')
    monkeypatch.setattr(lexical, 'recut', None)  # A build that continues does not split them another time.

    resumed, _result = workspaces.resume('ws-a')

    held, wanted = held_and_wanted_words(resumed)
    assert held == wanted and {'日志', '設定', '版本'} <= held.keys()


def test_a_build_an_earlier_version_stopped_is_not_continued_with_other_words(tmp_path, monkeypatch):
    from daecore.retrieval.build.candidate import CandidateCompatibility

    with earlier_word_rule():
        workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
        _stopped(workspaces, monkeypatch, 'ws-a')
        assert _assess_current(workspaces, 'ws-a') is CandidateCompatibility.EXACT

    assert _assess_current(workspaces, 'ws-a') is CandidateCompatibility.REJECT


def test_a_workspace_new_to_the_index_takes_its_files_as_a_full_build_would(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    workspaces.add('ws-c', {name: _note(name) for name in ('c.md', 'd.md')})

    candidate, result = workspaces.candidate('ws-c')
    workspaces.full_build()

    assert result['outcomes'] == {'ws-c': 'settled'}
    record = _rows(candidate, 'ws-c')['record']
    assert (record.policy_sha256, record.walk_complete) == (
        resolve_workspace_policy(load_authority_document(), 'ws-c').policy_hash, True)
    assert_semantic_equivalent(candidate, workspaces.served_path(),
                               exact_vector_ids=frozenset(_passage_ids(candidate, 'ws-c')))


def test_a_new_workspace_takes_what_could_be_listed_and_records_the_folder_it_could_not(tmp_path):
    from tests._authority_fixtures import sync_authority_with_registry

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    workspaces.add('ws-c', {'c.md': _note('c.md'), 'private/d.md': _note('d.md')})
    root = workspaces.roots['ws-c']
    (root / 'other.md').write_bytes(_note('other.md'))
    sync_authority_with_registry({'ws-a': _DOCS.format(id='ws-a'), 'ws-c': '''
[[workspace."ws-c".sources]]
name = "primary"
path = "."
files = ["docs/"]
[[workspace."ws-c".sources]]
name = "guide"
path = "docs/c.md"
[[workspace."ws-c".sources]]
name = "other"
path = "other.md"
[workspace."ws-c".discovery]
enabled = true
'''})

    with _unlistable(root / 'docs' / 'private'):
        workspaces.full_build()

    candidate = workspaces.served_path()
    rows = _rows(candidate, 'ws-c')
    assert {key: (row.verdict, row.lane, row.source_name) for key, row in rows['ledger'].items()} == {
        'docs/c.md': ('indexed', 'declared', 'primary'), 'other.md': ('indexed', 'declared', 'other')}
    assert _passage_ids(candidate, 'ws-c', 'docs/c.md') and not _passage_ids(candidate, 'ws-c', 'docs/private/d.md')
    assert (rows['record'].walk_complete, sorted(rows['record'].listing.since)) == (
        False, ['docs/private'])


def test_a_declaration_with_every_file_under_an_unlisted_child_survives_a_build_and_a_sweep(tmp_path):
    from daecore.retrieval import sweep

    key = 'docs/private/only.md'
    workspaces = _Workspaces(tmp_path, {'ws-a': {'private/only.md': _note('retained')}})
    before = _rows(workspaces.served_path(), 'ws-a')
    assert before['ledger'][key].source_name == 'docs' and before['chunks']
    workspace = workspaces.workspace('ws-a')
    with _unlistable(workspace.root / 'docs/private'):
        workspaces.full_build()
        after_build = _rows(workspaces.served_path(), 'ws-a')
        assert after_build['ledger'] == before['ledger'] and after_build['chunks'] == before['chunks']
        folders = after_build['record'].listing.since
        assert set(folders) == {'docs/private'}
        with closing(connections.open_db(workspaces.served_path())) as conn:
            result = sweep.sweep_workspace(conn, workspace.rules, workspace.survey, now=_NOW)

    assert key in result.unexamined and not result.held and not result.due
    after_sweep = _rows(workspaces.served_path(), 'ws-a')
    assert after_sweep['ledger'] == before['ledger'] and after_sweep['chunks'] == before['chunks']
    assert after_sweep['record'].listing.since == folders


def test_a_new_workspace_whose_root_cannot_be_listed_takes_nothing(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    workspaces.add('ws-c', {'c.md': _note('c.md')})

    with _unlistable(workspaces.roots['ws-c']):
        candidate, result = workspaces.candidate('ws-c')

    assert (result['outcomes'], workspaces.embedded) == ({'ws-c': 'root unlisted'}, [])
    rows = _rows(candidate, 'ws-c')
    assert (rows['chunks'], rows['ledger']) == ([], {})
    assert rows['record'].policy_owed == resolve_workspace_policy(load_authority_document(), 'ws-c').policy_hash


def _damaged_after_settling(monkeypatch, damage) -> None:
    """Let each workspace settle as usual, then damage the candidate before the build checks and seals it."""
    from daecore.retrieval.build import settling

    real = settling.settle_candidate

    def settle(conn, *args, **kwargs):
        result = real(conn, *args, **kwargs)
        damage(conn)
        conn.commit()
        return result

    monkeypatch.setattr(settling, 'settle_candidate', settle)


def test_a_candidate_missing_the_row_of_a_file_still_waiting_is_refused(tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md')}})
    workspaces.write('ws-a', 'b.md', _note('b.md') + b'edited')
    # Held open, its read fails, so its row waits for a retry when the damage takes it.
    _damaged_after_settling(monkeypatch, lambda conn: conn.execute(
        "DELETE FROM ledger_files WHERE workspace_id = 'ws-a' AND source_path = 'docs/b.md' AND pending = 'read'"))

    with held_open(workspaces.roots['ws-a'] / 'docs' / 'b.md'), \
            pytest.raises(BuildStateIntegrityError, match='docs/b.md is selected but has no row'):
        workspaces.candidate('ws-a')


def test_a_candidate_whose_file_has_another_owner_than_the_first_declaration_is_refused(tmp_path, monkeypatch):
    from tests._authority_fixtures import sync_authority_with_registry

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md')}})
    first = '[[workspace."ws-a".sources]]\nname = "first"\npath = "docs"\nfiles = ["a.md"]\n'
    second = '[[workspace."ws-a".sources]]\nname = "second"\npath = "docs"\nfiles = ["*"]\n'
    sync_authority_with_registry({'ws-a': first + second})
    # Row and passages move together to the later declaration, so only the owner the look chose disagrees.
    _damaged_after_settling(monkeypatch, lambda conn: conn.executescript(
        "UPDATE ledger_files SET source_name = 'second', stored_source_name = 'second' "
        "WHERE workspace_id = 'ws-a' AND source_path = 'docs/a.md';"
        "UPDATE chunks SET source = 'second' WHERE workspace_id = 'ws-a' AND source_path = 'docs/a.md';"))

    with pytest.raises(BuildStateIntegrityError, match='docs/a.md is owned by second, not first'):
        workspaces.candidate('ws-a')


@pytest.mark.parametrize(('damage', 'refusal'), [
    ("UPDATE ledger_files SET pending = 'read', queued_at = '2026-11-25T12:00:00+00:00' WHERE workspace_id = 'ws-b'",
     'ws-b was kept as the copy held it, but its rows changed'),
    ("UPDATE ledger_workspaces SET walk_error = 'damaged' WHERE workspace_id = 'ws-b'",
     'ws-b was kept as the copy held it, but its record changed'),
])
def test_a_candidate_that_changed_a_kept_workspace_is_refused(tmp_path, monkeypatch, damage, refusal):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    _damaged_after_settling(monkeypatch, lambda conn: conn.execute(damage))

    with pytest.raises(BuildStateIntegrityError, match=refusal):
        workspaces.candidate('ws-a')


def test_an_owner_that_rests_on_an_earlier_declaration_the_look_could_not_list_is_kept(tmp_path, monkeypatch):
    import os

    from daecore import filesystem_walk
    from tests._authority_fixtures import sync_authority_with_registry

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    root = workspaces.roots['ws-a']
    (root / 'real').mkdir()
    (root / 'real' / 'x.md').write_bytes(_note('x.md'))
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(root / 'real'), str(root / 'docs' / 'linked'))
    else:
        (root / 'docs' / 'linked').symlink_to(root / 'real', target_is_directory=True)
    # The first declaration reaches the file through the link, the second names it.
    sync_authority_with_registry({'ws-a': '[[workspace."ws-a".sources]]\nname = "first"\npath = "docs"\n'
                                          'files = ["linked/x.md"]\n[[workspace."ws-a".sources]]\nname = "second"\n'
                                          'path = "real/x.md"\n'})
    workspaces.full_build()
    real = filesystem_walk.os.scandir

    def scandir(path):
        # The patch reaches every caller of `os.scandir`. Removing the test's folders scans by
        # descriptor on POSIX, and only the walk, which passes a path, is refused.
        if not isinstance(path, int) and os.path.basename(os.fspath(path).rstrip('\\/')) == 'docs':
            raise PermissionError(13, 'denied', os.fspath(path))
        return real(path)

    monkeypatch.setattr(filesystem_walk.os, 'scandir', scandir)

    # Only the second declaration is seen to select the file; the first may still, so its owner stands.
    candidate, result = workspaces.candidate('ws-a')

    assert (result['outcomes'], _rows(candidate, 'ws-a')['ledger']['real/x.md'].source_name) == (
        {'ws-a': 'settled'}, 'first')


@pytest.mark.parametrize(('damage', 'refusal'), [
    ("DELETE FROM chunks WHERE workspace_id = 'ws-a' AND source_path = 'docs/a.md'",
     'docs/a.md has 0 passages, its row records 1'),
    # As many passages as the row records, built under another declaration than the one it records.
    ("UPDATE chunks SET source = 'notes' WHERE workspace_id = 'ws-a' AND source_path = 'docs/a.md'",
     'docs/a.md has passages built under another owner than its row records'),
], ids=['missing', 'another owner'])
def test_a_candidate_whose_passages_disagree_with_their_row_is_refused(tmp_path, monkeypatch, damage, refusal):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md')}})
    _damaged_after_settling(monkeypatch, lambda conn: conn.execute(damage))

    with pytest.raises(BuildStateIntegrityError, match=refusal):
        workspaces.candidate('ws-a')


@pytest.mark.parametrize(('damage', 'refusal'), [
    ("INSERT INTO ledger_files (workspace_id, source_path, lane, source_name) "
     "VALUES ('ws-a', 'docs/ghost.md', 'declared', 'docs')",
     'docs/ghost.md has a row but is neither selected nor owed a loss'),
    (f"UPDATE ledger_workspaces SET policy_owed = '{'0' * 64}' WHERE workspace_id = 'ws-a'",
     'ws-a does not record the policy the build applied'),
])
def test_a_candidate_whose_ledger_holds_what_the_look_did_not_see_is_refused(tmp_path, monkeypatch, damage, refusal):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    _damaged_after_settling(monkeypatch, lambda conn: conn.execute(damage))

    with pytest.raises(BuildStateIntegrityError, match=refusal):
        workspaces.candidate('ws-a')


def test_a_sealed_candidate_whose_ledger_changed_no_longer_matches_its_receipt(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md')}})
    candidate, _result = workspaces.candidate('ws-a')

    with closing(connections.open_db(candidate)) as conn:
        receipt = candidate_seal.read_finalized_build_receipt(conn)
        candidate_seal.verify_finalized_build_receipt(conn, receipt)
        # A row lost after the seal, as a damaged or edited candidate could lose it.
        conn.execute("DELETE FROM ledger_files WHERE workspace_id = 'ws-a' AND source_path = 'docs/b.md'")
        conn.commit()
        with pytest.raises(BuildStateIntegrityError, match='does not match candidate file ledger'):
            candidate_seal.verify_finalized_build_receipt(conn, receipt)


class _Stopped(BaseException):
    """The build stopped here, as a crash would stop it: no step may take it for one file's failure."""


def _stopped(workspaces: _Workspaces, monkeypatch, *workspace_ids: str, at: str = 'sealed rows', scope=None) -> Path:
    """Build a candidate that stops ``at`` one point, and return it: right after its rows and file ledger are
    sealed, just before its seal (vectors and memories done), right after its first file's transaction commits,
    inside its second file's transaction, or right after its first file's turn, while that file's write may still be
    waiting for the next file's model work."""
    from daecore.retrieval import file_ingest
    from daecore.retrieval.build import vectors
    from daecore.testing import crashpoints

    def stop(*_args, **_kwargs):
        raise _Stopped

    def at_boundary(name):
        def call(boundary):
            if boundary == name:
                raise _Stopped
        return call

    def after_first_turn(real):
        def call(*args, **kwargs):
            real(*args, **kwargs)
            raise _Stopped
        return call

    def inside_second(real):
        # The second file in path order is b.md: its transaction stops at its first new passage.
        def call(conn, *, chunk, **kwargs):
            if chunk.get('source_path') == 'docs/b.md':
                raise _Stopped
            return real(conn, chunk=chunk, **kwargs)
        return call

    with monkeypatch.context() as patch:
        if at == 'sealed rows':
            patch.setattr(vectors, 'embed_missing_vectors', stop)
        elif at == 'before the seal':
            patch.setattr(crashpoints, 'crashpoint', at_boundary('build-memory-projection-committed'))
        elif at == 'after a file':
            # A file's write can wait for the next file's model work, so stop at the commit itself.
            patch.setattr(crashpoints, 'crashpoint', at_boundary('ledger-file-committed'))
        elif at == 'with a write waiting':
            patch.setattr(file_ingest, 'ingest_file', after_first_turn(file_ingest.ingest_file))
        else:
            patch.setattr(chunk_projection, 'insert_chunk', inside_second(chunk_projection.insert_chunk))
        with pytest.raises(_Stopped):
            workspaces.candidate(*workspace_ids, scope=scope)
    return workspaces.target


def _reads(monkeypatch) -> list[str]:
    """The files the ingestion step is given from now on."""
    from daecore.retrieval import file_ingest

    read, real = [], file_ingest.ingest_file

    def call(config, source, path, **kwargs):
        read.append(Path(path).name)
        return real(config, source, path, **kwargs)

    monkeypatch.setattr(file_ingest, 'ingest_file', call)
    return read


def _assess(path: Path, *, basis_sha256: str | None = None):
    from types import SimpleNamespace

    from daecore.retrieval.build.candidate import assess_ledger_candidate

    with closing(connections.open_db(path)) as conn:
        manifest = state.read_build_manifest(conn) if candidate_seal.read_finalized_build_receipt(conn) is None else None
        receipt = candidate_seal.read_finalized_build_receipt(conn)
    contract = manifest.semantic_contract_sha256 if manifest else receipt.semantic_contract_sha256
    held = manifest.source_revision_sha256 if manifest else receipt.source_revision_sha256
    return assess_ledger_candidate(path, expected_contract=SimpleNamespace(sha256=contract),
                                   expected_basis_sha256=basis_sha256 or held)


def test_a_build_starts_new_only_without_a_candidate_and_continues_only_with_one(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    workspaces.candidate('ws-a')
    built = workspaces.target.read_bytes()
    workspace = workspaces.workspace('ws-a')

    with pytest.raises(ValueError, match='continues only one that exists, and starts new only where none does'):
        workspaces._build((workspace,), cold=False, adopted=False)
    with pytest.raises(ValueError, match='a cold build starts new'):
        workspaces.resume('ws-a', cold=True)
    assert workspaces.target.read_bytes() == built
    workspaces.target = tmp_path / 'never-started.db'
    with pytest.raises(ValueError, match='continues only one that exists, and starts new only where none does'):
        workspaces.resume('ws-a')
    assert not workspaces.target.exists()


def test_a_scoped_build_takes_exactly_the_workspace_it_names(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})

    for taken in (('ws-b',), ('ws-a', 'ws-b')):
        with pytest.raises(ValueError, match='must take exactly the named workspace'):
            workspaces.candidate(*taken, scope='ws-a')
        assert not workspaces.target.exists()


def _assess_current(workspaces: _Workspaces, workspace_id: str, **how):
    from daecore.retrieval.build.candidate import assess_ledger_candidate
    from daecore.retrieval.build.candidate_start import ledger_start

    request = CandidateRequest((workspaces.workspace(workspace_id),), workspaces.served_path(), **how)
    begun = ledger_start(workspaces.config, request)
    return assess_ledger_candidate(workspaces.target, expected_contract=begun.contract,
                                   expected_basis_sha256=begun.basis_sha256).compatibility


def test_a_stopped_candidate_is_assessed_against_the_start_a_build_would_take_now(tmp_path, monkeypatch):
    from daecore.retrieval.build.candidate import CandidateCompatibility

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    _stopped(workspaces, monkeypatch, 'ws-a')

    assert _assess_current(workspaces, 'ws-a') is CandidateCompatibility.EXACT
    assert _assess_current(workspaces, 'ws-a', scope='ws-a') is CandidateCompatibility.REJECT
    # A cold build would start empty, so the copy this one began is not its to continue.
    assert _assess_current(workspaces, 'ws-a', reuse_inference_artifacts=False) is CandidateCompatibility.REJECT


def test_a_stopped_ledger_candidate_continues_only_from_the_basis_it_started_from(tmp_path, monkeypatch):
    from daecore.retrieval.build.candidate import CandidateCompatibility

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    candidate = _stopped(workspaces, monkeypatch, 'ws-a')

    with closing(connections.open_db(candidate)) as conn:
        record = state.read_ledger_build_record(conn)
        manifest = state.read_build_manifest(conn)
    assert manifest.phase == 'ledger' and json.loads(record.basis_json)['start'] == 'copy'
    exact = _assess(candidate)
    assert (exact.compatibility, exact.finalized) == (CandidateCompatibility.EXACT, False)
    # Another basis is a different build: it is rejected, never rebased onto this candidate's copy.
    assert _assess(candidate, basis_sha256='0' * 64).compatibility is CandidateCompatibility.REJECT


def test_a_stopped_candidate_whose_file_ledger_changed_after_it_was_sealed_cannot_continue(tmp_path, monkeypatch):
    from daecore.retrieval.build.candidate import CandidateCompatibility

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'empty.md': b' \n'}})
    candidate = _stopped(workspaces, monkeypatch, 'ws-a')
    with closing(connections.open_db(candidate)) as conn:
        # A file with no passages: only the ledger stage can notice its row going.
        assert file_ledger.read_files(conn, 'ws-a')['docs/empty.md'].verdict == 'left_out'
        conn.execute("DELETE FROM ledger_files WHERE source_path = 'docs/empty.md'")
        conn.commit()

    assert _assess(candidate).compatibility is CandidateCompatibility.REJECT


def test_a_file_ledger_that_changes_after_it_was_sealed_with_the_rows_is_not_finalized(tmp_path, monkeypatch):
    from daecore.retrieval.build import vectors

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'empty.md': b' \n'}})
    real = vectors.embed_missing_vectors

    def embed_missing_vectors(conn, *args, **kwargs):
        # A file with no passages, lost after the ledger was sealed: its passages and vectors still match.
        conn.execute("DELETE FROM ledger_files WHERE source_path = 'docs/empty.md'")
        conn.commit()
        return real(conn, *args, **kwargs)

    monkeypatch.setattr(vectors, 'embed_missing_vectors', embed_missing_vectors)
    with pytest.raises(BuildStateIntegrityError, match="stage 'ledger' membership does not match"):
        workspaces.candidate('ws-a')


def test_a_stopped_candidate_whose_build_record_changed_cannot_continue(tmp_path, monkeypatch):
    from daecore.retrieval.build.candidate import CandidateCompatibility

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    candidate = _stopped(workspaces, monkeypatch, 'ws-a')
    with closing(connections.open_db(candidate)) as conn:
        conn.execute("UPDATE build_ledger SET basis_json = replace(basis_json, 'copy', 'cold')")
        conn.commit()

    assert _assess(candidate).compatibility is CandidateCompatibility.REJECT


def test_a_sealed_ledger_candidate_is_assessed_by_its_receipt(tmp_path):
    from daecore.retrieval.build.candidate import CandidateCompatibility

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    workspaces.candidate('ws-a')

    sealed = _assess(workspaces.target)
    assert (sealed.compatibility, sealed.finalized) == (CandidateCompatibility.EXACT, True)
    assert _assess(workspaces.target, basis_sha256='0' * 64).compatibility is CandidateCompatibility.REJECT


def _build_id(path: Path) -> str:
    with closing(connections.open_db(path)) as conn:
        receipt = candidate_seal.read_finalized_build_receipt(conn)
        return receipt.build_id if receipt is not None else state.read_build_manifest(conn).build_id


def _forced_fresh(workspaces: _Workspaces) -> None:
    """Make the served generation one a warm build cannot copy, so it starts empty."""
    with closing(connections.open_db(workspaces.served_path())) as conn:
        metadata.set_meta(conn, 'passage_total_tokens', '1')
        conn.commit()


@pytest.mark.parametrize('start', ['copy', 'fresh'])
@pytest.mark.parametrize('at', ['sealed rows', 'before the seal', 'after a file', 'inside a file',
                                'with a write waiting'])
def test_a_stopped_build_continues_to_what_a_clean_build_holds_reading_only_what_it_had_not_kept(
        tmp_path, monkeypatch, start, at):
    names = ('a.md', 'b.md', 'c.md')
    workspaces = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in names}})
    for name in names:
        workspaces.write('ws-a', name, _note(name) + b'edited')
    if start == 'fresh':
        _forced_fresh(workspaces)
    stopped = _stopped(workspaces, monkeypatch, 'ws-a', at=at)
    started_as = _build_id(stopped)
    with closing(connections.open_db(stopped)) as conn:
        began = state.read_ledger_build_record(conn).watermark_epoch
    read = _reads(monkeypatch)

    resumed, result = workspaces.resume('ws-a')
    read = list(read)
    clean, _result = workspaces.candidate('ws-a')

    assert result['start'] == start and _build_id(resumed) == started_as
    # It keeps the instant taken before the first read, so an edit made since still reads as newer than it.
    with closing(connections.open_db(resumed)) as conn:
        assert metadata.get_meta(conn, 'indexed_at') == str(began)
    # The files whose transactions committed are not read again; one stopped inside its transaction is, and so
    # is one whose write was still waiting: a.md's, unless its change removed passages, which writes at once.
    assert sorted(read) == {'sealed rows': [], 'before the seal': [], 'after a file': ['b.md', 'c.md'],
                            'inside a file': ['b.md', 'c.md'],
                            'with a write waiting': ['a.md', 'b.md', 'c.md'] if start == 'fresh' else ['b.md', 'c.md'],
                            }[at]
    assert_semantic_equivalent(resumed, clean, exact_vector_ids=frozenset(_passage_ids(clean, 'ws-a')))
    assert all(_history(resumed, f'docs/{name}') == _history(clean, f'docs/{name}') for name in names)


def test_a_stopped_build_continues_with_a_file_edited_after_it_stopped(tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in ('a.md', 'b.md')}})
    workspaces.write('ws-a', 'a.md', _note('a.md') + b'edited')
    _stopped(workspaces, monkeypatch, 'ws-a')
    workspaces.write('ws-a', 'b.md', _note('b.md') + b'edited after the stop')
    read = _reads(monkeypatch)

    resumed, _result = workspaces.resume('ws-a')
    read = list(read)
    clean, _result = workspaces.candidate('ws-a')

    assert read == ['b.md']
    assert_semantic_equivalent(resumed, clean, exact_vector_ids=frozenset(_passage_ids(clean, 'ws-a')))


def test_a_stopped_build_cannot_continue_once_its_basis_changed(tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    _stopped(workspaces, monkeypatch, 'ws-a')
    _change_policy('ws-a')

    with pytest.raises(CannotContinue, match='another basis'):
        workspaces.resume('ws-a')


def test_a_cold_build_never_continues_a_stopped_candidate(tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    _stopped(workspaces, monkeypatch, 'ws-a')

    with pytest.raises(ValueError, match='cold build starts new'):
        workspaces.resume('ws-a', cold=True)


def test_a_stopped_candidate_whose_sealed_rows_changed_is_not_written_to(tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in ('a.md', 'b.md')}})
    stopped = _stopped(workspaces, monkeypatch, 'ws-a')
    with closing(connections.open_db(stopped)) as conn:
        conn.execute("DELETE FROM ledger_files WHERE source_path = 'docs/b.md'")
        conn.commit()
    read = _reads(monkeypatch)

    with pytest.raises(BuildStateIntegrityError, match='ledger'):
        workspaces.resume('ws-a')
    assert read == []


@pytest.mark.parametrize(('goes', 'refusal'), [('before the build resolves it', 'another basis'),
                                               ('after the build resolves it', 'can no longer bring up to date: ws-a')])
@pytest.mark.parametrize('start', ['copy', 'fresh'])
def test_a_stopped_build_that_changed_a_workspace_now_unavailable_starts_new_instead(tmp_path, monkeypatch, start,
                                                                                     goes, refusal):
    workspaces = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in ('a.md', 'b.md')}})
    for name in ('a.md', 'b.md'):
        workspaces.write('ws-a', name, _note(name) + b'edited')
    if start == 'fresh':
        _forced_fresh(workspaces)
        # Even with the operator's leave to drop it, rows the stopped run wrote must not outlive the workspace.
        monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')
    _stopped(workspaces, monkeypatch, 'ws-a', at='after a file')
    # Without its folder, a workspace resolves to nothing, which changes the contract and so the basis.
    prepared = (workspaces.workspace('ws-a'),) if goes == 'after the build resolves it' else ()
    # The root signature also observes the folder. Pin both inputs when the loss follows resolution.
    root_config = workspaces.config if prepared else None
    workspaces.roots['ws-a'].rename(tmp_path / 'ws-a-away')
    read = _reads(monkeypatch)

    with pytest.raises(CannotContinue, match=refusal):
        workspaces.resume('ws-a', prepared=prepared, root_config=root_config)
    assert read == []


def test_a_sealed_candidate_is_not_continued_or_written_to(tmp_path):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    workspaces.candidate('ws-a')
    with closing(connections.open_db(workspaces.target)) as conn:
        receipt = candidate_seal.read_finalized_build_receipt(conn)

    with pytest.raises(ValueError, match='sealed candidate is published'):
        workspaces.resume('ws-a')
    with closing(connections.open_db(workspaces.target)) as conn:
        assert candidate_seal.read_finalized_build_receipt(conn) == receipt
        candidate_seal.verify_finalized_build_receipt(conn, receipt)


def _handoff(path: Path) -> state.LedgerHandoff:
    with closing(connections.open_db(path)) as conn:
        return state.read_ledger_handoff(conn)


@pytest.mark.parametrize('start', ['copy', 'fresh', 'cold'])
def test_a_sealed_candidate_hands_over_the_basis_it_was_built_from(tmp_path, start):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    if start == 'fresh':
        _forced_fresh(workspaces)
    served = workspaces.served_path()

    candidate, result = workspaces.candidate('ws-a', cold=start == 'cold')

    assert result['start'] == start
    handoff = _handoff(candidate)
    assert (handoff.dropped, handoff.resumed, handoff.phase) == ((), False, 'sealed')
    basis = json.loads(handoff.basis_json)
    assert (basis['predecessor'], basis['start']) == (served.name, start)


def test_a_candidate_records_what_it_dropped_under_the_operators_leave(tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')

    candidate, _result = workspaces.candidate('ws-a', cold=True)

    assert _handoff(candidate).dropped == ('ws-b (not in this build)',)


def test_a_continued_build_records_that_it_was_stopped(tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    _stopped(workspaces, monkeypatch, 'ws-a')

    candidate, _result = workspaces.resume('ws-a')

    assert _handoff(candidate).resumed


@pytest.mark.parametrize('field, value', [('dropped_json', '["ws-b (not in this build)"]'), ('resumed', 1),
                                          ('basis_json', '{}'),
                                          ('fork_json', '{"ledger":null,"search_revision":null}')],
                         ids=['what was dropped', 'a resume', 'the basis', 'where it started'])
def test_a_sealed_candidate_whose_handoff_changed_no_longer_matches_its_receipt(tmp_path, field, value):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    candidate, _result = workspaces.candidate('ws-a')

    with closing(connections.open_db(candidate)) as conn:
        receipt = candidate_seal.read_finalized_build_receipt(conn)
        candidate_seal.verify_finalized_build_receipt(conn, receipt)
        conn.execute(f'UPDATE build_handoff SET {field} = ?', (value,))
        conn.commit()
        with pytest.raises(BuildStateIntegrityError, match='does not match candidate handoff'):
            candidate_seal.verify_finalized_build_receipt(conn, receipt)


@pytest.mark.parametrize('damage', [
    "UPDATE ledger_files SET next_attempt_at = '2999-01-01T00:00:00Z' WHERE next_attempt_at IS NOT NULL",
    'UPDATE ledger_files SET attempt_count = attempt_count + 1 WHERE attempt_count IS NOT NULL',
    "UPDATE ledger_workspaces SET sweep_requested = sweep_requested + 1, sweep_owed_since = '2026-11-25T00:00:00Z', "
    "sweep_owed_reason = 'forged'",
], ids=['retry deadline', 'attempts', 'request number'])
def test_a_sealed_candidate_whose_counters_or_deadlines_changed_is_refused(tmp_path, damage):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md')}})
    workspaces.write('ws-a', 'b.md', _note('b.md') + b'edited')
    # Held open, its read fails, so its row waits for a retry when the build seals.
    with held_open(workspaces.roots['ws-a'] / 'docs' / 'b.md'):
        candidate, _result = workspaces.candidate('ws-a')

    with closing(connections.open_db(candidate)) as conn:
        receipt = candidate_seal.read_finalized_build_receipt(conn)
        candidate_seal.verify_finalized_build_receipt(conn, receipt)
        # A change the ledger's membership leaves out: only the sealed operational state can notice it.
        assert conn.execute(damage).rowcount == 1
        conn.commit()
        with pytest.raises(BuildStateIntegrityError, match='operational state'):
            candidate_seal.verify_finalized_build_receipt(conn, receipt)


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_copy_of_a_generation_a_ledger_build_published_starts_its_own_handoff(tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}, 'ws-b': {'b.md': _note('b.md')}})
    monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')
    workspaces.candidate('ws-a', cold=True)
    first = workspaces.target
    # Served through the switch, it carries the handoff of the build that made it, which dropped ws-b.
    publication.commit_generation(workspaces.config.index_path, first)
    monkeypatch.delenv('DAECORE_ALLOW_EMPTY_REBUILD')

    candidate, result = workspaces.candidate('ws-a')

    assert result['start'] == 'copy'
    handoff = _handoff(candidate)
    assert (handoff.dropped, json.loads(handoff.basis_json)['predecessor']) == ((), first.name)


def _ignore_edited_between_reads(workspaces: _Workspaces, monkeypatch, *, created: bool = False) -> None:
    """A workspace in a repository whose files are found by discovery, with a folder's ignore file that a build
    meets after its first read: edited right after it, or ``created`` then, to leave out the folder's file the
    build reads next."""
    from daecore.retrieval import file_ingest
    from tests._authority_fixtures import sync_authority_with_registry
    from tests._helpers.git import run_git

    root = workspaces.roots['ws-a']
    run_git(root, 'init', '-q')
    if not created:
        (root / 'docs' / 'sub' / '.gitignore').write_bytes(b'other.md\n')
    sync_authority_with_registry({})
    workspaces.full_build()
    for name in ('a.md', 'sub/b.md'):
        workspaces.write('ws-a', name, _note(name) + b'edited')
    real = file_ingest.ingest_file

    def call(*args, **kwargs):
        result = real(*args, **kwargs)
        (root / 'docs' / 'sub' / '.gitignore').write_bytes(b'b.md\n')
        return result

    monkeypatch.setattr(file_ingest, 'ingest_file', call)


@pytest.mark.parametrize('created', [False, True], ids=['edited', 'created'])
def test_an_ignore_file_edited_while_files_are_read_leaves_its_policy_owed_and_reads_nothing_more(
        tmp_path, monkeypatch, created):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'sub/b.md': _note('b.md')}})
    with monkeypatch.context() as patch:
        _ignore_edited_between_reads(workspaces, patch, created=created)
        served = _passage_ids(workspaces.served_path(), 'ws-a', 'docs/sub/b.md')
        read = _reads(patch)
        candidate, result = workspaces.candidate('ws-a')

    # The next file is not read under rules the workspace's policy has not applied: its pass is owed instead.
    assert (read, result['outcomes']) == (['a.md'], {'ws-a': 'settled'})
    rows = _rows(candidate, 'ws-a')
    assert rows['record'].policy_owed == workspaces.workspace('ws-a').policy.policy_hash
    assert rows['ledger']['docs/sub/b.md'].pending == 'read'
    assert served and _passage_ids(candidate, 'ws-a', 'docs/sub/b.md') == served


def test_a_candidate_whose_first_read_has_the_wrong_owner_is_refused_though_its_policy_is_owed(
        tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'sub/b.md': _note('b.md')}})
    with monkeypatch.context() as patch:
        _ignore_edited_between_reads(workspaces, patch)
        _damaged_after_settling(patch, lambda conn: conn.execute(
            "UPDATE ledger_files SET lane = 'declared', source_name = 'docs' WHERE source_path = 'docs/a.md'"))
        with pytest.raises(BuildStateIntegrityError, match='docs/a.md is owned by docs, not discovered'):
            workspaces.candidate('ws-a')


def test_a_candidate_owing_a_policy_its_build_did_not_find_changed_is_refused(tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md')}})
    owed = workspaces.workspace('ws-a').policy.policy_hash
    _damaged_after_settling(monkeypatch, lambda conn: conn.execute(
        'UPDATE ledger_workspaces SET policy_owed = ?', (owed,)))

    with pytest.raises(BuildStateIntegrityError, match='does not record the policy the build applied'):
        workspaces.candidate('ws-a')


def test_an_empty_candidate_whose_ignore_file_changed_while_it_read_does_not_drop_what_it_left_unread(
        tmp_path, monkeypatch):
    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'sub/b.md': _note('b.md')}})
    with monkeypatch.context() as patch:
        _ignore_edited_between_reads(workspaces, patch)
        _forced_fresh(workspaces)
        # An empty candidate holds nothing of what it did not read, so it cannot keep the served passages.
        with pytest.raises(LossNotProven, match='docs/sub/b.md'):
            workspaces.candidate('ws-a')


def test_an_empty_candidate_that_meets_new_rules_before_its_first_look_drops_nothing_it_never_saw(
        tmp_path, monkeypatch):
    from daecore.retrieval import sweep
    from tests._authority_fixtures import sync_authority_with_registry
    from tests._helpers.git import run_git

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md')}})
    root = workspaces.roots['ws-a']
    run_git(root, 'init', '-q')
    sync_authority_with_registry({})
    workspaces.full_build()
    real = sweep.apply_policy

    def applied_then_ignored(*args, **kwargs):
        result = real(*args, **kwargs)
        # Created after the build's policy pass read the rules, and before its first look.
        (root / 'docs' / '.gitignore').write_bytes(b'b.md\n')
        return result

    monkeypatch.setattr(sweep, 'apply_policy', applied_then_ignored)
    with pytest.raises(LossNotProven, match=re.escape('ws-a: docs/a.md (not seen under the rules the build applied)')):
        workspaces.candidate('ws-a', cold=True)


def test_a_root_ignore_file_edited_after_the_build_read_it_withdraws_nothing_under_rules_never_applied(
        tmp_path, monkeypatch):
    from daecore.retrieval import file_ingest
    from tests._authority_fixtures import sync_authority_with_registry
    from tests._helpers.git import run_git

    workspaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a.md'), 'b.md': _note('b.md')}})
    root = workspaces.roots['ws-a']
    run_git(root, 'init', '-q')
    sync_authority_with_registry({})
    workspaces.full_build()
    for name in ('a.md', 'b.md'):
        workspaces.write('ws-a', name, _note(name) + b'edited')
    real = file_ingest.ingest_file

    def call(*args, **kwargs):
        result = real(*args, **kwargs)
        # Read already by the build's ignore rules when its first file was read.
        (root / '.gitignore').write_bytes(b'docs/b.md\n')
        return result

    with monkeypatch.context() as patch:
        patch.setattr(file_ingest, 'ingest_file', call)
        candidate, _result = workspaces.candidate('ws-a')

    rows = _rows(candidate, 'ws-a')
    assert rows['record'].policy_owed == workspaces.workspace('ws-a').policy.policy_hash
    # The file the new rules leave out keeps its row and passages until the policy pass applies them.
    assert rows['ledger']['docs/b.md'].verdict == 'indexed'
    assert _passage_ids(candidate, 'ws-a', 'docs/b.md')
