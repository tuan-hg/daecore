"""The survey a sweep starts from: every eligible file with its metadata, and what could not be seen."""
from __future__ import annotations

import os
import pathlib
from contextlib import closing
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from daecore import filesystem_walk
from daecore.config import load_authority_document, load_config, resolve_workspace_policy
from daecore.eligibility import survey_workspace, walk_discovered
from daecore.filesystem_walk import TraversalLimits, logical_path
from daecore.ignore_policy import WorkspaceIgnore
from daecore.retrieval import embedders
from daecore.retrieval.build import global_build
from daecore.storage.index import connections, file_ledger
from daecore.workspace.registry import WorkspaceEntry, load_registry, register_workspace

_NOTE = '# Note\n\nA decision and the reason for it, written for a person to read.\n'


def _declared(name: str, path: str, files=()) -> SimpleNamespace:
    return SimpleNamespace(name=name, path=path, files=tuple(files))


def _survey(root, declarations=(), **kwargs):
    return survey_workspace(root, declarations=declarations, discovers=True, ignore_rules=WorkspaceIgnore(root, ()),
                            **kwargs)


def _notes(root, *names: str) -> None:
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(_NOTE, encoding='utf-8')


class _Embedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(768, dtype=np.float32) for _ in texts]

    def close(self):
        """No native model allocation to release."""


@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
def test_the_survey_finds_each_file_a_build_keeps_a_row_for_with_its_owner(tmp_path):
    from tests._authority_fixtures import sync_authority_with_registry

    root = tmp_path / 'repo-a'
    _notes(root, 'docs/guide.md', 'notes/plan.md', 'notes/build/output.md')
    (root / 'docs' / 'data.txt').write_text('a declared file of any suffix\n', encoding='utf-8')
    (root / 'docs' / 'empty.md').write_bytes(b'')
    (root / 'notes' / 'empty.md').write_bytes(b'')
    (root / '.gitignore').write_text('build/\n', encoding='utf-8')
    register_workspace(WorkspaceEntry('ws-a', 'repo-a', str(root), added_at='2026-11-24T00:00:00Z'))
    sync_authority_with_registry({'ws-a': '[[workspace."ws-a".sources]]\nname = "docs"\npath = "docs"\nfiles = ["*"]\n'
                                          '[[workspace."ws-a".sources]]\nname = "again"\npath = "docs"\n'
                                          'files = ["guide.md"]\n[workspace."ws-a".discovery]\ncascade = true\n'})
    with mock.patch.object(embedders, 'make_embedder', return_value=_Embedder()):
        global_build.build_global_index(load_config(repo_root=root), load_registry())
    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        rows = file_ledger.read_files(conn, 'ws-a')

    policy = resolve_workspace_policy(load_authority_document(), 'ws-a')
    survey = survey_workspace(root, declarations=policy.sources, discovers=policy.cascade,
                              ignore_rules=WorkspaceIgnore(root, policy.ignore_patterns))

    # The same keys, lanes and owners as the rows a build wrote, and each file's metadata as it is now.
    assert {key: (seen.lane, seen.source_name) for key, seen in survey.files.items()} == {
        key: (row.lane, row.source_name) for key, row in rows.items()}
    assert set(survey.files) == {'docs/data.txt', 'docs/empty.md', 'docs/guide.md', 'notes/plan.md'}
    info = (root / 'notes' / 'plan.md').stat()
    assert (survey.files['notes/plan.md'].size, survey.files['notes/plan.md'].mtime_ns) == (
        info.st_size, info.st_mtime_ns)
    assert (survey.pruned, survey.unexamined, survey.unlisted, survey.complete) == (('notes/build',), {}, {}, True)


def test_a_file_whose_details_cannot_be_read_is_unexamined_and_leaves_the_survey_incomplete(tmp_path, monkeypatch):
    _notes(tmp_path, 'notes/plan.md', 'notes/locked.md')
    real_stat = pathlib.Path.stat

    def stat(self, *args, **kwargs):
        if self.name == 'locked.md':
            raise PermissionError(13, 'denied', str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, 'stat', stat)
    _found, excluded, report = walk_discovered(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path, ()))
    survey = _survey(tmp_path)

    # Existing routes still read the walk as complete and the file as left out; the survey never takes the
    # unexamined file for one that is gone.
    assert report.complete and [(item.rel_path, item.examined) for item in excluded] == [('notes/locked.md', False)]
    assert set(survey.files) == {'notes/plan.md'} and set(survey.unexamined) == {'notes/locked.md'}
    assert not survey.complete


def test_a_folder_that_cannot_be_listed_proves_nothing_while_its_siblings_are_seen(tmp_path, monkeypatch):
    _notes(tmp_path, 'notes/private/secret.md', 'notes/plan.md')
    real_scandir = filesystem_walk.os.scandir

    def scandir(path):
        if logical_path(path) == (tmp_path / 'notes' / 'private').resolve():
            raise PermissionError(13, 'denied', str(path))
        return real_scandir(path)

    monkeypatch.setattr(filesystem_walk.os, 'scandir', scandir)
    survey = _survey(tmp_path)

    assert set(survey.files) == {'notes/plan.md'} and list(survey.unlisted) == ['notes/private']
    assert (survey.complete, survey.error) == (False, 'PermissionError')


def test_a_name_that_cannot_be_encoded_leaves_a_hole_and_the_walk_goes_on(tmp_path):
    _notes(tmp_path, 'notes/plan.md', 'zeta/after.md')
    try:
        if os.name == 'nt':
            (tmp_path / 'notes' / 'bad-\ud800.md').write_text(_NOTE, encoding='utf-8')
        else:
            os.close(os.open(os.fsencode(tmp_path / 'notes') + b'/bad-\xff.md', os.O_CREAT | os.O_WRONLY, 0o600))
    except OSError:
        pytest.skip('this file system refuses a name that cannot be encoded')

    survey = _survey(tmp_path)

    # The folder's other names and the folders after it are still listed.
    assert set(survey.files) == {'notes/plan.md', 'zeta/after.md'}
    assert survey.unlisted == {'notes': 'a name that cannot be encoded'}
    assert (survey.complete, survey.error) == (False, 'TraversalNameEncodingError')


def test_a_declaration_that_cannot_be_listed_is_reported_and_the_others_are_kept(tmp_path, monkeypatch):
    _notes(tmp_path, 'docs/guide.md', 'records/one.md', 'records/two.md')
    survey = _survey(tmp_path, [_declared('docs', 'docs', ['*']), _declared('records', 'records', ['*'])],
                     limits=TraversalLimits(files=10, directories=10))
    assert set(survey.files) == {'docs/guide.md', 'records/one.md', 'records/two.md'}

    monkeypatch.setattr(filesystem_walk, 'MAX_TRAVERSAL_FILES', 1)
    survey = _survey(tmp_path, [_declared('docs', 'docs', ['*']), _declared('records', 'records', ['*'])])

    # Two files exceed the limit in records/: that declaration is reported, the others' files are kept.
    assert 'docs/guide.md' in survey.files and 'records' in survey.unlisted
    assert not any(key.startswith('records/') and seen.lane == 'declared' for key, seen in survey.files.items())
    assert not survey.complete
