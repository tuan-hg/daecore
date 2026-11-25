"""The survey a sweep starts from: every eligible file with its metadata, and what could not be seen."""
from __future__ import annotations

import os
import pathlib
import shutil
from collections import Counter
from contextlib import closing, contextmanager
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from daecore import filesystem_walk
from daecore.config import load_authority_document, load_config, resolve_workspace_policy
from daecore.eligibility import expand_paths, selected_by, survey_workspace, walk_discovered
from daecore.filesystem_walk import (
    TraversalLimits,
    logical_path,
    logical_relative_path,
    physical_path,
)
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


def _link(path: pathlib.Path, target: pathlib.Path) -> None:
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


@contextmanager
def _listings(unlistable: pathlib.Path | None = None):
    """Count the listings of each folder, by the path it was listed through; ``unlistable`` cannot be listed."""
    real, listed = filesystem_walk.os.scandir, Counter()

    def scandir(path):
        if unlistable is not None and logical_path(path) == logical_path(physical_path(unlistable)):
            raise PermissionError(13, 'denied', str(path))
        listed[logical_path(path)] += 1
        return real(path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(filesystem_walk.os, 'scandir', scandir)
        yield listed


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


def test_each_declaration_takes_in_the_shared_walk_what_its_own_expansion_takes(tmp_path):
    root = tmp_path / 'ws'
    _notes(root, 'docs/guide.md', 'docs/sub/deep.md', 'docs/sub/skip.md', 'real/docs/linked.md', 'build/out.md',
           'notes/café.md', 'notes/plan.md', 'elsewhere/x.md', 'top.md')
    (root / 'docs' / 'table.csv').write_text('a,b\n', encoding='utf-8')
    (root / '.gitignore').write_text('build/\n', encoding='utf-8')
    _link(root / 'docs-link', root / 'real' / 'docs')
    _link(root / 'docs' / 'alias', root / 'elsewhere')
    # Overlapping and nested declarations, one whose path is a link, one inside a folder discovery leaves out, one
    # naming a file that is not ASCII, and one naming a file itself.
    declarations = [
        _declared('all-docs', 'docs', ['*']),
        _declared('guide', 'docs', ['guide.md']),
        _declared('nested', 'docs/sub', ['*.md', '!skip.md']),
        _declared('linked', 'docs-link', ['*']),
        _declared('built', 'build', ['out.md']),
        _declared('notes', 'notes', ['café.md']),
        _declared('one', 'top.md'),
    ]

    survey = _survey(root, declarations)

    expanded = {item.name: [logical_relative_path(path, root) for path in expand_paths(item.path, item.files, root)]
                for item in declarations}
    owners: dict[str, str] = {}
    for item in declarations:
        for key in expanded[item.name]:
            owners.setdefault(key, item.name)
    assert {key: seen.source_name for key, seen in survey.files.items() if seen.lane == 'declared'} == owners
    assert survey.declared_matches == {name: len(keys) for name, keys in expanded.items()}
    assert owners == {'docs/guide.md': 'all-docs', 'docs/sub/deep.md': 'all-docs', 'docs/sub/skip.md': 'all-docs',
                      'docs/table.csv': 'all-docs', 'elsewhere/x.md': 'all-docs', 'real/docs/linked.md': 'linked',
                      'build/out.md': 'built', 'notes/café.md': 'notes', 'top.md': 'one'}
    assert survey.files['notes/plan.md'].lane == 'discovered' and survey.complete
    # Each declared file keeps the path below its owner's folder that the owner's walk reached it by, through a link
    # where one led there; a declaration naming the file itself leaves it empty, and discovery keeps none.
    assert {key: seen.spelling for key, seen in survey.files.items()} == {
        'docs/guide.md': 'guide.md', 'docs/sub/deep.md': 'sub/deep.md', 'docs/sub/skip.md': 'sub/skip.md',
        'docs/table.csv': 'table.csv', 'elsewhere/x.md': 'alias/x.md', 'real/docs/linked.md': 'linked.md',
        'build/out.md': 'out.md', 'notes/café.md': 'café.md', 'top.md': '', 'notes/plan.md': None}
    assert survey.declarations == ('all-docs', 'guide', 'nested', 'linked', 'built', 'notes', 'one')


def test_a_declaration_selects_a_file_by_the_path_its_walk_reached_it_by_and_by_no_other(tmp_path):
    root = tmp_path / 'ws'
    _notes(root, 'docs/guide.md', 'docs/sub/deep.md', 'docs/sub/skip.md', 'elsewhere/x.md', 'top.md',
           '.git/notes/kept.md')
    _link(root / 'docs' / 'alias', root / 'elsewhere')
    declarations = [_declared('all-docs', 'docs', ['*']), _declared('one', 'top.md'),
                    _declared('nested', 'docs/sub', ['*.md', '!skip.md'])]
    by_name = {item.name: item for item in declarations}
    survey = _survey(root, declarations)

    def selects(name: str, spelling: str, key: str) -> bool:
        return selected_by(by_name[name].path, by_name[name].files, root, spelling, root / key)

    # Each declared file, by the path its owner's walk reached it by, through a link where one led there.
    assert {key: selects(seen.source_name, seen.spelling, key) for key, seen in survey.files.items()
            if seen.lane == 'declared'} == dict.fromkeys(
        ['docs/guide.md', 'docs/sub/deep.md', 'docs/sub/skip.md', 'elsewhere/x.md', 'top.md'], True)
    assert selects('nested', 'deep.md', 'docs/sub/deep.md')
    # Not by a path its lines leave out, one that leads to another file or nowhere, or one into a folder no walk enters.
    _link(root / 'docs' / 'meta', root / '.git' / 'notes')
    assert not selects('nested', 'skip.md', 'docs/sub/skip.md')
    assert not selects('all-docs', 'guide.md', 'docs/sub/deep.md')
    assert not selects('all-docs', 'gone/x.md', 'elsewhere/x.md')
    assert not selects('all-docs', 'meta/kept.md', '.git/notes/kept.md')


def test_a_folder_discovery_and_declarations_walk_is_listed_once(tmp_path):
    root = tmp_path / 'ws'
    _notes(root, 'docs/guide.md', 'docs/sub/deep.md', 'other/plan.md')
    (root / 'docs' / 'sub' / 'table.csv').write_text('a,b\n', encoding='utf-8')

    with _listings() as listed:
        survey = _survey(root, [_declared('tables', 'docs', ['*.csv']), _declared('all', 'docs', ['*'])])

    assert set(listed.values()) == {1} and logical_path(physical_path(root / 'docs' / 'sub')) in listed
    assert survey.declared_matches == {'tables': 1, 'all': 3}


def test_a_survey_of_declarations_alone_never_lists_the_workspace_root(tmp_path):
    root = tmp_path / 'ws'
    _notes(root, 'docs/guide.md', 'private/secret.md')

    with _listings(unlistable=root):
        survey = survey_workspace(root, declarations=[_declared('docs', 'docs', ['*'])], discovers=False,
                                  ignore_rules=None)

    assert (set(survey.files), survey.unlisted, survey.complete) == ({'docs/guide.md'}, {}, True)


def test_a_declared_path_that_is_gone_matches_nothing_and_one_that_leads_nowhere_is_unlisted(tmp_path):
    root = tmp_path / 'ws'
    _notes(root, 'docs/guide.md', 'real/kept.md')
    _link(root / 'linked', root / 'real')
    shutil.rmtree(root / 'real')

    survey = _survey(root, [_declared('gone', 'gone', ['*']), _declared('linked', 'linked', ['*'])])

    # A path that is not there proves its files gone; a link to a folder that is unavailable proves nothing.
    assert survey.declared_matches == {'gone': 0}
    assert (survey.unlisted_declarations, list(survey.unlisted), survey.error) == (
        frozenset({'linked'}), ['linked'], 'DeclarationUnlistable')


def test_a_declaration_that_fails_takes_nothing_and_a_later_one_owns_its_files(tmp_path):
    root = tmp_path / 'ws'
    _notes(root, 'docs/guide.md')
    _notes(tmp_path / 'outside', 'x.md')
    _link(root / 'docs' / 'external', tmp_path / 'outside')

    survey = _survey(root, [_declared('all', 'docs', ['*']), _declared('guide', 'docs', ['/guide.md'])])

    # The first reaches a folder that leads out of the workspace; the second never enters it.
    assert (survey.files['docs/guide.md'].lane, survey.files['docs/guide.md'].source_name) == ('declared', 'guide')
    assert (survey.unlisted_declarations, survey.declared_matches, survey.error) == (
        frozenset({'all'}), {'guide': 1}, 'ValueError')


def test_the_survey_keeps_every_declaration_that_selects_a_file_beside_its_first_owner(tmp_path):
    root = tmp_path / 'ws'
    _notes(root, 'docs/guide.md', 'docs/sub/deep.md', 'other/plan.md')
    (root / 'docs' / 'sub' / 'table.csv').write_text('a,b\n', encoding='utf-8')

    survey = _survey(root, [_declared('tables', 'docs', ['*.csv']), _declared('all', 'docs', ['*'])])

    # The first declaration owns a file both select; discovery's files have no declaration.
    assert survey.files['docs/sub/table.csv'].source_name == 'tables'
    assert survey.selectors == {'docs/sub/table.csv': ('tables', 'all'), 'docs/guide.md': ('all',),
                                'docs/sub/deep.md': ('all',)}
