"""The eligibility rules decide from names and metadata, before any document is read."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from daecore.eligibility.declared import within_declaration
from daecore.eligibility.discovery import ExcludedPath, consider_discovered
from daecore.eligibility.listings import walk_discovered
from daecore.ignore_policy import WorkspaceIgnore

_NOTE = '# Note\n\nThis note records a decision and the reason for it.\n'


def _workspace(root: Path, *, gitignore: str = '') -> Path:
    """A repository holding two notes, with the given `.gitignore`."""
    (root / '.git').mkdir(parents=True)
    (root / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    (root / '.gitignore').write_text(gitignore, encoding='utf-8')
    (root / 'docs').mkdir()
    for name in ('keep.md', 'secret.md'):
        (root / 'docs' / name).write_text(_NOTE, encoding='utf-8')
    return root


# The same file named by a repository ignore line and by a `daecore.toml` pattern.
_LAYERS = pytest.mark.parametrize(('gitignore', 'patterns'), [
    ('secret.md\n', ()),
    ('', ('docs/secret.md',)),
], ids=['gitignore', 'daecore-toml'])


@_LAYERS
def test_the_walk_and_one_path_leave_out_a_file_an_ignore_line_names(tmp_path, gitignore, patterns):
    root = _workspace(tmp_path / 'ws', gitignore=gitignore)
    files, excluded, report = walk_discovered(root, ignore_rules=WorkspaceIgnore(root, patterns))
    left_out = ExcludedPath('docs/secret.md', 'ignore policy excludes this file')
    assert [item.rel_path for item in files] == ['docs/keep.md']
    assert left_out in excluded and report.complete
    assert consider_discovered(root, root / 'docs' / 'secret.md',
                               ignore_rules=WorkspaceIgnore(root, patterns)) == left_out


@_LAYERS
def test_discovery_never_reads_a_file_an_ignore_line_names(tmp_path, gitignore, patterns):
    from daecore.eligibility.survey_walk import survey_workspace
    from tests._helpers.opens import counted_opens

    root = _workspace(tmp_path / 'ws', gitignore=gitignore)
    secret, keep = root / 'docs/secret.md', root / 'docs/keep.md'
    with counted_opens(secret, keep) as opens:
        survey = survey_workspace(root, discovers=True, ignore_rules=WorkspaceIgnore(root, patterns))
    assert set(survey.files) == {'docs/keep.md'}
    assert opens[secret] == opens[keep] == 0


@pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
def test_sync_never_reads_a_discovered_file_an_ignore_line_now_names(tmp_path, monkeypatch):
    """The published receipt still admits the file. Sync's check reports it changed without reading it,
    so the update that follows withdraws it."""
    from types import SimpleNamespace

    import numpy as np

    from daecore.config import load_config
    from daecore.retrieval import embedders, rebuild
    from daecore.workspace.registry import WorkspaceEntry, load_registry
    from tests._authority_fixtures import sync_authority_with_registry
    from tests._helpers.opens import counted_opens
    from tests._helpers.workspace_registry import register_workspace

    embedder = SimpleNamespace(embed=lambda texts, **_options: [np.ones(768, dtype=np.float32) for _ in texts],
                               close=lambda: None)
    root = _workspace(tmp_path / 'ws')
    entry = WorkspaceEntry(workspace_id='ws-a', display_name='ws', root_path=str(root),
                           added_at='2026-11-24T00:00:00Z')
    register_workspace(entry)
    sync_authority_with_registry({'ws-a': '[workspace."ws-a".discovery]\nenabled = true\n'})
    config = load_config(repo_root=root)
    monkeypatch.delenv('DAECORE_CLASSIFIER_DIR', raising=False)
    monkeypatch.setattr(embedders, 'make_embedder', lambda *_args, **_kwargs: embedder)
    rebuild.build_global_index(config, load_registry())
    (root / '.gitignore').write_text('secret.md\n', encoding='utf-8')
    secret, keep = root / 'docs' / 'secret.md', root / 'docs' / 'keep.md'
    with counted_opens(secret, keep) as opens:
        from contextlib import closing
        from dataclasses import replace

        from daecore.server.lifecycle import ServingContext
        from daecore.storage.index import connections, file_ledger

        with ServingContext(config) as serving:
            result = serving.file_turns.check_workspace(replace(config, workspace_id=entry.workspace_id), trigger='sync')
            assert result.end == 'complete'
        with closing(connections.open_db_readonly(config.index_path)) as conn:
            assert file_ledger.read_file(conn, entry.workspace_id, 'docs/secret.md') is None
    # The file discovery still takes is hashed, which shows the count sees the check's reads.
    assert opens[secret] == 0 and opens[keep] > 0





@pytest.mark.parametrize(('declared', 'path', 'within'), [
    ('docs', 'docs/a/b.py', True),
    ('docs', 'docs', True),
    ('pyproject.toml', 'pyproject.toml', True),
    ('docs', 'docs2/a.md', False),
    ('docs', 'notes/a.md', False),
    ('docs/a.md', 'docs/a.md.bak', False),
])
def test_a_declaration_can_select_only_its_file_or_inside_its_folder(tmp_path, declared, path, within):
    assert within_declaration(declared, tmp_path, tmp_path / path) is within


def test_one_path_answers_what_the_declarations_and_the_walk_take(tmp_path):
    from types import SimpleNamespace

    from daecore.eligibility.listings import expand_paths
    from daecore.eligibility.path_verdict import decide_path
    from daecore.filesystem_walk import logical_relative_path

    root = _workspace(tmp_path / 'ws', gitignore='secret.md\n')
    for rel, body in (('build/keep.md', _NOTE), ('build/generated.md', _NOTE), ('declared/a.md', _NOTE),
                      ('declared/b.txt', 'plain text'), ('pyproject.toml', '[project]\n'), ('notes/empty.md', '')):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(body, encoding='utf-8')
    declarations = (
        SimpleNamespace(name='first', path='declared', files=('*',)),
        SimpleNamespace(name='second', path='declared', files=('a.md',)),
        SimpleNamespace(name='kept', path='build', files=('keep.md',)),
        SimpleNamespace(name='project', path='pyproject.toml', files=()),
    )
    taken: dict[str, tuple[str, str | None]] = {}
    for item in declarations:
        for path in expand_paths(item.path, item.files, root):
            taken.setdefault(logical_relative_path(path, root), ('declared', item.name))
    walked, _excluded, _report = walk_discovered(root, ignore_rules=WorkspaceIgnore(root, ('build/',)))
    for item in walked:
        taken.setdefault(item.rel_path, ('discovered', None))

    answered = {}
    for path in (path for path in root.rglob('*') if path.is_file() and '.git' not in path.relative_to(root).parts):
        verdict = decide_path(root, path, declarations=declarations, discovers=True,
                              ignore_rules=WorkspaceIgnore(root, ('build/',)))
        if verdict.lane is not None:
            answered[verdict.rel_path] = (verdict.lane, verdict.owner)
    assert answered == taken
    assert set(taken) == {'build/keep.md', 'declared/a.md', 'declared/b.txt', 'pyproject.toml', 'docs/keep.md'}
    overlap = decide_path(root, root / 'declared' / 'a.md', declarations=declarations, discovers=True,
                          ignore_rules=WorkspaceIgnore(root, ('build/',)))
    assert (overlap.owner, overlap.also) == ('first', ('second',))


@pytest.mark.parametrize(('path', 'reason', 'rule', 'ignored'), [
    ('docs', 'this path is a folder', None, False),
    ('build', 'ignore policy excludes this directory', 'build', True),
    ('build/out.md', "ignore policy excludes directory 'build'", 'build', True),
    ('docs/secret.md', 'ignore policy excludes this file', 'docs/secret.md', True),
    ('docs/table.csv', "unsupported discovery suffix '.csv'", None, True),
    ('LICENSE', "unsupported discovery suffix '<none>'", None, True),
    ('docs/gone.md', 'no such file', None, False),
    ('chosen/empty.md', 'empty file', None, False),
])
def test_one_path_says_why_nothing_takes_it(tmp_path, path, reason, rule, ignored):
    from types import SimpleNamespace

    from daecore.eligibility.path_verdict import PathVerdict, decide_path

    root = _workspace(tmp_path / 'ws', gitignore='secret.md\nbuild/\n')
    for name, body in (('build/out.md', _NOTE), ('docs/table.csv', 'a,b\n'), ('LICENSE', _NOTE), ('chosen/empty.md', '')):
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(body, encoding='utf-8')

    verdict = decide_path(root, root / path, declarations=[SimpleNamespace(name='chosen', path='chosen', files=('*',))],
                          discovers=True, ignore_rules=WorkspaceIgnore(root, ()))

    assert (verdict.lane, verdict.owner, verdict.reason, verdict.ignored) == (None, None, reason, ignored)
    assert (verdict.ignore_rule and verdict.ignore_rule['path']) == rule
    # With discovery off and nothing declared, no ignore rule is asked.
    alone = decide_path(root, root / path, declarations=(), discovers=False, ignore_rules=WorkspaceIgnore(root, ()))
    assert alone == {'docs': PathVerdict(path, reason='this path is a folder'),
                     'build': PathVerdict(path, reason='this path is a folder'),
                     'docs/gone.md': PathVerdict(path, reason='no such file')}.get(
        path, PathVerdict(path, reason='no declared source selects it and discovery is off', ignored=True))


def _directory_link(path: Path, target: Path) -> None:
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


def test_a_file_reached_through_a_link_belongs_to_the_declaration_whose_link_selects_it(tmp_path):
    """The first declaration selects `x.md` through a linked folder; a later one names the file itself.
    Expansion resolves the link, so both select the one file and the first owns it, however it is spelled."""
    from types import SimpleNamespace

    from daecore.eligibility.listings import expand_paths
    from daecore.eligibility.path_verdict import decide_path

    root = _workspace(tmp_path / 'ws')
    (root / 'real').mkdir()
    (root / 'real' / 'x.md').write_text(_NOTE, encoding='utf-8')
    _directory_link(root / 'docs' / 'linked', root / 'real')
    declarations = (
        SimpleNamespace(name='through-link', path='docs', files=('linked/x.md',)),
        SimpleNamespace(name='by-name', path='real/x.md', files=()),
    )
    assert [expand_paths(item.path, item.files, root) for item in declarations] == [[root / 'real' / 'x.md']] * 2
    for spelled in (root / 'real' / 'x.md', root / 'docs' / 'linked' / 'x.md'):
        verdict = decide_path(root, spelled, declarations=declarations, discovers=False, ignore_rules=None)
        assert (verdict.rel_path, verdict.owner, verdict.also) == ('real/x.md', 'through-link', ('by-name',))


def test_a_declaration_that_cannot_be_expanded_leaves_every_path_undecided(tmp_path):
    """A build refuses such a declaration, so no path gets an answer that build would not give."""
    from types import SimpleNamespace

    from daecore.eligibility.path_verdict import decide_path

    root = _workspace(tmp_path / 'ws')
    declarations = (
        SimpleNamespace(name='docs', path='docs', files=('*.md',)),
        SimpleNamespace(name='outside', path='..', files=('*.md',)),
    )
    with pytest.raises(ValueError, match='outside repo_root'):
        decide_path(root, root / 'docs' / 'keep.md', declarations=declarations, discovers=False, ignore_rules=None)


@pytest.mark.skipif(os.path.normcase('.Daecore') != '.daecore', reason='this file system tells case apart')
def test_daecore_s_own_folder_in_another_case_is_never_selected(tmp_path):
    from types import SimpleNamespace

    from daecore.eligibility.listings import expand_paths
    from daecore.eligibility.path_verdict import decide_path

    root = _workspace(tmp_path / 'ws')
    (root / '.Daecore').mkdir()
    (root / '.Daecore' / 'notes.md').write_text(_NOTE, encoding='utf-8')
    with pytest.raises(ValueError, match='never indexable'):
        expand_paths('.Daecore', ('*',), root)
    assert expand_paths('.', ('*.md',), root) == [root / 'docs' / 'keep.md', root / 'docs' / 'secret.md']
    verdict = decide_path(root, root / '.Daecore' / 'notes.md',
                          declarations=(SimpleNamespace(name='all', path='.', files=('**/*.md',)),),
                          discovers=True, ignore_rules=WorkspaceIgnore(root, ()))
    assert verdict.lane is None and verdict.reason == "matched skip-dir '.Daecore'"
