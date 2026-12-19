"""One walk serves several callers: each folder is listed once, and each caller gets what its own walk would give."""
from __future__ import annotations

import dataclasses
import os
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import pytest

from daecore import filesystem_walk
from daecore.filesystem_walk import (
    INTRINSIC_SKIP_DIRS,
    TraversalLimits,
    WalkRules,
    walk_files,
    walk_shared,
)


def _alias(path: Path, target: Path) -> None:
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


@pytest.fixture
def tree(tmp_path) -> Path:
    root = tmp_path / 'ws'
    for key in ('a/one.md', 'a/two.py', 'a/deep/three.md', 'b/four.md', 'b/skip/five.md', 'c/six.txt', 'c/seven.md',
                'top.md', '.git/HEAD'):
        path = root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(key, encoding='utf-8')
    # An alias that sorts before the folder it leads to, one that only one walk prunes, one that sorts after its
    # folder, and one back to a folder above.
    _alias(root / '0-alias', root / 'b')
    _alias(root / '1-pruned', root / 'c')
    _alias(root / 'z-alias', root / 'a')
    _alias(root / 'a' / 'deep' / 'up', root / 'a')
    return root


def _documents(**changes) -> WalkRules:
    """A walk like discovery's: one spelling of each folder, folders its policy prunes, Markdown files only."""
    return WalkRules(recursive=True, skip_dirs=INTRINSIC_SKIP_DIRS,
                     directory_prune_reason=lambda rel: (
                         'pruned by the test' if rel.endswith('/skip') or rel == '1-pruned' else None),
                     keep_file=lambda rel: rel.endswith('.md'), **changes)


def _names(**changes) -> WalkRules:
    """A walk like name observation's: every spelling of a folder, every file."""
    return WalkRules(recursive=True, skip_dirs=INTRINSIC_SKIP_DIRS, preserve_aliases=True, **changes)


def _folder(path: Path) -> Path:
    """A folder as the walk lists it."""
    return filesystem_walk.logical_path(filesystem_walk.physical_path(path))


@contextmanager
def _listings(unlistable: Path | None = None):
    """Count the listings of each folder, by the path it was listed through; ``unlistable`` cannot be listed."""
    real, listed = filesystem_walk.os.scandir, Counter()

    def scandir(path):
        if unlistable is not None and filesystem_walk.logical_path(path) == _folder(unlistable):
            raise PermissionError(13, 'Access is denied')
        listed[filesystem_walk.logical_path(path)] += 1
        return real(path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(filesystem_walk.os, 'scandir', scandir)
        yield listed


def _seen(result) -> tuple:
    """A walk's files, by name and by the file each leads to, and its report."""
    return [(item.rel_path, filesystem_walk.resolved_logical_path(item.path)) for item in result.files], result.report


def _alone(root: Path, rules: WalkRules) -> tuple:
    """What a walk of a caller's own, from its start, sees."""
    assert rules.listed_names is None  # This independent walk compares file decisions and coverage.
    options = {field.name: getattr(rules, field.name) for field in dataclasses.fields(rules)
               if field.name not in {'start', 'listed_names'}}
    return _seen(walk_files(root / rules.start, containment_root=root, **options))


def test_each_caller_gets_what_its_own_walk_gives(tree):
    alone = [walk_shared(tree, (rules,))[0].result() for rules in (_documents(), _names())]

    shared = [outcome.result() for outcome in walk_shared(tree, (_documents(), _names()))]

    assert shared == alone
    documents, names = shared
    # A walk without aliases keeps the first spelling of a folder it walks, and still reaches a folder through its
    # own spelling when it pruned the alias the other walk followed; the other walk keeps every spelling.
    assert [item.rel_path for item in documents.files] == ['0-alias/four.md', 'a/deep/three.md', 'a/one.md',
                                                           'c/seven.md', 'top.md']
    kept = {item.rel_path for item in names.files}
    assert {'0-alias/skip/five.md', '1-pruned/seven.md', 'b/skip/five.md', 'z-alias/two.py'} <= kept
    assert not any(key.startswith(('a/deep/up/', 'z-alias/deep/up/')) for key in kept)
    assert ('a/deep/up', 'cycle') in {(issue.rel_path, issue.kind) for issue in names.report.issues}


def test_callers_observe_the_same_single_listing_with_their_own_file_rules(tmp_path):
    root = tmp_path / 'project'
    docs = root / 'docs'
    docs.mkdir(parents=True)
    for name in ('note.md', 'code.py'):
        (docs / name).write_text('text', encoding='utf-8')
    names = []
    rules = (_documents(), _names(start='docs'),
             WalkRules(start='docs', recursive=False, listed_names=lambda entries: names.append(sorted(entries))))
    with _listings() as listed:
        documents, inventory, names_only = walk_shared(root, rules)

    assert listed == {_folder(root): 1, _folder(docs): 1}
    assert names == [['code.py', 'note.md']]
    assert names_only.result().report.complete and not names_only.result().files
    assert [f.rel_path for f in documents.result().files] == ['docs/note.md']
    assert [f.rel_path for f in inventory.result().files] == ['code.py', 'note.md']


def test_each_folder_is_listed_once_for_every_caller(tree):
    with _listings() as separately:
        for rules in (_documents(), _names()):
            _alone(tree, rules)
    with _listings() as together:
        walk_shared(tree, (_documents(), _names()))

    # Folders both walks list are listed once; a spelling only one walk follows is listed for that walk alone.
    assert set(together) == set(separately) and set(together.values()) == {1}
    assert separately[_folder(tree / 'a')] == 2


def test_a_caller_that_starts_below_the_root_sees_what_its_own_walk_from_there_sees(tree):
    (tree.parent / 'elsewhere' / 'sub').mkdir(parents=True)
    (tree.parent / 'elsewhere' / 'sub' / 'eight.md').write_text('eight', encoding='utf-8')
    _alias(tree / 'out', tree.parent / 'elsewhere')
    starts = (_documents(start='a'), _documents(start='a', max_depth=1), _names(start='z-alias'),
              _documents(start='b'), _names(start='b', should_descend=lambda rel: rel != 'skip'),
              _documents(start='b/skip'), _documents(start='gone'), _documents(start='out'),
              _documents(start='out/sub'))
    alone = [_alone(tree, rules) for rules in starts]

    shared = [_seen(outcome.result()) for outcome in walk_shared(tree, (_documents(), _names(), *starts))[2:]]

    assert shared == alone
    # A start's paths, depth and alias records begin at its folder, even when the walk reached it through a link,
    # or through a folder another caller's policy pruned; its depth counts from there, so a depth of one still
    # reaches deep/, and its policy sees its own paths, so skip/ is no longer the documents walk's */skip. A start
    # that is not there is unlisted, and one leading out of the workspace is not walked.
    whole, shallow, linked, below_alias, kept_out, pruned, gone, out, below_out = shared
    assert [name for name, _ in whole[0]] == ['deep/three.md', 'one.md']
    assert [name for name, _ in shallow[0]] == ['deep/three.md', 'one.md']
    assert [name for name, _ in linked[0]] == ['deep/three.md', 'one.md', 'two.py']
    assert ('deep/up', 'cycle') in {(issue.rel_path, issue.kind) for issue in linked[1].issues}
    assert [name for name, _ in below_alias[0]] == ['four.md', 'skip/five.md']
    assert [name for name, _ in kept_out[0]] == ['four.md']
    assert [name for name, _ in pruned[0]] == ['five.md']
    assert (gone[1].complete, gone[1].error, [(issue.rel_path, issue.kind) for issue in gone[1].issues]) == (
        False, 'FileNotFoundError', [('.', 'unlisted')])
    for seen in (out, below_out):
        assert (seen[0], [(issue.rel_path, issue.kind) for issue in seen[1].issues]) == ([], [('.', 'outside')])


@pytest.mark.skipif(os.name != 'nt', reason='Windows compares names without regard to case')
def test_a_start_spelled_in_another_case_joins_the_walk(tree):
    alone = _alone(tree, _documents(start='A'))

    with _listings() as listed:
        started = walk_shared(tree, (_documents(), _documents(start='A')))[1]

    assert _seen(started.result()) == alone and listed[_folder(tree / 'a')] == 1


def test_callers_that_start_at_one_folder_list_it_once(tree):
    rules = (_documents(), _names(), _documents(start='a'), _names(start='a'), _documents(start='b/skip'))
    with _listings() as separately:
        for item in rules:
            _alone(tree, item)
    with _listings() as together:
        walk_shared(tree, rules)

    assert set(together) == set(separately) and set(together.values()) == {1}
    assert separately[_folder(tree / 'a')] == 4


def test_a_start_is_walked_when_the_folders_above_it_cannot_be_listed(tree):
    starts = (_documents(start='a'), _names(start='a'), _names(start='a/deep'))
    alone = [_alone(tree, rules) for rules in starts]

    with _listings(unlistable=tree) as listed:
        root, *started = walk_shared(tree, (_documents(), *starts))

    assert [(issue.rel_path, issue.kind) for issue in root.result().report.issues] == [('.', 'unlisted')]
    assert [_seen(outcome.result()) for outcome in started] == alone
    # Callers that start at one folder begin there together, and the deeper start joins where their walk reaches it.
    assert listed[_folder(tree / 'a')] == listed[_folder(tree / 'a' / 'deep')] == 1 and set(listed.values()) == {1}


def test_a_limit_or_cancellation_ends_only_its_callers_walk(tree):
    names_alone = walk_shared(tree, (_names(),))[0].result()
    calls = iter(range(1000))

    limited, names = (outcome.result() for outcome in walk_shared(tree, (
        WalkRules(recursive=True, limits=TraversalLimits(files=1, directories=100)), _names())))
    cancelled, names_again = (outcome.result() for outcome in walk_shared(tree, (
        WalkRules(recursive=True, cancelled=lambda: next(calls) >= 3), _names())))

    assert (limited.report.complete, limited.report.error) == (False, 'TraversalFileLimitExceeded')
    assert (cancelled.report.complete, cancelled.report.error) == (False, 'TraversalCancelled')
    assert names == names_again == names_alone


def test_a_callback_that_raises_ends_only_its_callers_walk(tree):
    documents_alone = walk_shared(tree, (_documents(),))[0].result()
    read = []

    def keep(rel: str) -> bool:
        read.append(rel)
        if rel == 'a/one.md':
            raise PermissionError('the file could not be read')
        return True

    failed, documents = walk_shared(tree, (_names(keep_file=keep), _documents()))

    with pytest.raises(PermissionError):
        failed.result()
    # Nothing more is asked of the caller once its callback has raised, and a walk of its own still raises.
    assert read[-1] == 'a/one.md' and documents.result() == documents_alone
    with pytest.raises(PermissionError):
        walk_files(tree, recursive=True, preserve_aliases=True, keep_file=keep)

def test_large_survey_releases_observations_and_preserves_full_path_order(tmp_path, monkeypatch):
    from weakref import WeakValueDictionary

    from daecore.eligibility import survey_walk
    from daecore.ignore_policy import WorkspaceIgnore
    from daecore.source_capture import file_identity

    # A depth-first walk encounters a/b before a-c. Both must match their own ledger keys.
    folder = tmp_path / 'a'
    folder.mkdir()
    (tmp_path / 'z').mkdir()
    keys = ['a-c.md', *(f'a/{i}.md' for i in range(1100)), *(f'z/{i}.md' for i in range(25))]
    for key in keys:
        (tmp_path / key).write_bytes(b'x')
    observation = survey_walk.Observed
    live = WeakValueDictionary()
    peak = 0

    def count(*args):
        nonlocal peak
        fact = observation(*args)
        live[id(fact)] = fact
        peak = max(peak, len(live))
        return fact

    monkeypatch.setattr(survey_walk, 'Observed', count)
    survey = survey_walk.survey_workspace(tmp_path, discovers=True, ignore_rules=WorkspaceIgnore(tmp_path))
    assert survey.complete
    for key in keys:
        seen = survey.ownership(key).file
        info = (tmp_path / key).stat()
        assert (seen.size, seen.mtime_ns, seen.identity) == (1, info.st_mtime_ns, file_identity(info))
    assert peak < len(keys) // 2
    assert [key for key, _, _ in survey.entries()] == sorted(keys)


def test_large_approval_survey_needs_no_core_or_scratch_file(tmp_path, monkeypatch):
    import sys
    import tempfile
    from types import SimpleNamespace

    from daecore.retrieval.build.workspaces import CandidateWorkspace
    from daecore.workspace.intake import WorkspaceApproval

    root, scratch = tmp_path / 'workspace', tmp_path / 'temporary'
    root.mkdir()
    scratch.mkdir()
    names = {f'private-{n}.md' for n in range(1100)}
    for name in names:
        (root / name).write_bytes(b'x')
    monkeypatch.setitem(sys.modules, 'daecore_core', None)
    monkeypatch.setattr(tempfile, 'tempdir', str(scratch))
    workspace = CandidateWorkspace(SimpleNamespace(workspace_id='ws-a', root_path=str(root)), None,
                                   SimpleNamespace(sources=(), ignore_patterns=(),
                                                   discovery=SimpleNamespace(enabled=True), policy_hash='approved'))
    approval = WorkspaceApproval.listed(workspace)
    assert set(approval.selection.files) == names
    assert list(scratch.iterdir()) == []
