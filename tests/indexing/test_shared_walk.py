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


def _documents() -> WalkRules:
    """A walk like discovery's: one spelling of each folder, folders its policy prunes, Markdown files only."""
    return WalkRules(recursive=True, skip_dirs=INTRINSIC_SKIP_DIRS,
                     directory_prune_reason=lambda rel: (
                         'pruned by the test' if rel.endswith('/skip') or rel == '1-pruned' else None),
                     keep_file=lambda rel: rel.endswith('.md'))


def _names(**changes) -> WalkRules:
    """A walk like name observation's: every spelling of a folder, every file."""
    return WalkRules(recursive=True, skip_dirs=INTRINSIC_SKIP_DIRS, preserve_aliases=True, **changes)


@contextmanager
def _listings():
    """Count the listings of each folder, by the path it was listed through."""
    real, listed = filesystem_walk.os.scandir, Counter()

    def scandir(path):
        listed[filesystem_walk.logical_path(path)] += 1
        return real(path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(filesystem_walk.os, 'scandir', scandir)
        yield listed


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


def test_each_folder_is_listed_once_for_every_caller(tree):
    with _listings() as separately:
        for rules in (_documents(), _names()):
            walk_files(tree, **{field.name: getattr(rules, field.name) for field in dataclasses.fields(rules)})
    with _listings() as together:
        walk_shared(tree, (_documents(), _names()))

    # Folders both walks list are listed once; a spelling only one walk follows is listed for that walk alone.
    assert set(together) == set(separately) and set(together.values()) == {1}
    assert separately[filesystem_walk.logical_path(filesystem_walk.physical_path(tree / 'a'))] == 2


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
