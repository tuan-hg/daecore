"""Move hints require exact unambiguous Git history and a live destination."""
from __future__ import annotations

import shutil
import subprocess
import time
from contextlib import closing

import pytest

from daecore.retrieval.corpus_date import GitState
from daecore.retrieval.name_moves import NameMoves
from tests._helpers.git import run_git as git

pytestmark = pytest.mark.skipif(shutil.which('git') is None, reason='git is not installed')


def commit(root):
    git(root, 'add', '-A')
    return git(root, 'commit', '-qm', 'Change files')


@pytest.fixture
def repository(tmp_path):
    git(tmp_path, 'init', '-q', '-b', 'main')
    (tmp_path / 'old.py').write_text('original_contents = 1\n', encoding='utf-8')
    commit(tmp_path)
    return tmp_path


def witness(root, *, path='old.py', boundary=None):
    with closing(GitState(deadline=time.monotonic() + 10)) as state:
        return NameMoves(state).witness(boundary or root, path)


def moved(root, proof, *, eligible=('new.py',)):
    with closing(GitState(deadline=time.monotonic() + 10)) as state:
        return NameMoves(state).moved_to(root, proof, eligible_paths=set(eligible))


def test_exact_move_has_a_hint_and_retains_literal_unicode_paths(repository):
    root = repository
    proof = witness(root)
    assert proof is not None
    destination = 'café[1].py'
    (root / 'old.py').rename(root / destination)
    commit(root)
    assert moved(root, proof, eligible=(destination,)) == destination


@pytest.mark.parametrize('change', ['edited_move', 'two_destinations', 'two_sources', 'copy_then_delete',
                                   'edited_then_reverted', 'moved_twice', 'destination_deleted',
                                   'destination_dirty', 'destination_excluded', 'uncommitted_move'])
def test_uncertain_or_ineligible_moves_omit_the_hint(repository, change):
    root = repository
    if change == 'two_sources':
        shutil.copyfile(root / 'old.py', root / 'other.py')
        commit(root)
    proof = witness(root)
    original = (root / 'old.py').read_bytes()
    if change == 'copy_then_delete':
        shutil.copyfile(root / 'old.py', root / 'new.py')
        commit(root)
        (root / 'old.py').unlink()
    else:
        (root / 'old.py').rename(root / 'new.py')
    if change in {'edited_move', 'edited_then_reverted'}:
        (root / 'new.py').write_text('edited_contents = 2\n', encoding='utf-8')
    if change == 'two_destinations':
        shutil.copyfile(root / 'new.py', root / 'second.py')
    if change == 'two_sources':
        (root / 'other.py').unlink()
    if change != 'uncommitted_move':
        commit(root)
    if change == 'edited_then_reverted':
        (root / 'new.py').write_bytes(original)
        commit(root)
    if change == 'moved_twice':
        (root / 'new.py').rename(root / 'second.py')
        commit(root)
    if change == 'destination_deleted':
        (root / 'new.py').unlink()
    if change == 'destination_dirty':
        (root / 'new.py').write_text('uncommitted edit\n', encoding='utf-8')
    eligible = () if change == 'destination_excluded' else ('new.py', 'second.py')
    assert moved(root, proof, eligible=eligible) is None


def test_a_rewritten_branch_cannot_reuse_old_ancestry(repository):
    root = repository
    proof = witness(root)
    git(root, 'checkout', '--orphan', 'unrelated')
    (root / 'old.py').rename(root / 'new.py')
    commit(root)
    assert moved(root, proof) is None


@pytest.mark.parametrize('flag', ['--assume-unchanged', '--skip-worktree'])
def test_index_flags_cannot_hide_modified_witness_or_destination_contents(repository, flag):
    root = repository
    proof = witness(root)
    git(root, 'update-index', flag, '--', 'old.py')
    original = (root / 'old.py').read_bytes()
    (root / 'old.py').write_text('hidden change\n', encoding='utf-8')
    assert witness(root) is None
    (root / 'old.py').write_bytes(original)
    git(root, 'update-index', flag.replace('--', '--no-', 1), '--', 'old.py')
    (root / 'old.py').rename(root / 'new.py')
    commit(root)
    git(root, 'update-index', flag, '--', 'new.py')
    (root / 'new.py').write_text('another hidden change\n', encoding='utf-8')
    assert moved(root, proof) is None


def test_a_merge_is_conservatively_without_a_hint(repository):
    root = repository
    proof = witness(root)
    git(root, 'checkout', '-qb', 'side')
    (root / 'old.py').rename(root / 'new.py')
    commit(root)
    git(root, 'checkout', '-q', 'main')
    git(root, 'merge', '--no-ff', '--no-edit', 'side')
    assert moved(root, proof) is None


def test_the_nearest_nested_repository_owns_the_move(repository):
    nested = repository / 'nested'
    nested.mkdir()
    git(nested, 'init', '-q')
    (nested / 'old.py').write_text('nested_contents\n', encoding='utf-8')
    commit(nested)
    proof = witness(repository, path='nested/old.py')
    assert proof is not None
    (nested / 'old.py').rename(nested / 'new.py')
    commit(nested)
    assert moved(repository, proof, eligible=('nested/new.py',)) == 'nested/new.py'


def test_a_workspace_below_the_repository_still_uses_its_owner(repository):
    root = repository / 'workspace'
    root.mkdir()
    (repository / 'old.py').rename(root / 'old.py')
    commit(repository)
    proof = witness(root)
    assert proof is not None
    (root / 'old.py').rename(root / 'new.py')
    commit(repository)
    assert moved(root, proof) == 'new.py'


@pytest.mark.parametrize('state', ['untracked', 'dirty', 'cancelled', 'expired'])
def test_unproved_presence_cannot_supply_a_move_witness(repository, state):
    if state == 'untracked':
        git(repository, 'rm', '--cached', 'old.py')
    if state == 'dirty':
        (repository / 'old.py').write_text('changed\n', encoding='utf-8')
    deadline = time.monotonic() + (-1 if state == 'expired' else 10)
    with closing(GitState(deadline=deadline, cancelled=lambda: state == 'cancelled')) as git_state:
        assert NameMoves(git_state).witness(repository, 'old.py') is None


def test_all_git_calls_share_one_remaining_time_budget(repository, monkeypatch):
    from daecore.retrieval import corpus_date

    current, remaining = [100.0], []
    execute = subprocess.run

    def run(*args, **kwargs):
        remaining.append(kwargs['timeout'])
        current[0] += 1
        return execute(*args, **kwargs)

    monkeypatch.setattr(corpus_date.time, 'monotonic', lambda: current[0])
    monkeypatch.setattr(corpus_date.subprocess, 'run', run)
    with closing(GitState(deadline=106)) as state:
        assert NameMoves(state).witness(repository, 'old.py') is None
    assert len(remaining) == 6
    assert all(timeout <= 106 - (100 + index) for index, timeout in enumerate(remaining))
