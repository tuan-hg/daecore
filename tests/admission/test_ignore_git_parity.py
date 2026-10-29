"""Workspace ignore decisions agree with `git check-ignore` on generated trees.

Each case mode builds one repository holding many generated scenarios, each
with its own folders and `.gitignore` files, plus `.git/info/exclude`, a global
excludes file, a nested repository with the other case setting and a linked
worktree. Every repository answers for its own paths in one git call, and the
rules under test read the same files themselves. Names never collide when case
is ignored, so the same trees build on every filesystem.
"""
from __future__ import annotations

import os
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from daecore.ignore_policy import WorkspaceIgnore

GIT = shutil.which('git')
pytestmark = pytest.mark.skipif(GIT is None, reason='git is not installed')

_NAMES = (
    'a', 'b', 'ab', 'Ab2', 'doc', 'x.md', 'y.LOG', 'é.md', '#n', '!m', 'a b',
    'c[1]', 'test', 'Build', 'q-r', 'Z',
)
_TOKENS = (
    'a', 'b', 'ab', 'Ab2', 'AB2', 'doc', 'DOC', 'x.md', '*.md', '*.MD', '*.LOG',
    'y.*', '?', '??', 'a?', '?.md', '??.md', '*', 'a*', '*b', 'A*', '[ab]', '[!a]',
    '[^a]*', '[a-c]', '[A-C]*', '[B-Za]*', '[A]*', '[[:alpha:]]*', '[[:upper:]]*',
    '[[:lower:]]b', '[[:digit:]]', '*[[:digit:]]', '[[:punct:]]*', '[]a]', '[!]a]',
    '[b-a]', '[--z]', 'é*', '\\#n', '#n', '\\!m', '!m', 'a\\ b', 'a b', 'c\\[1]',
    'c[[]1]', 'c[[:]1]*', 'test', 'Build', 'build', 'é.md', '\\é.md', 'a**',
    '**b', 'ab**', 'q-r', '[q]-r', 'Z', 'z',
)
_MALFORMED = ('[ab', '[[:foo:]]', 'a\\', '[[:alpha:]', '[]')
_REPOSITORY_WIDE = ('*.LOG', 'doc/', '!x.md', 'Z', 'q-r/', '[ab]/', '/f*/a', 'test')
_FIXED_TREE = (
    ('fixed/a', False), ('fixed/x.md', False), ('fixed/a b', False), ('fixed/Ab2', False),
    ('fixed/Z', False), ('fixed/doc', True), ('fixed/doc/x.md', False), ('fixed/doc/Ab2', False),
    ('fixed/b', True), ('fixed/b/a', False), ('fixed/b/doc', True), ('fixed/b/doc/x.md', False),
    ('fixed/ab', True), ('fixed/ab/b', False), ('fixed/ab/c', True), ('fixed/ab/c/b', False),
)
_FIXED_PATTERNS = (
    'a**/b', 'x**', '/**', '***/doc', 'doc/***', '**\\/x.md', 'a/**b', '[A]', '[A-Z]',
    'DOC/', '!doc/x.md', '\\', '/', '//', '!', '#n', '\\ ', 'a b  ', 'a b\\  ',
    'a\\ b\\ ', '*.md\\', '[[:upper:]]', '[[:lower:]]', '**/', '**', '\udcff*',
)


def _tree(rng: random.Random, root: str, depth: int = 0) -> list[tuple[str, bool]]:
    entries: list[tuple[str, bool]] = []
    for name in rng.sample(_NAMES, rng.randint(2, 4)):
        path = f'{root}/{name}'
        if depth < 2 and rng.random() < 0.45:
            entries.append((path, True))
            entries.extend(_tree(rng, path, depth + 1))
        else:
            entries.append((path, False))
    return entries


def _pattern(rng: random.Random) -> str:
    if rng.random() < 0.04:
        return rng.choice(_MALFORMED)
    if rng.random() < 0.04:
        return rng.choice(('', '# comment', '   '))
    parts = [rng.choice(_TOKENS) for _ in range(rng.choice((1, 1, 1, 2, 2, 3)))]
    if rng.random() < 0.3:
        parts.insert(rng.randrange(len(parts) + 1), '**')
    text = '/'.join(parts)
    if rng.random() < 0.2:
        text = '/' + text
    if rng.random() < 0.25:
        text += '/'
    if rng.random() < 0.3:
        text = '!' + text
    roll = rng.random()
    if roll < 0.05:
        text += '  '
    elif roll < 0.08:
        text += '\\ '
    return text


def _scenarios(rng: random.Random, prefix: str, count: int) -> list[tuple[list, dict[str, str]]]:
    scenarios = []
    for number in range(count):
        root = f'{prefix}{number:02d}'
        entries = _tree(rng, root)
        folders = [path for path, is_dir in entries if is_dir]
        bases = [root] + rng.sample(folders, min(len(folders), rng.choice((0, 1, 1, 2))))
        scenarios.append((entries, {
            base: '\n'.join(_pattern(rng) for _ in range(rng.randint(4, 12))) + '\n'
            for base in bases
        }))
    return scenarios


def _build(top: Path, scenarios) -> None:
    for entries, ignore_files in scenarios:
        for path, is_dir in entries:
            target = top / path
            if is_dir:
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b'')
        for base, text in ignore_files.items():
            (top / base).mkdir(parents=True, exist_ok=True)
            (top / base / '.gitignore').write_bytes(text.encode('utf-8', 'surrogateescape'))


def _git(cwd: Path, *args: str, stdin: bytes | None = None) -> subprocess.CompletedProcess:
    env = {**os.environ, 'GIT_CONFIG_NOSYSTEM': '1'}
    result = subprocess.run(
        [GIT, *args], cwd=cwd, input=stdin, capture_output=True, env=env, check=False,
    )
    assert result.returncode in (0, 1), result.stderr.decode('utf-8', 'replace')
    return result


def _git_verdicts(repo: Path, paths: list[str]) -> dict[str, tuple[bool, str]]:
    """Each path's verdict from git, with the deciding pattern for diagnostics."""
    if not paths:
        return {}
    result = _git(
        repo, 'check-ignore', '--no-index', '-v', '-n', '-z', '--stdin',
        stdin=b''.join(path.encode('utf-8') + b'\0' for path in paths),
    )
    fields = result.stdout.split(b'\0')[:-1]
    assert len(fields) == 4 * len(paths)
    verdicts = {}
    for offset in range(0, len(fields), 4):
        source, line, pattern, path = (
            item.decode('utf-8', 'replace') for item in fields[offset:offset + 4]
        )
        verdicts[path] = (bool(pattern) and not pattern.startswith('!'), f'{source}:{line}:{pattern}')
    return verdicts


def _init(repo: Path, *, ignore_case: bool) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, 'init', '-q')
    _git(repo, 'config', 'core.ignorecase', 'true' if ignore_case else 'false')


def _compare(rules: WorkspaceIgnore, entries, verdicts, offset: str = '') -> list[str]:
    mismatches = []
    for path, is_dir in entries:
        expected, reason = verdicts[path]
        if rules.is_ignored(path[len(offset):], is_dir=is_dir) is not expected:
            mismatches.append(f'{path} dir={is_dir} git={expected} ({reason})')
    return mismatches


@pytest.mark.parametrize('ignore_case', [False, True])
def test_workspace_rules_match_git(tmp_path, monkeypatch, ignore_case):
    home = tmp_path / 'home'
    (home / 'xdg' / 'git').mkdir(parents=True)
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('XDG_CONFIG_HOME', str(home / 'xdg'))
    rng = random.Random(20261029 + ignore_case)
    repo = tmp_path / 'repo'
    _init(repo, ignore_case=ignore_case)
    excludes = '\n'.join(rng.sample(_REPOSITORY_WIDE, 3)) + '\n'
    if ignore_case:
        (home / 'xdg' / 'git' / 'ignore').write_text(excludes, encoding='utf-8')
    else:
        (tmp_path / 'excludes').write_text(excludes, encoding='utf-8')
        _git(repo, 'config', 'core.excludesFile', str(tmp_path / 'excludes'))
    (repo / '.git' / 'info' / 'exclude').write_text(
        '\n'.join(rng.sample(_REPOSITORY_WIDE, 3)) + '\n', encoding='utf-8',
    )

    scenarios = _scenarios(rng, 's', 50)
    # One fixed scenario per pattern, so a broad pattern cannot hide the rest.
    for number, pattern in enumerate(_FIXED_PATTERNS):
        root = f'f{number:02d}'
        entries = [(root + path[len('fixed'):], is_dir) for path, is_dir in _FIXED_TREE]
        scenarios.append((entries, {root: pattern + '\n'}))
    _build(repo, scenarios)
    nested = repo / 'nest'
    _init(nested, ignore_case=not ignore_case)
    nested_scenarios = _scenarios(rng, 'n', 10)
    _build(nested, nested_scenarios)

    outer_entries = [entry for entries, _files in scenarios for entry in entries]
    outer = _git_verdicts(repo, [path for path, _is_dir in outer_entries] + ['nest'])
    inner = _git_verdicts(
        nested, [path for entries, _files in nested_scenarios for path, _is_dir in entries],
    )
    rules = WorkspaceIgnore(repo)
    mismatches = _compare(rules, outer_entries, outer)
    for entries, _files in nested_scenarios:
        for path, is_dir in entries:
            expected = outer['nest'][0] or inner[path][0]
            if rules.is_ignored(f'nest/{path}', is_dir=is_dir) is not expected:
                mismatches.append(f'nest/{path} dir={is_dir} git={expected} ({inner[path][1]})')

    # A workspace registered at a folder inside the repository; no
    # repository-wide pattern matches a scenario folder's own name.
    entries, _files = scenarios[0]
    root = entries[0][0].split('/')[0]
    mismatches += _compare(WorkspaceIgnore(repo / root), entries, outer, f'{root}/')

    # A linked worktree reads the main repository's info/exclude.
    _git(repo, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '--allow-empty', '-m', 'init')
    worktree = tmp_path / 'worktree'
    _git(repo, 'worktree', 'add', '-q', str(worktree))
    worktree_scenarios = _scenarios(rng, 'w', 10)
    _build(worktree, worktree_scenarios)
    worktree_entries = [entry for entries, _files in worktree_scenarios for entry in entries]
    mismatches += _compare(
        WorkspaceIgnore(worktree), worktree_entries,
        _git_verdicts(worktree, [path for path, _is_dir in worktree_entries]),
    )
    assert not mismatches, '\n'.join(mismatches[:25])


def test_a_symlinked_gitignore_is_skipped_like_git(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'home' / 'xdg'))
    repo = tmp_path / 'repo'
    _init(repo, ignore_case=False)
    (repo / 'rules').write_text('*.md\n', encoding='utf-8')
    try:
        (repo / '.gitignore').symlink_to(repo / 'rules')
    except OSError as exc:
        pytest.skip(f'symbolic links unavailable: {exc}')
    (repo / 'notes.md').write_text('# Notes', encoding='utf-8')
    assert _git_verdicts(repo, ['notes.md'])['notes.md'][0] is False
    assert WorkspaceIgnore(repo).is_ignored('notes.md') is False
