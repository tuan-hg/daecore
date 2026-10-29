"""Ignore matching agrees with `git check-ignore` on generated trees.

Each case mode builds one repository holding many generated scenarios, each
with its own folders and `.gitignore` files, and asks git about every path in
one call. Names never collide when case is ignored, so the same trees build on
every filesystem.
"""
from __future__ import annotations

import os
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from daecore.ignore_policy import IgnoreRules, PatternList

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
_FIXED_TREE = (
    ('fixed/a', False), ('fixed/x.md', False), ('fixed/a b', False), ('fixed/Ab2', False),
    ('fixed/Z', False), ('fixed/doc', True), ('fixed/doc/x.md', False), ('fixed/doc/Ab2', False),
    ('fixed/b', True), ('fixed/b/a', False), ('fixed/b/doc', True), ('fixed/b/doc/x.md', False),
    ('fixed/ab', True), ('fixed/ab/b', False), ('fixed/ab/c', True), ('fixed/ab/c/b', False),
)
_FIXED_PATTERNS = (
    'a**/b', 'x**', '/**', '***/doc', 'doc/***', '**\\/x.md', 'a/**b', '[A]', '[A-Z]',
    'DOC/', '!doc/x.md', '\\', '/', '//', '!', '#n', '\\ ', 'a b  ', 'a b\\  ',
    'a\\ b\\ ', '*.md\\', '[[:upper:]]', '[[:lower:]]', '**/', '**',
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


def _scenario(rng: random.Random, root: str) -> tuple[list[tuple[str, bool]], dict[str, str]]:
    entries = _tree(rng, root)
    folders = [path for path, is_dir in entries if is_dir]
    bases = [root] + rng.sample(folders, min(len(folders), rng.choice((0, 1, 1, 2))))
    ignore_files = {
        base: '\n'.join(_pattern(rng) for _ in range(rng.randint(4, 12))) + '\n'
        for base in bases
    }
    return entries, ignore_files


def _build(repo: Path, entries, ignore_files) -> None:
    for path, is_dir in entries:
        target = repo / path
        if is_dir:
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b'')
    for base, text in ignore_files.items():
        (repo / base).mkdir(parents=True, exist_ok=True)
        (repo / base / '.gitignore').write_bytes(text.encode('utf-8'))


def _git(repo: Path, *args: str, stdin: bytes | None = None) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        'GIT_CONFIG_NOSYSTEM': '1',
        'GIT_CONFIG_GLOBAL': str(repo.parent / 'empty-gitconfig'),
    }
    return subprocess.run(
        [GIT, *args], cwd=repo, input=stdin, capture_output=True, env=env, check=False,
    )


def _git_verdicts(repo: Path, paths: list[str]) -> dict[str, tuple[bool, str]]:
    """Each path's verdict from git, with the deciding pattern for diagnostics."""
    result = _git(
        repo, 'check-ignore', '--no-index', '-v', '-n', '-z', '--stdin',
        stdin=b''.join(path.encode('utf-8') + b'\0' for path in paths),
    )
    assert result.returncode in (0, 1), result.stderr.decode('utf-8', 'replace')
    fields = result.stdout.split(b'\0')[:-1]
    assert len(fields) == 4 * len(paths)
    verdicts = {}
    for offset in range(0, len(fields), 4):
        source, line, pattern, path = (item.decode('utf-8') for item in fields[offset:offset + 4])
        verdicts[path] = (bool(pattern) and not pattern.startswith('!'), f'{source}:{line}:{pattern}')
    return verdicts


@pytest.mark.parametrize('ignore_case', [False, True])
def test_generated_patterns_match_git(tmp_path, ignore_case):
    (tmp_path / 'empty-gitconfig').write_bytes(b'')
    repo = tmp_path / 'repo'
    repo.mkdir()
    assert _git(repo, 'init', '-q').returncode == 0
    for key, value in (
        ('core.ignorecase', 'true' if ignore_case else 'false'),
        ('core.excludesFile', str(tmp_path / 'no-excludes-file')),
    ):
        assert _git(repo, 'config', key, value).returncode == 0

    rng = random.Random(20261029 + ignore_case)
    scenarios = [_scenario(rng, f's{number:02d}') for number in range(60)]
    # One fixed scenario per pattern, so a broad pattern cannot hide the rest.
    for number, pattern in enumerate(_FIXED_PATTERNS):
        root = f'f{number:02d}'
        entries = [(root + path[len('fixed'):], is_dir) for path, is_dir in _FIXED_TREE]
        scenarios.append((entries, {root: pattern + '\n'}))
    for entries, ignore_files in scenarios:
        _build(repo, entries, ignore_files)

    verdicts = _git_verdicts(
        repo, [path for entries, _files in scenarios for path, _is_dir in entries],
    )
    mismatches = []
    for entries, ignore_files in scenarios:
        rules = IgnoreRules(tuple(
            PatternList(text, base=base, ignore_case=ignore_case)
            for base, text in sorted(ignore_files.items(), key=lambda item: item[0].count('/'))
        ))
        for path, is_dir in entries:
            expected, reason = verdicts[path]
            if rules.is_ignored(path, is_dir=is_dir) is not expected:
                mismatches.append(f'{path} dir={is_dir} git={expected} ({reason})')
    assert not mismatches, '\n'.join(mismatches[:25])
