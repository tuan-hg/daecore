"""The `CLAUDE.md` probe grants Git ONE repository, not every repository.

`_git_visible_claude_md_paths` runs Git against an operator-designated root
and has to survive Git's dubious-ownership refusal, which fires whenever the
repository directory's owner differs from the current user — routine on
Windows for a repo created from an elevated shell. It used to pass
`safe.directory=*`, telling Git to trust every repository on the machine for
the life of those commands. It now names the one repository being read.

The narrowing is only safe if it still satisfies Git on the branch it exists
for. A grant that quietly stops matching does not fail loudly: the probe
returns None and the caller falls back to an `os.scandir` crawl that takes
minutes on a workspace with a multi-gigabyte ignored corpus. So these tests
drive the REFUSAL itself, by hiding any global grant behind an isolated HOME
— the same condition the production comment describes.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from daecore.setup.detection import _repository_grant

REPO = Path(__file__).resolve().parents[2]


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    """Environment where no global `safe.directory` grant is visible."""
    env = os.environ.copy()
    home = tmp_path / 'git-home'
    home.mkdir(parents=True, exist_ok=True)
    env['HOME'] = str(home)
    env['USERPROFILE'] = str(home)
    env.pop('GIT_CONFIG_GLOBAL', None)
    return env


def _ls_files(
    grant: str | None,
    env: dict[str, str],
    cwd: Path,
    *pathspecs: str,
) -> subprocess.CompletedProcess:
    args = ['git']
    if grant is not None:
        args += ['-c', f'safe.directory={grant}']
    args += [
        '-c', 'core.fsmonitor=false', '-C', str(cwd),
        'ls-files', '-z', '--cached', '--',
        *(pathspecs or ('CLAUDE.md', ':(glob)**/CLAUDE.md')),
    ]
    return subprocess.run(args, capture_output=True, env=env, timeout=120)


@pytest.fixture
def refusing_env(tmp_path):
    """An environment where Git actually refuses without a grant.

    Skips rather than passes when the refusal cannot be produced — a machine
    where Git never refuses cannot say anything about whether a grant works,
    and a green result there would be pure noise.
    """
    env = _isolated_env(tmp_path)
    env['GIT_TEST_ASSUME_DIFFERENT_OWNER'] = '1'
    probe = _ls_files(None, env, REPO)
    if probe.returncode == 0:
        pytest.skip('git does not refuse this repository; the grant is untestable here')
    if b'dubious ownership' not in probe.stderr:
        pytest.skip(
            'git did not reproduce the dubious-ownership refusal: '
            + probe.stderr.decode(errors='replace')
        )
    return env


def test_the_narrowed_grant_satisfies_the_refusal(refusing_env):
    granted = _ls_files(_repository_grant(REPO), refusing_env, REPO)
    assert granted.returncode == 0, granted.stderr.decode(errors='replace')


def test_it_returns_the_same_files_the_wildcard_did(refusing_env):
    """Byte-equality over real tracked files, not an empty pathspec result."""
    pathspec = ':(glob)src/**/*.py'
    narrowed = _ls_files(_repository_grant(REPO), refusing_env, REPO, pathspec)
    wildcard = _ls_files('*', refusing_env, REPO, pathspec)
    assert narrowed.returncode == wildcard.returncode == 0
    assert narrowed.stdout
    assert narrowed.stdout == wildcard.stdout


def test_a_grant_for_a_subdirectory_would_not_have_worked(refusing_env):
    """Why the helper walks up instead of granting what it was handed.

    This is the failure the narrowing could have introduced, shown rather
    than asserted in a comment: naming a directory inside the repository
    satisfies nothing, because Git matches the root it discovered.
    """
    subdirectory = REPO / 'src'
    assert subdirectory.is_dir()
    naive = _ls_files(subdirectory.as_posix(), refusing_env, subdirectory)
    assert naive.returncode != 0

    correct = _ls_files(_repository_grant(subdirectory), refusing_env, subdirectory)
    assert correct.returncode == 0, correct.stderr.decode(errors='replace')


def test_the_grant_resolves_to_the_repository_root_from_anywhere_inside():
    expected = REPO.as_posix()
    assert _repository_grant(REPO) == expected
    assert _repository_grant(REPO / 'src') == expected
    assert _repository_grant(REPO / 'src' / 'daecore' / 'setup') == expected


def test_a_root_in_no_repository_grants_itself_inertly(tmp_path):
    """Git fails there for its own reasons; the grant must not crash or widen."""
    lonely = tmp_path / 'not-a-repo'
    lonely.mkdir()
    grant = _repository_grant(lonely)
    assert grant != '*'
    # tmp_path may itself sit under a repository on some machines; the
    # contract is only that the answer is a concrete path, never a wildcard.
    assert Path(grant).is_absolute()


def test_every_git_invocation_carries_the_narrow_grant(tmp_path, monkeypatch):
    """The call site, not just the helper.

    Checked by capturing the argv the probe actually builds — a source-text
    search would pin the file's location instead of its behavior, and would
    go red on a move that changed nothing.
    """
    from daecore.setup import detection

    seen: list[list[str]] = []

    def _capture(command, **kwargs):
        seen.append(list(command))
        return subprocess.CompletedProcess(command, 0, stdout=b'', stderr=b'')

    monkeypatch.setattr(detection.subprocess, 'run', _capture)
    detection._git_visible_claude_md_paths(REPO)

    assert len(seen) == 3
    expected = f'safe.directory={_repository_grant(REPO)}'
    for command in seen:
        assert 'safe.directory=*' not in command
        assert expected in command
        assert 'core.fsmonitor=false' in command


def test_filesystem_fallback_matches_git_repository_boundaries(tmp_path, monkeypatch):
    """Descend into registered submodules, not independent nested repositories."""
    from daecore.setup import detection

    root = tmp_path / 'outer'
    (root / '.git' / 'modules' / 'libs' / 'sub').mkdir(parents=True)
    (root / '.git' / 'worktrees' / 'linked').mkdir(parents=True)
    (root / 'CLAUDE.md').write_text('outer\n', encoding='utf-8')

    submodule = root / 'libs' / 'sub'
    submodule.mkdir(parents=True)
    (submodule / '.git').write_text(
        'gitdir: ../../.git/modules/libs/sub\n', encoding='utf-8',
    )
    (submodule / 'CLAUDE.md').write_text('submodule\n', encoding='utf-8')

    standalone = root / 'vendor' / 'standalone'
    (standalone / '.git').mkdir(parents=True)
    (standalone / 'CLAUDE.md').write_text('standalone\n', encoding='utf-8')

    linked = root / 'linked'
    linked.mkdir()
    (linked / '.git').write_text(
        f'gitdir: {(root / ".git" / "worktrees" / "linked").as_posix()}\n',
        encoding='utf-8',
    )
    (linked / 'CLAUDE.md').write_text('linked\n', encoding='utf-8')

    monkeypatch.setattr(detection, '_git_visible_claude_md_paths', lambda _root: None)

    assert detection.iter_claude_md_paths(root) == [
        root / 'CLAUDE.md',
        submodule / 'CLAUDE.md',
    ]


def test_filesystem_fallback_stops_at_a_repository_inside_a_non_repo_holder(
    tmp_path, monkeypatch,
):
    from daecore.setup import detection

    holder = tmp_path / 'projects'
    holder.mkdir()
    (holder / 'CLAUDE.md').write_text('holder\n', encoding='utf-8')
    nested = holder / 'repo'
    (nested / '.git').mkdir(parents=True)
    (nested / 'CLAUDE.md').write_text('nested\n', encoding='utf-8')
    monkeypatch.setattr(detection, '_git_visible_claude_md_paths', lambda _root: None)

    assert detection.iter_claude_md_paths(holder) == [holder / 'CLAUDE.md']


@pytest.mark.skipif(sys.platform != 'win32', reason='posix path form is a Windows concern')
def test_the_grant_uses_the_form_git_reports():
    """Git names the repository with forward slashes even on Windows."""
    assert '\\' not in _repository_grant(REPO)
