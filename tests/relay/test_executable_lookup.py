"""Automatic executable lookup never grants the workspace execution authority."""
import os
from contextlib import closing
from pathlib import Path

import pytest

from daecore.relay_support import startup
from tests.relay._support import load_relay


@pytest.mark.parametrize('bundled', [False, True])
@pytest.mark.parametrize('name', ['uv', 'powershell', 'nvidia-smi', 'daecore', 'git', 'taskkill'])
def test_lookup_skips_current_and_relative_directories(tmp_path, monkeypatch, bundled, name):
    resolve = (load_relay() if bundled else startup).find_executable
    monkeypatch.chdir(tmp_path)
    suffix = '.exe' if os.name == 'nt' else ''
    local = tmp_path / (name + suffix)
    local.write_bytes(b'untrusted workspace executable')
    local.chmod(0o755)
    relative = tmp_path / 'tools'
    relative.mkdir()
    (relative / local.name).write_bytes(b'untrusted relative PATH executable')
    (relative / local.name).chmod(0o755)
    trusted = tmp_path / 'trusted'
    trusted.mkdir()
    monkeypatch.setenv('PATH', os.pathsep.join(('', '.', 'tools', str(trusted))))
    assert resolve(name) is None
    approved = trusted / local.name
    approved.write_bytes(b'explicit absolute PATH executable')
    approved.chmod(0o755)
    assert Path(resolve(name)) == approved
    assert resolve(str(approved)) == str(approved)
    assert resolve('tools/' + local.name) is None


def test_git_consumers_never_launch_a_workspace_program(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from daecore.daemon.update import committed_revision
    from daecore.retrieval.corpus_date import GitState
    from daecore.workspace.identity import describe_root

    local = tmp_path / ('git.exe' if os.name == 'nt' else 'git')
    local.write_bytes(b'workspace program')
    local.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PATH', os.pathsep.join(('', '.', 'tools')))
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout='a' * 40, stderr='')

    monkeypatch.setattr('subprocess.run', run)
    assert describe_root(tmp_path).git_remote is None
    with closing(GitState()) as state:
        assert state.repository(tmp_path) is None
    assert committed_revision(tmp_path) is None
    assert calls == []

    trusted = tmp_path / 'installed'
    trusted.mkdir()
    executable = trusted / local.name
    executable.write_bytes(b'program in explicit absolute PATH')
    executable.chmod(0o755)
    monkeypatch.setenv('PATH', str(trusted))
    assert committed_revision(tmp_path) == 'a' * 40
    describe_root(tmp_path)
    with closing(GitState()) as state:
        state.repository(tmp_path)
    assert len(calls) >= 3
    assert all(Path(command[0]) == executable for command in calls)
