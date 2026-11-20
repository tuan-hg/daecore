"""The independent verifier preserves its process and failure contracts."""
from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from daecore.transfer.contracts import TransferError
from daecore.transfer.verification import verify_in_fresh_process


def test_workspace_package_cannot_forge_a_publication_identity(tmp_path, monkeypatch):
    shadow = tmp_path / 'workspace' / 'daecore'
    shadow.mkdir(parents=True)
    marker = tmp_path / 'imported'
    (shadow / '__init__.py').write_text(
        f'open({str(marker)!r}, "w").close()\n'
        'print(\'{"ok": true}\')\nraise SystemExit(0)\n',
    )
    monkeypatch.chdir(shadow.parent)
    monkeypatch.setenv('PYTHONPATH', str(shadow.parent))
    with pytest.raises(TransferError, match='fresh-process verification failed'):
        verify_in_fresh_process(tmp_path / 'unpublished-home', expected={})
    assert not marker.exists(), 'workspace package replaced the independent verifier'


@pytest.mark.parametrize(('payload_bytes', 'timeout'), [
    (-1, 600.0), (0, 600.0), (4 * 1024 * 1024, 601.0), (10**15, 86400.0),
])
def test_verification_launch_preserves_payload_home_and_bounded_timeout(
    tmp_path, monkeypatch, payload_bytes, timeout,
):
    expected = {'records': 'expected-identity'}
    calls = []

    def run(command, **options):
        calls.append((command, options))
        return SimpleNamespace(returncode=0, stdout=b'progress\n{"ok": true}\n')

    monkeypatch.setattr(subprocess, 'run', run)
    verify_in_fresh_process(tmp_path, expected=expected, payload_bytes=payload_bytes, projects=('ws-a', 'ws-b'), scopes=('ws-b',))
    [(command, options)] = calls
    assert command[0] == sys.executable
    assert '-I' in command
    assert json.loads(options['input']) == {'home': str(tmp_path), 'expected': expected, 'projects': ['ws-a', 'ws-b'], 'scopes': ['ws-b']}
    assert options['env']['DAECORE_HOME'] == str(tmp_path)
    assert options['timeout'] == timeout
    assert options['capture_output'] is True
    assert options['check'] is False


@pytest.mark.parametrize(('failure', 'cause'), [
    (OSError('cannot launch'), 'system error'),
    (subprocess.TimeoutExpired('verifier', 600), 'timed out'),
])
def test_launch_and_timeout_failures_remain_typed(tmp_path, monkeypatch, failure, cause):
    def run(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(subprocess, 'run', run)
    with pytest.raises(TransferError) as caught:
        verify_in_fresh_process(tmp_path, expected={})
    assert str(caught.value) == f'fresh-process verification could not run: {cause}'
    assert caught.value.__cause__ is failure


@pytest.mark.parametrize(('code', 'stdout', 'detail'), [
    (0, b'', 'verifier exited 0'),
    (0, b'not-json', 'verifier exited 0'),
    (0, b'[]', 'verifier exited 0'),
    (0, b'{"ok": 1}', 'verifier exited 0'),
    (0, b'{"ok": false, "detail": "record identities differ"}', 'record identities differ'),
    (2, b'{"ok": true}', 'verifier exited 2'),
])
def test_readback_requires_zero_exit_and_an_explicit_success(
    tmp_path, monkeypatch, code, stdout, detail,
):
    monkeypatch.setattr(
        subprocess, 'run', lambda *_args, **_kwargs: SimpleNamespace(returncode=code, stdout=stdout),
    )
    with pytest.raises(TransferError) as caught:
        verify_in_fresh_process(tmp_path, expected={})
    assert str(caught.value) == f'fresh-process verification failed: {detail}'
