"""Broken, slow and out-of-date replies must never authorize removal."""
import sys
import time
from dataclasses import replace

import pytest

from daecore.workspace.availability import removal_due
from daecore.workspace.filesystem import root_identity
from daecore.workspace.probes import RootProbePool, probe_workspaces
from daecore.workspace.registry import WorkspaceEntry

_PEER = r"""
import sys, time
source = sys.stdin.buffer
sink = sys.stdout.buffer

def send(data):
    sink.write(len(data).to_bytes(4, 'little') + data)
    sink.flush()

def read():
    return source.read(int.from_bytes(source.read(4), 'little'))

def partial():
    sink.write(b'\x01\0')
    sink.flush()
    time.sleep(60)
"""


def _peer(monkeypatch, tmp_path, code):
    path = tmp_path / 'peer.py'
    path.write_text(_PEER + code, encoding='utf-8')
    monkeypatch.setattr('daecore.workspace._checker.command',
                        lambda: [sys._base_executable, '-I', '-S', str(path)])


@pytest.fixture
def due(tmp_path):
    return WorkspaceEntry('ws-00000000', 'example', str(tmp_path), root_identity=root_identity(tmp_path),
                          missing_since=1., availability='missing')


def test_missing_checker_cannot_start_a_python_worker(tmp_path, monkeypatch, due):
    from daecore import relay_payload

    package = tmp_path / 'src' / 'daecore'
    (package / 'workspace').mkdir(parents=True)
    (tmp_path / 'pyproject.toml').touch()
    (tmp_path / 'filesystem').mkdir()
    (tmp_path / 'filesystem' / 'Cargo.toml').touch()
    monkeypatch.setattr('daecore.workspace._checker.__file__', str(package / 'workspace' / '_checker.py'))
    monkeypatch.setenv('PATH', str(tmp_path))
    (tmp_path / relay_payload.CHECKER).touch()
    with pytest.raises(FileNotFoundError, match='cargo build'):
        probe_workspaces([due])
    (tmp_path / 'pyproject.toml').unlink()
    with pytest.raises(RuntimeError, match='missing bundled file checker'):
        RootProbePool(folder=True)


@pytest.mark.parametrize('code', [
    'sys.exit(1)',
    'send(b"DCF0\\tready")',
    'send(b"DCF1\\tready"); read(); sys.exit(1)',
    'send(b"DCF1\\tready"); read(); partial()',
    'send(b"DCF1\\tready"); read(); sink.write(bytes([255])*4); sink.flush()',
    'send(b"DCF1\\tready"); read(); send(b"DCF1\\told\\tworkspace\\tmissing\\t\\t")',
    'send(b"DCF1\\tready"); key = read().split(b"\\t", 3); send(b"\\t".join(key[:3])+b"\\tmissing\\t\\textra")',
    'send(b"DCF1\\tready"); key = read().split(b"\\t", 4); '
    'send(b"\\t".join([*key[:3], b"present", b"0,1,2,", key[-1]]))',
])
def test_failed_exchange_cannot_remove_a_workspace(monkeypatch, tmp_path, due, code):
    _peer(monkeypatch, tmp_path, code)
    observed = probe_workspaces([due], timeout=.4)[due.workspace_id]
    assert observed.state == 'inaccessible' and observed.detail
    assert not removal_due(due, observed, now=900000)


@pytest.mark.parametrize('code', [0, 5 if sys.platform == 'win32' else 13])
def test_permission_and_traversal_failures_are_not_absence(monkeypatch, tmp_path, due, code):
    _peer(monkeypatch, tmp_path, rf"""
send(b'DCF1\tready')
parts = read().split(b'\t', 4)
send(b'\t'.join([*parts[:3], b'error', b'{code}', parts[4]]))
read()
""")
    observed = probe_workspaces([due])[due.workspace_id]
    assert observed.state == 'inaccessible' and observed.detail
    if not code:
        assert 'traversed' in observed.detail
    assert not removal_due(due, observed, now=900000)


def test_partial_readiness_and_blocked_writes_have_deadlines(monkeypatch, tmp_path, due):
    monkeypatch.setattr('daecore.workspace.probes._STARTUP_TIMEOUT', 2.)
    _peer(monkeypatch, tmp_path, 'partial()')
    assert 'startup timed out' in probe_workspaces([due])[due.workspace_id].detail
    _peer(monkeypatch, tmp_path, 'send(b"DCF1\\tready"); time.sleep(60)')
    large = replace(due, root_path=due.root_path + '/' + 'x' * 30000)
    result = probe_workspaces([large], timeout=.4)[large.workspace_id]
    assert result.state == 'inaccessible' and 'timed out' in result.detail


def test_superseded_entry_cannot_apply_an_old_missing_reply(monkeypatch, tmp_path, due):
    marker = tmp_path / 'received'
    _peer(monkeypatch, tmp_path, r"""
from pathlib import Path
send(b'DCF1\tready')
key = read().split(b'\t', 3)
folder = Path(__file__).parent
(folder / 'received').touch()
while not (folder / 'release').exists():
    time.sleep(.01)
send(b'\t'.join(key[:3]) + b'\tmissing\t\t')
Path(__file__).with_name('replied').touch()
read()
""")
    pool = RootProbePool(workers=1)
    try:
        deadline = time.monotonic() + 15
        while not marker.exists() and time.monotonic() < deadline:
            assert pool.poll([due]) == ()
            time.sleep(.01)
        assert marker.exists()
        (tmp_path / 'release').touch()
        while not (tmp_path / 'replied').exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert (tmp_path / 'replied').exists()
        assert pool.poll([replace(due, disabled=True)]) == ()
    finally:
        pool.close()
