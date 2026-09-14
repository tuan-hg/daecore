"""Transfer cleanup preserves recovery dependencies and survives process death."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.transfer.cleanup import collect_transfer_artifacts
from daecore.transfer.contracts import Endpoint
from daecore.transfer.request import ReceiveRequestState, new_receive_request, receive_file_bytes
from daecore.work import WorkArea


@pytest.mark.parametrize('phase,expired,removed', [
    ('listening', True, True), ('bound', True, True),
    ('received', True, False), ('published', True, False),
    ('listening', False, False), ('unknown', True, False),
])
def test_only_expired_invitations_are_released(tmp_path, monkeypatch, artifact_prune_authority, phase, expired, removed):
    from daecore.security import key_material

    master = bytes(range(32))
    key = key_material.derive_transfer_key(master)
    home = tmp_path / 'home'
    now = datetime.now(UTC) - timedelta(days=2) if expired else datetime.now(UTC)
    request, private_key = new_receive_request(endpoint=Endpoint('192.0.2.1', 4711), now=now)
    with ReceiveRequestState.create(
        home, key, request=request, private_key_pem=private_key,
        receive_file=tmp_path / 'receive.json',
        receive_file_sha256=hashlib.sha256(receive_file_bytes(request)).hexdigest(),
    ) as state:
        state._set_many({'phase': phase})
        path = state.path
    before = path.read_bytes()
    monkeypatch.setattr(key_material, 'resolve_master', lambda **_: SimpleNamespace(key=master))
    monkeypatch.setattr(key_material, 'bootstrap_master', lambda **_: pytest.fail('cleanup provisioned a key'))
    outcomes = collect_transfer_artifacts(home)
    assert not [outcome for outcome in outcomes if outcome.status == 'failed'], outcomes
    assert path.exists() is not removed
    if not removed:
        assert path.read_bytes() == before
    else:
        assert not list((home / 'work').glob('transfer-receive-*'))
        assert sum(item.bytes_removed for item in outcomes) >= len(before)


def test_missing_key_preserves_request_and_cleans_old_plaintext(tmp_path, monkeypatch, artifact_prune_authority):
    from daecore.security import key_material

    home = tmp_path / 'home'
    request, private_key = new_receive_request(endpoint=Endpoint('192.0.2.1', 4711), now=datetime.now(UTC))
    with ReceiveRequestState.create(
        home, b'k' * 32, request=request, private_key_pem=private_key,
        receive_file=tmp_path / 'receive.json', receive_file_sha256='a' * 64,
    ) as state:
        path = state.path
    import os

    legacy = home / 'transfer' / request.request_id
    legacy.parent.mkdir()
    with WorkArea(home).open(path.parent.parent) as group:
        os.replace(group.payload, legacy)
        group.release()
    path = legacy / 'state.enc'
    residue = legacy / ('.request-key-' + 'a' * 16 + '.pem')
    residue.write_bytes(private_key)
    before = path.read_bytes()
    def missing(**_):
        raise key_material.KeyMaterialUnavailableError('missing')
    monkeypatch.setattr(key_material, 'resolve_master', missing)
    monkeypatch.setattr(key_material, 'bootstrap_master', lambda **_: pytest.fail('cleanup provisioned a key'))
    outcomes = collect_transfer_artifacts(home)
    assert any(result.status == 'retained' and 'key unavailable' in result.reason for result in outcomes)
    assert path.read_bytes() == before
    assert not residue.exists()


def test_tls_key_left_by_hard_exit_is_removed_without_another_receive(tmp_path):
    home = tmp_path / 'home'
    code = '''
import os, ssl, sys
from pathlib import Path
from datetime import UTC, datetime
from daecore.transfer.contracts import Endpoint
from daecore.transfer.request import new_receive_request, certificate_pem
from daecore.transfer import wire
request, key = new_receive_request(endpoint=Endpoint('192.0.2.1', 4711), now=datetime.now(UTC))
def crash(self, **kwargs):
    os._exit(77)
ssl.SSLContext.load_cert_chain = crash
home = Path(sys.argv[1])
wire.server_context(certificate_pem(request.certificate_der), key, home=home, request_id=request.request_id)
'''
    child = subprocess.run([sys.executable, '-c', code, str(home)], capture_output=True, text=True, timeout=30)
    assert child.returncode == 77, child.stdout + child.stderr
    keys = list(home.glob('work/transfer-tls-*/payload/key.pem'))
    assert len(keys) == 1 and b'PRIVATE KEY' in keys[0].read_bytes()
    assert [result.status for result in WorkArea(home).collect()] == ['removed']
    assert not list(home.glob('work/transfer-tls-*'))


def _saved_request(home, *, expired=False, legacy=False):
    import os

    request, private_key = new_receive_request(
        endpoint=Endpoint('127.0.0.1', 8765),
        now=(datetime.now(UTC) - timedelta(days=2) if expired else datetime.now(UTC)).replace(microsecond=0),
    )
    with ReceiveRequestState.create(
        home, b'k' * 32, request=request, private_key_pem=private_key,
        receive_file=home / 'receive.json', receive_file_sha256='a' * 64,
    ) as state:
        path = state.path
    if legacy:
        destination = home / 'transfer' / request.request_id
        destination.parent.mkdir(exist_ok=True)
        with WorkArea(home).open(path.parent.parent) as group:
            os.replace(group.payload, destination)
            group.release()
        path = destination / 'state.enc'
    return request, path


@pytest.mark.parametrize('legacy', [False, True])
def test_request_removal_waits_for_the_last_real_reader(tmp_path, legacy):
    from daecore.transfer.request import remove_request_state

    home = tmp_path / 'home'
    request, path = _saved_request(home, legacy=legacy)
    with ReceiveRequestState.open(home, b'k' * 32, request.request_id, read_only=True) as reader:
        with pytest.raises(OSError, match='cleanup'):
            remove_request_state(home, request.request_id)
        assert reader.request() == request
        assert path.exists()
    if legacy:
        remove_request_state(home, request.request_id)
    assert not path.exists()


def test_new_legacy_reader_cannot_enter_while_removal_moves_the_request(tmp_path, monkeypatch):
    import os

    from daecore.transfer.request import remove_request_state

    home = tmp_path / 'home'
    request, path = _saved_request(home, legacy=True)
    original = os.replace
    observed = []
    code = '''
import sys
from pathlib import Path
from daecore.transfer.request import ReceiveRequestState
from daecore.transfer.contracts import TransferRefusal
try:
    ReceiveRequestState.open(Path(sys.argv[1]), b'k' * 32, sys.argv[2], read_only=True, timeout=0.0)
except TransferRefusal as exc:
    assert exc.code == 'destination_busy', exc.code
    print('reader refused')
else:
    raise AssertionError('reader entered during deletion')
'''

    def replacing(source, destination):
        if source == path.parent:
            child = subprocess.run([sys.executable, '-c', code, str(home), request.request_id],
                                   capture_output=True, text=True, timeout=20)
            assert child.returncode == 0, child.stdout + child.stderr
            observed.append(child.stdout.strip())
        return original(source, destination)

    monkeypatch.setattr(os, 'replace', replacing)
    remove_request_state(home, request.request_id)
    assert observed == ['reader refused']
    assert not path.exists()


def test_cleanup_advances_past_retained_requests_after_restart(tmp_path, monkeypatch, artifact_prune_authority):
    from daecore.security import key_material

    home = tmp_path / 'home'
    paths = {}
    for _ in range(3):
        request, path = _saved_request(home, expired=True)
        paths[request.request_id] = path
    request_ids = sorted(paths)
    for request_id in request_ids[:2]:
        with ReceiveRequestState.open(home, b'k' * 32, request_id) as state:
            state._set_many({'phase': 'received'})
    monkeypatch.setattr(key_material, 'resolve_master', lambda **_: SimpleNamespace(key=b'm' * 32))
    monkeypatch.setattr(key_material, 'derive_transfer_key', lambda _: b'k' * 32)
    # Exactly one request per pass, retaining the production clock and I/O.
    for _ in range(3):
        outcomes = collect_transfer_artifacts(home, seconds=0.0)
        assert not [item for item in outcomes if item.status == 'failed'], outcomes
    assert all(paths[key].is_file() for key in request_ids[:2])
    assert not paths[request_ids[-1]].exists()
    assert (home / 'transfer' / '.cleanup-cursor').read_text() == request_ids[-1]


def test_damaged_request_ownership_does_not_block_independent_cleanup(tmp_path, monkeypatch, artifact_prune_authority):
    from daecore.security import key_material
    from daecore.transfer.request import find_request_states

    home = tmp_path / 'home'
    _request, damaged = _saved_request(home, expired=True)
    _request, valid = _saved_request(home, expired=True)
    (damaged.parent.parent / 'control.json').write_bytes(b'broken ownership')
    before = damaged.read_bytes()
    with pytest.raises(RuntimeError, match='unreadable'):
        find_request_states(home)
    monkeypatch.setattr(key_material, 'resolve_master', lambda **_: SimpleNamespace(key=b'm' * 32))
    monkeypatch.setattr(key_material, 'derive_transfer_key', lambda _: b'k' * 32)
    outcomes = collect_transfer_artifacts(home)
    assert any(item.status == 'failed' and item.path == damaged for item in outcomes), outcomes
    assert damaged.read_bytes() == before
    assert not valid.exists()


def test_partial_request_removal_keeps_its_byte_count_and_retry(tmp_path, monkeypatch, artifact_prune_authority):
    from pathlib import Path

    from daecore.security import key_material

    home = tmp_path / 'home'
    _request, path = _saved_request(home, expired=True)
    size = path.stat().st_size
    group = path.parent.parent
    original = Path.unlink

    def held_control(path, *args, **kwargs):
        if path == group / 'control.json':
            raise PermissionError('control file is held')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(key_material, 'resolve_master', lambda **_: SimpleNamespace(key=b'm' * 32))
    monkeypatch.setattr(key_material, 'derive_transfer_key', lambda _: b'k' * 32)
    monkeypatch.setattr(Path, 'unlink', held_control)
    outcomes = collect_transfer_artifacts(home)
    assert any(item.status == 'failed' and item.bytes_removed >= size for item in outcomes), outcomes
    assert group.exists()
    monkeypatch.setattr(Path, 'unlink', original)
    assert any(item.status == 'removed' and item.path == group for item in WorkArea(home).collect())
    assert not group.exists()
