from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest


def test_create_false_absent_returns_none_without_creating_file(monkeypatch, tmp_path):
    from daecore.security.home_identity import home_id_path, load_home_id

    monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)

    assert load_home_id(create=False) is None
    assert not home_id_path().exists()


def test_create_true_mints_valid_identity_and_reuses_it(monkeypatch, tmp_path):
    from daecore.security.home_identity import home_id_path, load_home_id

    monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)

    first = load_home_id(create=True)
    second = load_home_id(create=True)

    assert re.fullmatch(r'[0-9a-f]{32}', first)
    assert second == first
    payload = json.loads(home_id_path().read_text(encoding='utf-8'))
    assert payload['version'] == 1
    assert payload['home_id'] == first
    assert payload['created_at'].endswith('Z')


def test_created_payload_has_trailing_newline(monkeypatch, tmp_path):
    from daecore.security.home_identity import home_id_path, load_home_id

    monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)

    load_home_id(create=True)

    assert home_id_path().read_bytes().endswith(b'\n')


def test_malformed_identity_raises_and_leaves_file_byte_identical(monkeypatch, tmp_path):
    from daecore.security.home_identity import (
        HomeIdentityError,
        home_id_path,
        load_home_id,
    )

    monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)
    path = home_id_path()
    path.parent.mkdir(parents=True)
    malformed = b'{"version":1,"home_id":"not-a-uuid"}\n'
    path.write_bytes(malformed)

    with pytest.raises(HomeIdentityError, match=re.escape(str(path))):
        load_home_id(create=True)

    assert path.read_bytes() == malformed


def test_write_failure_after_temp_create_leaves_no_poison_final(monkeypatch, tmp_path):
    """F7 regression: a failure while writing the temp file must not
    poison the final path. Against the pre-fix implementation (which
    opened the final directly with O_CREAT|O_EXCL and wrote into it in
    place) this exact injection leaves a 0-byte final file behind, and
    every later read of it raises HomeIdentityError permanently -- the
    fix must confine the damage to the (fully disposable) temp file."""
    from daecore.security.home_identity import home_id_path, load_home_id

    monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)
    path = home_id_path()

    real_fdopen = os.fdopen

    def failing_fdopen(fd, mode):
        stream = real_fdopen(fd, mode)

        def failing_write(_data):
            raise OSError('simulated write failure')

        stream.write = failing_write
        return stream

    with monkeypatch.context() as ctx:
        ctx.setattr(os, 'fdopen', failing_fdopen)
        with pytest.raises(OSError, match='simulated write failure'):
            load_home_id(create=True)

    # No poison: the final never came into existence, and the temp file
    # created before the failed write was cleaned up, not left behind.
    assert not path.exists()
    assert list(path.parent.iterdir()) == []

    # A later attempt (fdopen restored) still mints a valid identity.
    recovered = load_home_id(create=True)
    assert re.fullmatch(r'[0-9a-f]{32}', recovered)
    assert path.exists()


def test_no_hardlink_fallback_write_failure_removes_poison_final(
    monkeypatch,
    tmp_path,
):
    """A failed atomic no-replace publication must leave no final identity."""
    from daecore.security.home_identity import home_id_path, load_home_id

    monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)
    path = home_id_path()
    def no_hardlinks(_src, _dst):
        raise OSError('hard links unsupported')

    def fail_atomic_publish(_src, _dst):
        raise OSError('simulated atomic publish failure')

    monkeypatch.setattr(os, 'link', no_hardlinks)
    monkeypatch.setattr(os, 'rename', fail_atomic_publish)

    with pytest.raises(OSError, match='simulated atomic publish failure'):
        load_home_id(create=True)

    assert not path.exists()
    assert list(path.parent.iterdir()) == []


@pytest.mark.skipif(os.name != 'nt', reason='Windows no-replace rename semantics')
def test_no_hardlink_fallback_publishes_fully_formed_final(monkeypatch, tmp_path):
    from daecore.security.home_identity import home_id_path, load_home_id

    monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)
    path = home_id_path()
    real_rename = os.rename
    observed = []

    monkeypatch.setattr(
        os,
        'link',
        lambda _src, _dst: (_ for _ in ()).throw(OSError('unsupported')),
    )

    def observe_atomic_publish(src, dst):
        observed.append((Path(src).read_bytes(), Path(dst).exists()))
        real_rename(src, dst)

    monkeypatch.setattr(os, 'rename', observe_atomic_publish)

    home_id = load_home_id(create=True)

    payload = json.loads(path.read_text(encoding='utf-8'))
    assert observed and observed[0][1] is False
    assert json.loads(observed[0][0])['home_id'] == home_id
    assert payload['home_id'] == home_id


def test_concurrent_create_resolves_to_existing_winner_and_cleans_temp(monkeypatch, tmp_path):
    """Two create=True callers racing the no-clobber publish: the loser's
    hard-link attempt raises FileExistsError once the winner's file has
    landed, and the loser must adopt the winner's id instead of minting
    its own -- and must leave no stray temp file behind."""
    from daecore.security.home_identity import home_id_path, load_home_id

    monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)
    path = home_id_path()

    winner_payload = {
        'version': 1,
        'home_id': 'a' * 32,
        'created_at': '2020-01-01T00:00:00Z',
    }
    winner_body = (json.dumps(winner_payload, sort_keys=True) + '\n').encode('utf-8')

    def fake_link(src, dst):
        # Simulate a concurrent creator publishing first, landing between
        # our own mkstemp call and our own link attempt.
        Path(dst).write_bytes(winner_body)
        raise FileExistsError(17, 'File exists')

    monkeypatch.setattr(os, 'link', fake_link)

    result = load_home_id(create=True)

    assert result == 'a' * 32
    assert path.read_bytes() == winner_body
    # Only the winner's file remains -- our own temp file was cleaned up.
    assert list(path.parent.iterdir()) == [path]
