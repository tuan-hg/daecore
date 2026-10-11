"""Exact, atomic POSIX activation for a relocated Daecore home."""
from __future__ import annotations

import hashlib

import pytest


def _preimage(path):
    from daecore.cli.commands.relocate.activation import ActivationPreimage

    body = path.read_bytes()
    return ActivationPreimage(
        path=path,
        existed=True,
        sha256=hashlib.sha256(body).hexdigest(),
        body=body,
    )


def _plan(preimages, intended):
    from daecore.cli.commands.relocate.activation import ActivationPlan

    return ActivationPlan(
        supported=True,
        writable=True,
        predecessor=None,
        intended=intended,
        targets=tuple(str(item.path) for item in preimages),
        detail='test activation',
        preimages=tuple(preimages),
    )


def test_posix_activation_quotes_the_path_and_preserves_unowned_exports(tmp_path):
    from daecore.cli.commands.relocate import activation

    profile = tmp_path / '.bashrc'
    profile.write_text(
        'export DAECORE_HOME=/user-owned/value\nexport KEEP=this\n',
        encoding='utf-8',
    )
    intended = str(tmp_path / 'da"$HOME`touch nope`\'s data')
    plan = _plan((_preimage(profile),), intended)

    activation._apply_posix_activation(plan)

    body = profile.read_text(encoding='utf-8')
    assert 'export DAECORE_HOME=/user-owned/value' in body
    assert 'export KEEP=this' in body
    assert activation._owned_block_value(body, profile=profile) == intended


def test_posix_activation_restores_exact_preimages_after_a_partial_write(
    tmp_path,
    monkeypatch,
):
    from daecore import _atomic_file
    from daecore.cli.commands.relocate import activation

    first = tmp_path / '.bashrc'
    second = tmp_path / '.zshrc'
    first.write_bytes(b'first\n')
    second.write_bytes(b'second\n')
    preimages = (_preimage(first), _preimage(second))
    real_write = _atomic_file.atomic_write_bytes
    calls = 0

    def fail_second(path, body):
        nonlocal calls
        calls += 1
        if calls == 2:
            return False
        return real_write(path, body)

    monkeypatch.setattr(_atomic_file, 'atomic_write_bytes', fail_second)

    with pytest.raises(activation.ActivationError, match='restored exactly'):
        activation._apply_posix_activation(_plan(preimages, '/new/home'))

    assert first.read_bytes() == b'first\n'
    assert second.read_bytes() == b'second\n'


def test_posix_activation_refuses_a_profile_changed_after_approval(tmp_path):
    from daecore.cli.commands.relocate import activation

    profile = tmp_path / '.bashrc'
    profile.write_bytes(b'before\n')
    plan = _plan((_preimage(profile),), '/new/home')
    profile.write_bytes(b'changed\n')

    with pytest.raises(activation.ActivationError, match='changed after'):
        activation._apply_posix_activation(plan)

    assert profile.read_bytes() == b'changed\n'


def test_posix_activation_refuses_a_malformed_owned_block(tmp_path):
    from daecore.cli.commands.relocate import activation

    profile = tmp_path / '.bashrc'
    profile.write_text(
        '# >>> daecore home >>>\nexport DAECORE_HOME=/broken\n',
        encoding='utf-8',
    )

    with pytest.raises(activation.ActivationError, match='malformed'):
        activation._rewrite_posix_block(
            profile.read_text(encoding='utf-8'), '/new/home',
        )
