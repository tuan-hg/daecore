"""Exact runtime-pointer restoration used by paired profile recovery."""
from __future__ import annotations

import pytest

from daecore.daemon import runtime
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope


def _transition_scope():
    return operation_scope(
        INTERNAL_OPERATION_TYPES['execution-profile-transition'],
        initiator=Initiator.INTERNAL,
    )


def test_restore_sets_exact_target_without_leaving_a_rollback_marker(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    first = tmp_path / 'runtime' / 'first'
    second = tmp_path / 'runtime' / 'second'
    first.mkdir(parents=True)
    second.mkdir()
    with _transition_scope():
        runtime.flip_to(first)
        runtime.flip_to(second)
        runtime.restore_current_target(first)

    assert runtime.current_target() == first.resolve()
    assert not (tmp_path / 'runtime' / 'current.rollback').exists()


def test_restore_none_returns_to_the_pre_managed_runtime_state(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    target = tmp_path / 'runtime' / 'candidate'
    target.mkdir(parents=True)
    with _transition_scope():
        runtime.flip_to(target)
        runtime.restore_current_target(None)

    assert runtime.current_target() is None
    assert not (tmp_path / 'runtime' / 'current.rollback').exists()


def test_operator_rollback_refuses_a_different_corpus_realization(
    tmp_path, monkeypatch,
):
    from daecore.cli import runtime_commands
    from daecore.inference import profile

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    profile.invalidate_cache()
    profile.write_activation(
        requested_mode='auto', requested_source='auto',
        profile=profile.get_profile('dml.v1'), runtime_target=None,
        onnx_runtime_version='1.24.4', selection_reason='test',
        verification_detail='test',
    )
    target = tmp_path / 'runtime' / 'cpu-target'
    target.mkdir(parents=True)
    monkeypatch.setattr(
        'daecore.inference.accelerator.inspect_runtime_identity',
        lambda _path: ('cpu', '1.24.4'),
    )
    with pytest.raises(RuntimeError, match='different corpus embedding'):
        runtime_commands._resolve_rollback_profile(target)
