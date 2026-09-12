"""Exact runtime-pointer restoration used by paired profile recovery."""
from __future__ import annotations

import os

import pytest

from daecore.daemon import activation, runtime
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope


def _transition_scope():
    return operation_scope(
        INTERNAL_OPERATION_TYPES['execution-profile-transition'],
        initiator=Initiator.INTERNAL,
    )


def _offline_seams(**overrides):
    """Owner seams that keep a transition off every real process boundary."""
    defaults = {
        'snapshot_alive': lambda: True,
        'stop_daemon': lambda **_kwargs: True,
        'wait_down': lambda: None,
        'publish_relay': lambda _target: None,
        'restart_daemon': lambda _exe: True,
        'verify_daemon': lambda _exe, _profile_id: True,
    }
    defaults.update(overrides)
    return activation.ActivationSeams(**defaults)


def _candidate_exe(target):
    name = 'Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore'
    return str(target / name)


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


@pytest.mark.skipif(os.name == 'nt', reason='directory fsync is a POSIX durability operation')
def test_restore_flushes_both_pointer_and_rollback_directory_changes(tmp_path, monkeypatch):
    import stat

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    first, second = tmp_path / 'runtime/first', tmp_path / 'runtime/second'
    first.mkdir(parents=True)
    second.mkdir()
    with _transition_scope():
        runtime.flip_to(first)
        runtime.flip_to(second)
    real_fsync = os.fsync
    flushed_directories = []

    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            flushed_directories.append(os.fstat(fd).st_ino)
        return real_fsync(fd)

    monkeypatch.setattr(os, 'fsync', fsync)
    with _transition_scope():
        runtime.restore_current_target(first)

    assert runtime.current_target() == first.resolve()
    assert not (tmp_path / 'runtime/current.rollback').exists()
    assert flushed_directories == [(tmp_path / 'runtime').stat().st_ino] * 2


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


def test_restore_can_recreate_the_exact_broken_managed_pointer(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    candidate = tmp_path / 'runtime' / 'candidate'
    candidate.mkdir(parents=True)
    missing_predecessor = tmp_path / 'runtime' / 'missing-predecessor'
    with _transition_scope():
        runtime.flip_to(candidate)
        runtime.restore_current_target(missing_predecessor)

    assert runtime.pointer_target(tmp_path / 'runtime') == missing_predecessor.resolve()
    assert not missing_predecessor.exists()
