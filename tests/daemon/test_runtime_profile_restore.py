"""Exact runtime-pointer restoration used by paired profile recovery."""
from __future__ import annotations

import os

from daecore.daemon import activation, runtime
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from tests._helpers.execution_profile import allow_cpu_rollback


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
    synced = []
    monkeypatch.setattr(runtime, '_fsync_parent', synced.append)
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
    assert tmp_path / 'runtime' / 'current' in synced
    assert tmp_path / 'runtime' / 'current.rollback' in synced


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


def test_operator_rollback_refuses_a_different_corpus_realization(
    tmp_path, monkeypatch,
):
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
    marker = tmp_path / 'runtime' / 'current.rollback'
    marker.write_text(f'{target}\n', encoding='utf-8')
    monkeypatch.setattr(
        'daecore.inference.accelerator.inspect_runtime_identity',
        lambda _path: ('cpu', '1.24.4'),
    )

    def _refuse_stop(**_kwargs):
        raise AssertionError('the daemon was stopped for a refused rollback')

    outcome = activation.rollback_to_recorded_predecessor(
        seams=_offline_seams(stop_daemon=_refuse_stop),
    )

    assert outcome.status == 'refused-state'
    assert 'different corpus embedding' in outcome.detail
    assert 'daecore update --accelerator cpu' in outcome.detail
    # Nothing authoritative moved: the marker survives for a later attempt.
    assert marker.exists()


def test_operator_rollback_refuses_a_marker_outside_runtime_custody(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    current = tmp_path / 'runtime' / 'daecore-1.1.0'
    current.mkdir(parents=True)
    with _transition_scope():
        runtime.flip_to(current)
    outside = tmp_path / 'operator-directory'
    outside.mkdir()
    marker = tmp_path / 'runtime' / 'current.rollback'
    marker.write_text(f'{outside}\n', encoding='utf-8')
    inspected = []
    monkeypatch.setattr(
        'daecore.inference.accelerator.inspect_runtime_identity',
        lambda path: inspected.append(path),
    )

    outcome = activation.rollback_to_recorded_predecessor()

    assert outcome.status == 'refused-state'
    assert 'outside the managed runtime root' in outcome.detail
    assert runtime.current_target() == current.resolve()
    assert inspected == []
    assert marker.exists()


def test_operator_rollback_refuses_to_publish_stale_update_provenance(
    tmp_path, monkeypatch,
):
    from daecore.daemon import update

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    current = tmp_path / 'runtime' / 'daecore-1.1.0'
    predecessor = tmp_path / 'runtime' / 'daecore-1.0.0'
    current.mkdir(parents=True)
    with _transition_scope():
        runtime.flip_to(current)
    allow_cpu_rollback(monkeypatch, predecessor)
    update.write_update_state(update.UpdateState(
        source_kind='published', installed_version='1.1.0',
        runtime_target=str(current),
    ))

    outcome = activation.rollback_to_recorded_predecessor()

    assert outcome.status == 'refused-state'
    assert 'no exact installation provenance' in outcome.detail
    assert runtime.current_target() == current.resolve()
    assert update.read_update_state().runtime_target == str(current)


def test_operator_rollback_commits_and_records_both_sides_of_the_flip(
    tmp_path, monkeypatch,
):
    """The owner's rollback flips, verifies, and consumes the marker.

    The recorded event must name two DIFFERENT directories: the target is
    the runtime rolled back TO, the prior is what was active immediately
    before the flip. Reusing the post-flip pointer for both collapses them.
    """
    from daecore.inference import profile

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    profile.invalidate_cache()
    previous = tmp_path / 'runtime' / 'daecore-1.1.0'
    restored = tmp_path / 'runtime' / 'daecore-1.0.0'
    previous.mkdir(parents=True)
    with _transition_scope():
        runtime.flip_to(previous)
    allow_cpu_rollback(monkeypatch, restored)
    events: list[dict] = []
    monkeypatch.setattr(
        'daecore.observability.event_log.append_daemon_event',
        lambda kind, level, **fields: (
            events.append({'kind': kind, 'level': level, **fields}), True
        )[1],
    )
    restarts: list[str] = []

    outcome = activation.rollback_to_recorded_predecessor(
        seams=_offline_seams(
            restart_daemon=lambda exe: restarts.append(exe) or True,
        ),
    )

    assert outcome.status == 'committed'
    assert outcome.target_dir == restored
    assert outcome.daemon_restarted
    assert restored.name in outcome.detail
    assert runtime.current_target() == restored.resolve()
    assert profile.active_profile().profile.profile_id == 'cpu.v1'
    rollbacks = [event for event in events if event['kind'] == 'update.rollback']
    assert len(rollbacks) == 1
    assert rollbacks[0]['level'] == 'info'
    assert rollbacks[0]['target_dir'] == str(restored)
    assert rollbacks[0]['prior_dir'] == str(previous)
    assert rollbacks[0]['target_dir'] != rollbacks[0]['prior_dir']
    assert restarts == [_candidate_exe(restored)]
    # Commit consumes every transition-only artifact.
    assert not (tmp_path / 'runtime' / 'current.rollback').exists()
    assert activation.read_transition_journal() is None


def test_operator_rollback_restores_service_after_a_partial_stop_failure(
    tmp_path, monkeypatch,
):
    from daecore.inference import profile

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    profile.invalidate_cache()
    current = tmp_path / 'runtime' / 'daecore-1.1.0'
    predecessor = tmp_path / 'runtime' / 'daecore-1.0.0'
    current.mkdir(parents=True)
    current_exe = current / ('Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore')
    current_exe.parent.mkdir(parents=True)
    current_exe.touch()
    with _transition_scope():
        runtime.flip_to(current)
    allow_cpu_rollback(monkeypatch, predecessor)
    alive = {'value': True}
    restarts = []

    def _partial_stop(**_kwargs):
        alive['value'] = False
        raise RuntimeError('shutdown acknowledgement was lost')

    outcome = activation.rollback_to_recorded_predecessor(seams=_offline_seams(
        snapshot_alive=lambda: alive['value'], stop_daemon=_partial_stop,
        restart_daemon=lambda exe: (
            restarts.append(exe), alive.__setitem__('value', True), True
        )[-1],
    ))

    assert outcome.status == 'failed'
    assert runtime.current_target() == current.resolve()
    assert restarts == [_candidate_exe(current)]
    assert activation.read_transition_journal() is None
    assert (tmp_path / 'runtime' / 'current.rollback').exists()


def test_operator_rollback_refuses_while_a_transition_is_journaled(
    tmp_path, monkeypatch,
):
    from daecore.inference import profile

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    profile.invalidate_cache()
    pending = tmp_path / 'runtime' / 'daecore-1.2.0'
    pending.mkdir(parents=True)
    record = profile.build_activation_record(
        requested_mode='auto', requested_source='auto',
        profile=profile.get_profile('cpu.v1'), runtime_target=str(pending),
        onnx_runtime_version='1.24.4', selection_reason='test',
        verification_detail='test',
    )
    activation.write_transition_journal(
        activation.TransitionJournal(
            phase='runtime-flip',
            status='activating',
            owner_pid=os.getpid(),
            daemon_was_running=False,
            old_runtime_target=None,
            new_runtime_target=str(pending),
            new_record=record.payload(),
            previous_record=None,
        ),
    )

    outcome = activation.rollback_to_recorded_predecessor()

    assert outcome.status == 'refused-state'
    assert 'already journaled' in outcome.detail
    assert 'daecore update' in outcome.detail
    assert activation.read_transition_journal() is not None
