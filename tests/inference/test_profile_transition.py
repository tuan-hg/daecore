"""Transition journal convergence and pending-completion planning.

The journal's recovery decides by the runtime pointer's actual position, so
each crash boundary is exercised by placing the pointer where the crash
would have left it and asserting the state converges to one complete pair.
"""
from __future__ import annotations

import os

import pytest

import daecore.inference.profile as profile
from daecore.inference.profile import transition
from daecore.inference.profile.contracts import ProfileError


def _record(profile_id='dml.v1', runtime_target='C:/rt/daecore-1.0+dml'):
    return profile.build_activation_record(
        requested_mode='auto',
        requested_source='auto',
        profile=profile.get_profile(profile_id),
        runtime_target=runtime_target,
        onnx_runtime_version='1.24.4',
        selection_reason='test',
        verification_detail='test',
    )


def _journal(tmp_path, old, new, new_record, previous=None):
    transition.write_transition_journal(
        transition.TransitionJournal(
            phase='runtime-flip',
            owner_pid=os.getpid(),
            daemon_was_running=False,
            old_runtime_target=str(old) if old else None,
            new_runtime_target=str(new),
            new_record=new_record.payload(),
            previous_record=previous.payload() if previous else None,
        ),
        tmp_path,
    )


def _pair_journal(tmp_path, old_runtime, new_runtime, old_index, new_index):
    previous = _record('cpu.v1', str(old_runtime))
    profile.restore_record(previous, tmp_path)
    journal = transition.TransitionJournal(
        phase='pair-activation',
        owner_pid=os.getpid(),
        daemon_was_running=False,
        old_runtime_target=str(old_runtime),
        new_runtime_target=str(new_runtime),
        new_record=_record('dml.v1', str(new_runtime)).payload(),
        previous_record=previous.payload(),
        index_base=str(tmp_path / 'index.db'),
        old_index_target=str(old_index),
        new_index_target=str(new_index),
    )
    transition.write_transition_journal(journal, tmp_path)
    return journal


def test_journal_round_trips_and_validates_records(tmp_path):
    record = _record()
    _journal(tmp_path, 'C:/rt/daecore-0.9', 'C:/rt/daecore-1.0+dml', record)
    read = transition.read_transition_journal(tmp_path)
    assert read.phase == 'runtime-flip'
    assert read.new_runtime_target == 'C:/rt/daecore-1.0+dml'
    assert profile.record_from_payload(read.new_record).active_profile == 'dml.v1'
    transition.clear_transition_journal(tmp_path)
    assert transition.read_transition_journal(tmp_path) is None


def test_journal_refuses_a_payload_that_cannot_round_trip(tmp_path):
    record = _record()
    broken = record.payload()
    broken.pop('requested_mode')
    with pytest.raises(ValueError):
        transition.write_transition_journal(
            transition.TransitionJournal(
                phase='runtime-flip',
                owner_pid=os.getpid(),
                daemon_was_running=False,
                old_runtime_target=None,
                new_runtime_target='C:/rt/x',
                new_record=broken,
                previous_record=None,
            ),
            tmp_path,
        )


def test_recovery_refuses_a_journal_owned_by_another_live_process(
    tmp_path, monkeypatch,
):
    old_target = tmp_path / 'runtime' / 'old'
    new_target = tmp_path / 'runtime' / 'new'
    old_record = _record('cpu.v1', str(old_target))
    profile.restore_record(old_record, tmp_path)
    journal = transition.TransitionJournal(
        phase='runtime-flip', owner_pid=4242, daemon_was_running=True,
        old_runtime_target=str(old_target), new_runtime_target=str(new_target),
        new_record=_record('dml.v1', str(new_target)).payload(),
        previous_record=old_record.payload(),
    )
    transition.write_transition_journal(journal, tmp_path)
    monkeypatch.setattr('daecore.daemon.filelock.pid_is_alive', lambda _pid: True)

    with pytest.raises(ProfileError, match='live process 4242'):
        transition.recover_incomplete_transition(
            tmp_path, runtime_current=lambda: old_target,
        )
    assert transition.read_transition_journal(tmp_path) is not None


def test_crash_before_the_flip_abandons_and_keeps_the_old_record(tmp_path):
    old_target = tmp_path / 'runtime' / 'daecore-0.9'
    old_record = _record('cpu.v1', str(old_target))
    profile.restore_record(old_record, tmp_path)
    new_target = tmp_path / 'runtime' / 'daecore-1.0+dml'
    _journal(
        tmp_path, old_target, new_target,
        _record('dml.v1', str(new_target)), old_record,
    )

    outcome = transition.recover_incomplete_transition(
        tmp_path,
        runtime_current=lambda: old_target,
    )

    assert outcome == 'abandoned'
    assert transition.read_transition_journal(tmp_path) is None
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.v1'


def test_unrelated_runtime_target_preserves_the_journal(tmp_path):
    old_target = tmp_path / 'runtime' / 'old'
    new_target = tmp_path / 'runtime' / 'new'
    unrelated = tmp_path / 'runtime' / 'other'
    previous = _record('cpu.v1', str(old_target))
    profile.restore_record(previous, tmp_path)
    _journal(
        tmp_path, old_target, new_target,
        _record('dml.v1', str(new_target)), previous,
    )

    with pytest.raises(ProfileError, match='unrelated runtime target'):
        transition.recover_incomplete_transition(
            tmp_path, runtime_current=lambda: unrelated,
        )

    assert transition.journal_path(tmp_path).exists()
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.v1'


def test_crash_after_the_flip_completes_the_new_record(tmp_path):
    old_record = _record('cpu.v1', 'C:/rt/daecore-0.9')
    profile.restore_record(old_record, tmp_path)
    new_target = tmp_path / 'runtime' / 'daecore-1.0+dml'
    _journal(
        tmp_path, 'C:/rt/daecore-0.9', new_target,
        _record('dml.v1', str(new_target)), old_record,
    )

    outcome = transition.recover_incomplete_transition(
        tmp_path, runtime_current=lambda: new_target,
    )

    assert outcome == 'completed'
    assert transition.read_transition_journal(tmp_path) is None
    active = profile.active_profile(tmp_path)
    assert active.profile.profile_id == 'dml.v1'
    assert active.record.active_runtime['runtime_target'] == str(new_target)


def test_recovery_is_idempotent_after_completion(tmp_path):
    new_target = tmp_path / 'runtime' / 'daecore-1.0+dml'
    _journal(tmp_path, None, new_target, _record('dml.v1', str(new_target)))
    first = transition.recover_incomplete_transition(
        tmp_path, runtime_current=lambda: new_target,
    )
    second = transition.recover_incomplete_transition(
        tmp_path, runtime_current=lambda: new_target,
    )
    assert (first, second) == ('completed', None)


def test_malformed_journal_fails_closed_without_touching_state(tmp_path):
    old_record = _record('cpu.v1', 'C:/rt/daecore-0.9')
    profile.restore_record(old_record, tmp_path)
    transition.journal_path(tmp_path).write_text('{broken', encoding='utf-8')

    with pytest.raises(ProfileError, match='unreadable'):
        transition.recover_incomplete_transition(
            tmp_path, runtime_current=lambda: None,
        )

    assert transition.journal_path(tmp_path).exists()
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.v1'


def test_pair_recovery_completes_only_when_both_pointers_are_new(tmp_path):
    old_runtime = tmp_path / 'runtime' / 'old'
    new_runtime = tmp_path / 'runtime' / 'new'
    old_index = tmp_path / 'index.db.gen-0001'
    new_index = tmp_path / 'index.db.gen-0002'
    for path in (old_runtime, new_runtime):
        path.mkdir(parents=True)
    for path in (old_index, new_index):
        path.touch()
    _pair_journal(tmp_path, old_runtime, new_runtime, old_index, new_index)

    outcome = transition.recover_incomplete_transition(
        tmp_path,
        runtime_current=lambda: new_runtime,
        runtime_restore=lambda _target: pytest.fail('complete pair must not roll back'),
        index_current=lambda _base: new_index,
        index_restore=lambda _base, _target: pytest.fail('complete pair must not roll back'),
    )

    assert outcome == 'completed-pair'
    assert profile.active_profile(tmp_path).profile.profile_id == 'dml.v1'


@pytest.mark.parametrize(
    ('runtime_side', 'index_side'),
    [('new', 'old'), ('old', 'new')],
)
def test_half_pair_recovery_restores_the_previous_pair(
    tmp_path, runtime_side, index_side,
):
    old_runtime = tmp_path / 'runtime' / 'old'
    new_runtime = tmp_path / 'runtime' / 'new'
    old_index = tmp_path / 'index.db.gen-0001'
    new_index = tmp_path / 'index.db.gen-0002'
    for path in (old_runtime, new_runtime):
        path.mkdir(parents=True)
    for path in (old_index, new_index):
        path.touch()
    _pair_journal(tmp_path, old_runtime, new_runtime, old_index, new_index)
    runtime_restores = []
    index_restores = []

    outcome = transition.recover_incomplete_transition(
        tmp_path,
        runtime_current=lambda: new_runtime if runtime_side == 'new' else old_runtime,
        runtime_restore=runtime_restores.append,
        index_current=lambda _base: new_index if index_side == 'new' else old_index,
        index_restore=lambda base, target: index_restores.append((base, target)),
    )

    assert outcome == 'rolled-back-pair'
    assert runtime_restores == ([old_runtime] if runtime_side == 'new' else [])
    assert index_restores == (
        [(tmp_path / 'index.db', old_index)] if index_side == 'new' else []
    )
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.v1'


def test_pending_candidate_runtime_realizes_the_pending_profile(
    tmp_path, monkeypatch,
):
    candidate = tmp_path / 'runtime' / 'daecore-1.1+cuda'
    candidate.mkdir(parents=True)
    profile.write_activation(
        requested_mode='auto',
        requested_source='auto',
        profile=profile.get_profile('dml.v1'),
        runtime_target='C:/rt/daecore-1.0+dml',
        onnx_runtime_version='1.24.4',
        selection_reason='test',
        verification_detail='test',
        home=tmp_path,
    )
    profile.record_pending(
        profile=profile.get_profile('cuda-hybrid.v1'),
        runtime_target=str(candidate),
        reason='embedding-contract-change',
        served_generation=None,
        home=tmp_path,
    )
    # Every ordinary process keeps the authoritative old profile...
    assert profile.active_profile(tmp_path).profile.profile_id == 'dml.v1'
    # ...while a process whose interpreter lives inside the staged candidate
    # realizes the pending profile — that is the "rebuild through the
    # candidate" mechanism.
    monkeypatch.setattr('sys.prefix', str(candidate))
    profile.invalidate_cache()
    active = profile.active_profile(tmp_path)
    assert active.provenance == 'pending-candidate'
    assert active.profile.profile_id == 'cuda-hybrid.v1'


class TestPendingCompletionPlan:
    def test_no_pending_means_no_plan(self, tmp_path):
        assert transition.plan_pending_completion(tmp_path) is None
        profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.FLOOR_PROFILE,
            runtime_target=None,
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
            home=tmp_path,
        )
        assert transition.plan_pending_completion(tmp_path) is None

    def test_plan_names_the_candidate_and_its_mode(self, tmp_path):
        candidate = tmp_path / 'runtime' / 'daecore-1.1+dml'
        candidate.mkdir(parents=True)
        profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.FLOOR_PROFILE,
            runtime_target=None,
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
            home=tmp_path,
        )
        profile.record_pending(
            profile=profile.get_profile('dml.v1'),
            runtime_target=str(candidate),
            reason='embedding-contract-change',
            served_generation=None,
            home=tmp_path,
        )
        plan = transition.plan_pending_completion(tmp_path)
        assert plan.candidate == candidate
        assert plan.profile_id == 'dml.v1'
        assert plan.mode == 'dml'

    def test_a_missing_candidate_names_the_restaging_repair(self, tmp_path):
        profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.FLOOR_PROFILE,
            runtime_target=None,
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
            home=tmp_path,
        )
        profile.record_pending(
            profile=profile.get_profile('dml.v1'),
            runtime_target=str(tmp_path / 'runtime' / 'gone'),
            reason='embedding-contract-change',
            served_generation=None,
            home=tmp_path,
        )
        with pytest.raises(ProfileError, match='--accelerator dml'):
            transition.plan_pending_completion(tmp_path)
