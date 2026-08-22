"""Profile-transition refresh owns one runtime/index activation boundary."""
from __future__ import annotations

import contextlib
import os
from types import SimpleNamespace

import pytest

from daecore.inference import profile


def _record(profile_id: str, runtime_target: str):
    return profile.build_activation_record(
        requested_mode='auto',
        requested_source='auto',
        profile=profile.get_profile(profile_id),
        runtime_target=runtime_target,
        onnx_runtime_version='1.24.4',
        selection_reason='test',
        verification_detail='test',
    )


def test_parent_completion_launches_vector_rebuild_through_candidate(
    tmp_path, monkeypatch,
):
    from daecore.cli.retrieval_commands import refresh

    candidate = tmp_path / 'runtime' / 'candidate'
    candidate.mkdir(parents=True)
    plan = SimpleNamespace(
        candidate=candidate, profile_id='dml.v1', mode='dml',
    )
    monkeypatch.setattr(
        'daecore.inference.profile.transition.plan_pending_completion',
        lambda: plan,
    )
    monkeypatch.setattr(
        'daecore.inference.profile.active_profile',
        lambda: SimpleNamespace(provenance='record'),
    )
    commands = []
    monkeypatch.setattr(
        refresh.subprocess,
        'run',
        lambda command, **_kwargs: commands.append(command)
        or SimpleNamespace(returncode=0),
    )

    assert refresh._maybe_complete_pending_profile_transition(cold=False) == 0
    assert commands == [[
        str(candidate / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')),
        '-m', 'daecore', 'refresh', '--reembed-only',
        '--_complete-profile-transition',
    ]]


def test_parent_preserves_a_successful_partial_candidate_verdict(
    tmp_path, monkeypatch,
):
    from daecore.cli import exit_codes
    from daecore.cli.retrieval_commands import refresh

    candidate = tmp_path / 'candidate'
    candidate.mkdir()
    monkeypatch.setattr(
        'daecore.inference.profile.transition.plan_pending_completion',
        lambda: SimpleNamespace(candidate=candidate, profile_id='dml.v1'),
    )
    monkeypatch.setattr(
        'daecore.daemon.status.build_snapshot', lambda: {'alive': True},
    )
    monkeypatch.setattr(
        refresh.subprocess, 'run',
        lambda *_args, **_kwargs: SimpleNamespace(returncode=exit_codes.DRIFT),
    )

    assert refresh._maybe_complete_pending_profile_transition(
        cold=False,
    ) == exit_codes.DRIFT


def test_parent_completion_recovers_and_verifies_a_completed_pair(monkeypatch):
    from daecore.cli.retrieval_commands import refresh

    journal = SimpleNamespace(daemon_was_running=True)
    monkeypatch.setattr(
        'daecore.inference.profile.transition.read_transition_journal',
        lambda: journal,
    )
    monkeypatch.setattr(
        'daecore.inference.profile.transition.recover_incomplete_transition',
        lambda: 'completed-pair',
    )
    monkeypatch.setattr(
        refresh, '_profile_transition_authority', contextlib.nullcontext,
    )
    monkeypatch.setattr(
        refresh.subprocess, 'run',
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(
        'daecore.cli.update_commands._verify_activated_daemon',
        lambda executable, profile_id: (executable, profile_id) == ('daecore', 'dml.v1'),
    )

    recovered, detail = refresh._recover_failed_candidate_completion(
        SimpleNamespace(profile_id='dml.v1'), daemon_was_running=True,
    )

    assert recovered
    assert detail == 'the complete new pair was recovered and verified'


def test_parent_refuses_completion_when_prior_daemon_state_is_unknown(
    tmp_path, monkeypatch,
):
    from daecore.cli import exit_codes
    from daecore.cli.retrieval_commands import refresh

    candidate = tmp_path / 'candidate'
    candidate.mkdir()
    monkeypatch.setattr(
        'daecore.inference.profile.transition.plan_pending_completion',
        lambda: SimpleNamespace(candidate=candidate, profile_id='dml.v1'),
    )
    monkeypatch.setattr(
        'daecore.daemon.status.build_snapshot',
        lambda: (_ for _ in ()).throw(RuntimeError('status unavailable')),
    )
    monkeypatch.setattr(
        refresh.subprocess, 'run',
        lambda *_args, **_kwargs: pytest.fail('candidate was launched'),
    )

    assert refresh._maybe_complete_pending_profile_transition(
        cold=False,
    ) == exit_codes.FAILED


def test_failed_new_pair_verification_reports_old_daemon_restart_failure(
    monkeypatch,
):
    from daecore.cli.retrieval_commands import refresh

    journal = SimpleNamespace(daemon_was_running=True)
    monkeypatch.setattr(
        'daecore.inference.profile.transition.read_transition_journal',
        lambda: journal,
    )
    monkeypatch.setattr(
        'daecore.inference.profile.transition.recover_incomplete_transition',
        lambda: 'completed-pair',
    )
    restored = []
    monkeypatch.setattr(
        'daecore.inference.profile.transition.rollback_transition',
        restored.append,
    )
    monkeypatch.setattr(
        refresh, '_profile_transition_authority', contextlib.nullcontext,
    )
    results = iter((0, 7))
    monkeypatch.setattr(
        refresh.subprocess, 'run',
        lambda *_args, **_kwargs: SimpleNamespace(returncode=next(results)),
    )
    monkeypatch.setattr(
        'daecore.cli.update_commands._verify_activated_daemon',
        lambda *_args: False,
    )

    recovered, detail = refresh._recover_failed_candidate_completion(
        SimpleNamespace(profile_id='dml.v1'), daemon_was_running=True,
    )

    assert not recovered
    assert restored == [journal]
    assert 'daemon did not restart' in detail


def test_cold_refresh_refuses_to_waste_work_while_transition_is_pending(
    tmp_path, monkeypatch,
):
    from daecore.cli import exit_codes
    from daecore.cli.retrieval_commands import refresh

    candidate = tmp_path / 'candidate'
    candidate.mkdir()
    monkeypatch.setattr(
        'daecore.inference.profile.transition.plan_pending_completion',
        lambda: SimpleNamespace(candidate=candidate, profile_id='dml.v1'),
    )

    assert refresh._maybe_complete_pending_profile_transition(
        cold=True,
    ) == exit_codes.FAILED


def test_corrupt_profile_state_blocks_refresh(tmp_path, monkeypatch):
    from daecore.cli import exit_codes
    from daecore.cli.retrieval_commands import refresh

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    state = profile.state_path()
    state.write_text('{broken', encoding='utf-8')
    profile.invalidate_cache()

    assert refresh._maybe_complete_pending_profile_transition(
        cold=False,
    ) == exit_codes.FAILED


def test_pair_activator_journals_both_pointers_before_moving_either(
    tmp_path, monkeypatch,
):
    from daecore.cli.retrieval_commands import refresh
    from daecore.inference.profile import transition

    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    profile.invalidate_cache()
    old_runtime = home / 'runtime' / 'old'
    new_runtime = home / 'runtime' / 'new'
    old_runtime.mkdir(parents=True)
    new_runtime.mkdir(parents=True)
    old_index = home / 'index.db.gen-0007'
    new_index = home / 'index.db.gen-0008'
    old_index.touch()
    new_index.touch()
    previous = _record('cpu.v1', str(old_runtime))
    profile.restore_record(previous)
    plan = SimpleNamespace(
        candidate=new_runtime,
        profile_id='dml.v1',
        served_generation=7,
        activation_record=lambda: _record('dml.v1', str(new_runtime)),
    )
    activator = refresh._PendingPairActivation(plan, previous)
    monkeypatch.setattr(
        refresh, '_profile_transition_authority', contextlib.nullcontext,
    )
    monkeypatch.setattr(
        'daecore.daemon.status.build_snapshot', lambda: {'alive': False},
    )
    monkeypatch.setattr(
        'daecore.cli.update_commands._stop_daemon', lambda: False,
    )
    monkeypatch.setattr(
        'daecore.daemon.runtime.current_target', lambda: old_runtime,
    )
    events = []
    monkeypatch.setattr(
        'daecore.daemon.runtime.flip_to',
        lambda target: events.append(('runtime', target)),
    )
    monkeypatch.setattr(
        'daecore.storage.index_generations.read_pointer',
        lambda _base: SimpleNamespace(generation=7, path=old_index),
    )
    pointer = SimpleNamespace(generation=8, path=new_index)
    monkeypatch.setattr(
        'daecore.storage.index_generations.commit_generation',
        lambda base, target, **_kwargs: events.append(('index', base, target))
        or pointer,
    )
    monkeypatch.setattr(
        'daecore.testing.crashpoints.crashpoint',
        lambda name: events.append(('crashpoint', name)),
    )

    installed = activator.activate(home / 'index.db', new_index, None)

    assert installed is pointer
    journal = transition.read_transition_journal()
    assert journal.old_runtime_target == str(old_runtime)
    assert journal.new_runtime_target == str(new_runtime)
    assert journal.old_index_target == str(old_index)
    assert journal.new_index_target == str(new_index)
    assert events.index(('runtime', new_runtime)) < events.index(
        ('index', home / 'index.db', new_index)
    )
    assert profile.active_profile().profile.profile_id == 'dml.v1'
    assert activator.verify_or_rollback()
    assert transition.read_transition_journal() is None
    assert activator.update_lock_handle is None


def test_offline_fence_may_have_stopped_the_daemon_before_activation(
    tmp_path, monkeypatch,
):
    from daecore.cli.retrieval_commands import refresh

    old_runtime = tmp_path / 'runtime' / 'old'
    new_runtime = tmp_path / 'runtime' / 'new'
    old_runtime.mkdir(parents=True)
    new_runtime.mkdir(parents=True)
    old_index = tmp_path / 'index.db.gen-0001'
    old_index.touch()
    previous = _record('cpu.v1', str(old_runtime))
    plan = SimpleNamespace(
        served_generation=1,
        candidate=new_runtime,
        activation_record=lambda: _record('dml.v1', str(new_runtime)),
    )
    activator = refresh._PendingPairActivation(plan, previous)
    activator.daemon_was_running = True
    snapshots = iter(({'alive': False},))
    monkeypatch.setattr(
        'daecore.daemon.status.build_snapshot', lambda: next(snapshots),
    )
    monkeypatch.setattr('daecore.cli.update_commands._stop_daemon', lambda: False)
    monkeypatch.setattr(
        'daecore.storage.index_generations.read_pointer',
        lambda _base: SimpleNamespace(generation=1, path=old_index),
    )
    monkeypatch.setattr(
        'daecore.daemon.runtime.current_target', lambda: old_runtime,
    )
    monkeypatch.setattr(
        'daecore.inference.profile.transition.write_transition_journal',
        lambda _journal: (_ for _ in ()).throw(RuntimeError('reached journal')),
    )
    monkeypatch.setattr(
        refresh, '_profile_transition_authority', contextlib.nullcontext,
    )

    # Reaching journal publication proves "already stopped by the fence" was
    # accepted instead of being mistaken for a failed stop.
    with pytest.raises(RuntimeError, match='reached journal'):
        activator.activate(tmp_path / 'index.db', tmp_path / 'new.db', None)


def test_rollback_restarts_the_previous_daemon(tmp_path, monkeypatch):
    from daecore.cli.retrieval_commands import refresh

    journal = SimpleNamespace()
    activator = refresh._PendingPairActivation(SimpleNamespace(), SimpleNamespace())
    activator.journal = journal
    activator.daemon_was_running = True
    monkeypatch.setattr(
        refresh, '_profile_transition_authority', contextlib.nullcontext,
    )
    restored = []
    monkeypatch.setattr(
        'daecore.inference.profile.transition.rollback_transition',
        restored.append,
    )
    commands = []
    monkeypatch.setattr(
        refresh.subprocess, 'run',
        lambda command, **_kwargs: commands.append(command)
        or SimpleNamespace(returncode=0),
    )

    assert activator.rollback()
    assert restored == [journal]
    assert commands == [['daecore', 'restart']]
    assert activator.journal is None


def test_pair_activation_refuses_a_source_generation_changed_during_reembed(
    tmp_path, monkeypatch,
):
    from daecore.cli.retrieval_commands import refresh

    pointer = SimpleNamespace(generation=7, path=tmp_path / 'index.db.gen-0007')
    activator = refresh._PendingPairActivation(
        SimpleNamespace(served_generation=7), SimpleNamespace(),
    )
    connection = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(
        'daecore.storage.open_db_readonly', lambda _base: connection,
    )
    monkeypatch.setattr(
        'daecore.storage.get_meta', lambda _conn, _key: 'newer-write',
    )

    with pytest.raises(RuntimeError, match='changed while its replacement'):
        activator._verify_source_generation(
            tmp_path / 'index.db',
            pointer,
            expected_source_rebuild_nonce='copied-write',
        )
