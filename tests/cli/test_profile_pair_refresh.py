"""Profile-transition refresh drives the one runtime-activation owner.

The refresh command asks the activation owner to complete a staged transition.
That owner launches the candidate and publishes through `PairActivationSession`.
These cases cover the
parent's decision and recovery reporting, and the session's journal, commit,
and restoration behavior as the refresh path exercises it.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon import activation
from daecore.daemon import update as daemon_update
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


def _candidate_exe(target: Path) -> str:
    name = 'Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore'
    return str(target / name)


def _transition_scope():
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    return operation_scope(
        INTERNAL_OPERATION_TYPES['execution-profile-transition'],
        initiator=Initiator.INTERNAL,
    )


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    """A private Daecore home so journal and profile reads see no ambient state."""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    profile.invalidate_cache()
    return home


# --- parent completion route ----------------------------------------------------

def test_parent_completion_launches_vector_rebuild_through_candidate(
    isolated_home, monkeypatch,
):
    from daecore.cli.retrieval_commands import refresh

    candidate = isolated_home / 'runtime' / 'candidate'
    candidate.mkdir(parents=True)
    monkeypatch.setattr(
        'daecore.daemon.activation.plan_pending_completion',
        lambda: SimpleNamespace(candidate=candidate, profile_id='vulkan.r1', mode='vulkan'),
    )
    monkeypatch.setattr(
        'daecore.inference.profile.active_profile',
        lambda: SimpleNamespace(provenance='record'),
    )
    monkeypatch.setattr(
        'daecore.daemon.status.build_snapshot', lambda: {'alive': False},
    )
    commands = []
    monkeypatch.setattr(
        activation.subprocess,
        'run',
        lambda command, **_kwargs: commands.append(command)
        or SimpleNamespace(returncode=0),
    )

    assert refresh._maybe_complete_pending_profile_transition(cold=False) == 0
    assert commands == [[
        str(candidate / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')),
        '-m', 'daecore.cli', 'refresh', '--reembed-only',
        '--_complete-profile-transition',
    ]]


def test_parent_preserves_a_successful_partial_candidate_verdict(
    isolated_home, monkeypatch,
):
    from daecore.cli import exit_codes
    from daecore.cli.retrieval_commands import refresh

    candidate = isolated_home / 'candidate'
    candidate.mkdir()
    monkeypatch.setattr(
        'daecore.daemon.activation.plan_pending_completion',
        lambda: SimpleNamespace(candidate=candidate, profile_id='vulkan.r1'),
    )
    monkeypatch.setattr(
        'daecore.daemon.status.build_snapshot', lambda: {'alive': True},
    )
    monkeypatch.setattr(
        activation.subprocess, 'run',
        lambda *_args, **_kwargs: SimpleNamespace(returncode=exit_codes.DRIFT),
    )

    assert refresh._maybe_complete_pending_profile_transition(
        cold=False,
    ) == exit_codes.DRIFT


def test_parent_recovery_restores_the_predecessor_and_keeps_candidate_pending(
    isolated_home, monkeypatch,
):
    # No recovery actor completes a transition forward. A crashed candidate
    # always converges back to the previous pair; the staged candidate stays
    # pending for the next `daecore refresh`.

    journals = iter((None, SimpleNamespace(daemon_was_running=False)))
    monkeypatch.setattr(activation, 'read_transition_journal', lambda: next(journals))
    monkeypatch.setattr(activation, 'plan_pending_completion', lambda: SimpleNamespace(
        candidate=isolated_home / 'candidate', profile_id='vulkan.r1',
    ))
    monkeypatch.setattr('daecore.daemon.status.build_snapshot', lambda: {'alive': False})
    monkeypatch.setattr(
        'daecore.daemon.activation.recover_incomplete_transition',
        lambda: 'restored-pair',
    )
    monkeypatch.setattr(
        activation.subprocess, 'run',
        lambda *_args, **_kwargs: SimpleNamespace(returncode=1),
    )

    result = activation.complete_pending_profile()

    assert result.status == 'failed'
    assert 'restored-pair' in result.detail
    assert 'the previous pair remains authoritative' in result.detail
    assert 'the candidate remains pending' in result.detail


def test_parent_refuses_completion_when_prior_daemon_state_is_unknown(
    isolated_home, monkeypatch,
):
    from daecore.cli import exit_codes
    from daecore.cli.retrieval_commands import refresh

    candidate = isolated_home / 'candidate'
    candidate.mkdir()
    monkeypatch.setattr(
        'daecore.daemon.activation.plan_pending_completion',
        lambda: SimpleNamespace(candidate=candidate, profile_id='vulkan.r1'),
    )
    monkeypatch.setattr(
        'daecore.daemon.status.build_snapshot',
        lambda: (_ for _ in ()).throw(RuntimeError('status unavailable')),
    )
    monkeypatch.setattr(
        activation.subprocess, 'run',
        lambda *_args, **_kwargs: pytest.fail('candidate was launched'),
    )

    assert refresh._maybe_complete_pending_profile_transition(
        cold=False,
    ) == exit_codes.FAILED


def test_pair_failure_renderer_keeps_incomplete_restoration_distinct(capsys):
    from daecore.cli.retrieval_commands import refresh

    pair = SimpleNamespace(outcome=activation.ActivationOutcome(
        status='restoration-failed',
        detail='the predecessor could not be restored',
        notes=('predecessor daemon did not verify',),
    ))

    refresh._render_pair_activation_failure(pair)

    err = capsys.readouterr().err
    assert 'automatic restoration is incomplete' in err
    assert 'predecessor daemon did not verify' in err
    assert 'fix: daecore update' in err
    assert 'fix: daecore doctor' in err


def test_journaled_candidate_recovery_does_not_restart_the_daemon_twice(
    isolated_home, monkeypatch,
):

    journals = iter((None, SimpleNamespace(daemon_was_running=True)))
    monkeypatch.setattr(activation, 'read_transition_journal', lambda: next(journals))
    monkeypatch.setattr(activation, 'plan_pending_completion', lambda: SimpleNamespace(
        candidate=isolated_home / 'candidate', profile_id='vulkan.r1',
    ))
    monkeypatch.setattr('daecore.daemon.status.build_snapshot', lambda: {'alive': True})
    monkeypatch.setattr(
        'daecore.daemon.activation.recover_incomplete_transition',
        lambda: 'restored-pair',
    )
    commands = []
    monkeypatch.setattr(activation.subprocess, 'run', lambda command, **_k: (
        commands.append(command) or SimpleNamespace(returncode=1)
    ))

    result = activation.complete_pending_profile()

    assert result.status == 'failed'
    assert 'restored-pair' in result.detail
    assert len(commands) == 1
    assert '--_complete-profile-transition' in commands[0]


@pytest.mark.parametrize('restarted', [True, False])
def test_candidate_failure_before_journaling_restores_prior_service(
    isolated_home, monkeypatch, restarted,
):
    monkeypatch.setattr(activation, 'plan_pending_completion', lambda: SimpleNamespace(
        candidate=isolated_home / 'candidate', profile_id='vulkan.r1',
    ))
    monkeypatch.setattr('daecore.daemon.status.build_snapshot', lambda: {'alive': True})
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=1 if len(commands) == 1 else int(not restarted))

    monkeypatch.setattr(activation.subprocess, 'run', run)
    result = activation.complete_pending_profile()

    assert result.status == 'failed'
    assert len(commands) == 2
    assert commands[1][-1] == 'restart'
    assert ('previous daemon did not restart' in result.detail) is not restarted


def test_cold_refresh_refuses_to_waste_work_while_transition_is_pending(
    isolated_home, monkeypatch,
):
    from daecore.cli import exit_codes
    from daecore.cli.retrieval_commands import refresh

    candidate = isolated_home / 'candidate'
    candidate.mkdir()
    monkeypatch.setattr(
        'daecore.daemon.activation.plan_pending_completion',
        lambda: SimpleNamespace(candidate=candidate, profile_id='vulkan.r1'),
    )

    assert refresh._maybe_complete_pending_profile_transition(
        cold=True,
    ) == exit_codes.FAILED


def test_corrupt_profile_state_blocks_refresh(isolated_home):
    from daecore.cli import exit_codes
    from daecore.cli.retrieval_commands import refresh

    profile.state_path().write_text('{broken', encoding='utf-8')
    profile.invalidate_cache()

    assert refresh._maybe_complete_pending_profile_transition(
        cold=False,
    ) == exit_codes.FAILED


def test_journaled_transition_blocks_refresh_and_points_at_update(
    isolated_home, capsys,
):
    # Refresh must never build over an unresolved transition; only the
    # activation owner may finish or unwind one.
    from daecore.cli import exit_codes
    from daecore.cli.retrieval_commands import refresh

    pending = isolated_home / 'runtime' / 'daecore-1.2.0'
    pending.mkdir(parents=True)
    activation.write_transition_journal(
        activation.TransitionJournal(
            phase='runtime-flip',
            status='activating',
            owner_pid=os.getpid(),
            daemon_was_running=False,
            old_runtime_target=None,
            new_runtime_target=str(pending),
            new_record=_record('cpu.r3', str(pending)).payload(),
            previous_record=None,
        ),
    )

    assert refresh._maybe_complete_pending_profile_transition(
        cold=False,
    ) == exit_codes.FAILED
    err = capsys.readouterr().err
    assert 'a runtime transition is already journaled' in err
    # A dead owner is recovered by the activation owner, not by a bare restart.
    assert 'the prior owner stopped' in err
    assert 'daecore update' in err


# --- PairActivationSession ------------------------------------------------------

class _PairFixture:
    """One staged pair plus the pointer seams a session moves."""

    def __init__(self, home: Path, monkeypatch, *, daemon_alive: bool):
        self.home = home
        self.base = home / 'index.db'
        self.old_runtime = home / 'runtime' / 'daecore-1.0.0'
        self.new_runtime = home / 'runtime' / 'daecore-1.1.0'
        self.old_runtime.mkdir(parents=True)
        self.new_runtime.mkdir(parents=True)
        self.old_index = home / 'index.db.gen-0007'
        self.new_index = home / 'index.db.gen-0008'
        self.old_index.touch()
        self.new_index.touch()
        self.previous = _record('cpu.r3', str(self.old_runtime))
        profile.restore_record(self.previous)
        profile.record_pending(
            profile=profile.get_profile('vulkan.r1'),
            runtime_target=str(self.new_runtime),
            reason='corpus-execution-change',
            served_generation=7,
        )
        self.previous = profile.load_state_strict()
        candidate_update = daemon_update.UpdateState(
            source_kind='published', installed_version='1.1.0',
            runtime_target=str(self.new_runtime), checked_at=1.0,
        )
        daemon_update.write_update_state(daemon_update.UpdateState(
            source_kind='published', installed_version='1.0.0',
            runtime_target=str(self.old_runtime), checked_at=0.5,
        ))
        daemon_update.write_pending_update_state(candidate_update)
        self.plan = activation.PendingCompletionPlan(
            candidate=self.new_runtime,
            candidate_version='1.1.0',
            update_state=daemon_update.update_state_payload(candidate_update),
            profile_id='vulkan.r1',
            mode='vulkan',
            requested_mode='auto',
            requested_source='auto',
            selection_reason='test pair',
            onnx_runtime_version='1.24.4',
            served_generation=7,
        )
        self.events: list = []
        self.restarts: list[str] = []
        self.pointer = SimpleNamespace(generation=7, path=self.old_index)

        from daecore.daemon import runtime as runtime_mod

        real_flip = runtime_mod.flip_to

        def _flip(target):
            self.events.append(('runtime', Path(target)))
            real_flip(target)

        def _commit(base, target, **_kwargs):
            self.events.append(('index', Path(base), Path(target)))
            self.pointer = SimpleNamespace(
                generation=8 if Path(target) == self.new_index else 7,
                path=Path(target),
            )
            return self.pointer

        with _transition_scope():
            real_flip(self.old_runtime)
        monkeypatch.setattr('daecore.daemon.runtime.flip_to', _flip)
        monkeypatch.setattr(
            'daecore.storage.index.pointer.read_pointer', lambda _base: self.pointer,
        )
        monkeypatch.setattr(
            'daecore.storage.index.generations.commit_generation', _commit,
        )
        monkeypatch.setattr(
            'daecore.testing.crashpoints.crashpoint',
            lambda name: self.events.append(('crashpoint', name)),
        )
        self.daemon_alive = daemon_alive

    def seams(self, **overrides):
        defaults = {
            'snapshot_alive': lambda: self.daemon_alive,
            'stop_daemon': lambda **kwargs: self.events.append(
                ('stop', kwargs.get('replacement_version'))
            ) or False,
            'wait_down': lambda: None,
            'publish_relay': lambda target: self.events.append(('relay', Path(target))),
            'runtime_version': lambda target: (
                '1.1.0' if Path(target) == self.new_runtime else '1.0.0'
            ),
            'restart_daemon': lambda exe: self.restarts.append(exe) or True,
            'verify_daemon': lambda _exe, _profile_id: True,
        }
        defaults.update(overrides)
        return activation.ActivationSeams(**defaults)

    def session(self, **overrides):
        return activation.PairActivationSession(
            self.plan, self.previous, seams=self.seams(**overrides),
        )


def test_pair_activation_journals_both_pointers_before_moving_either(
    isolated_home, monkeypatch,
):
    from daecore.daemon import update as daemon_update

    pair = _PairFixture(isolated_home, monkeypatch, daemon_alive=False)
    session = pair.session()

    installed = session.activate(pair.base, pair.new_index, None)

    assert installed is pair.pointer
    payload = json.loads(activation.journal_path().read_text(encoding='utf-8'))
    assert payload['schema'] == 4
    assert payload['status'] == 'activating'
    assert payload['phase'] == 'pair-activation'
    journal = activation.read_transition_journal()
    assert journal.old_runtime_target == str(pair.old_runtime)
    assert journal.new_runtime_target == str(pair.new_runtime)
    assert journal.old_index_target == str(pair.old_index)
    assert journal.new_index_target == str(pair.new_index)
    # The journal exists before either pointer moves, and the runtime moves
    # before the index so recovery can classify a crash by pointer position.
    assert pair.events.index(('crashpoint', 'profile-pair-journal-written')) < (
        pair.events.index(('runtime', pair.new_runtime))
    )
    assert ('stop', '1.1.0') in pair.events
    assert pair.events.index(('relay', pair.new_runtime)) < pair.events.index(
        ('runtime', pair.new_runtime),
    )
    assert pair.events.index(('runtime', pair.new_runtime)) < pair.events.index(
        ('index', pair.base, pair.new_index),
    )
    assert profile.active_profile().profile.profile_id == 'vulkan.r1'

    assert session.verify_or_rollback()

    assert session.outcome.status == 'committed'
    assert activation.read_transition_journal() is None
    # Commit clears transition-only state while retaining one predecessor
    # directory until the following successful update.
    assert not (isolated_home / 'runtime' / 'current.rollback').exists()
    assert pair.old_runtime.exists()
    lock = daemon_update.acquire_update_lock(activation.update_lock_path())
    assert lock is not None
    lock.release()


def test_pair_completion_refuses_an_older_staged_runtime_before_shutdown(
    isolated_home, monkeypatch,
):
    pair = _PairFixture(isolated_home, monkeypatch, daemon_alive=True)
    older_update = daemon_update.UpdateState(
        source_kind='published', installed_version='0.9.0',
        runtime_target=str(pair.new_runtime), checked_at=2.0,
    )
    daemon_update.write_pending_update_state(older_update)
    pair.plan = replace(
        pair.plan,
        candidate_version='0.9.0',
        update_state=daemon_update.update_state_payload(older_update),
    )
    session = pair.session(runtime_version=lambda target: (
        '0.9.0' if Path(target) == pair.new_runtime else '1.0.0'
    ))

    with pytest.raises(activation.DowngradeRefusedError, match='staged candidate'):
        session.activate(pair.base, pair.new_index, None)

    assert not any(event[0] == 'stop' for event in pair.events)
    assert activation.read_transition_journal() is None


def test_pair_completion_revalidates_the_pending_record_under_the_update_lock(
    isolated_home, monkeypatch,
):
    pair = _PairFixture(isolated_home, monkeypatch, daemon_alive=False)
    session = pair.session()
    changed = profile.build_activation_record(
        requested_mode='auto', requested_source='auto',
        profile=profile.FLOOR_PROFILE, runtime_target=str(pair.old_runtime),
        onnx_runtime_version='1.24.4', selection_reason='changed concurrently',
        verification_detail='changed concurrently',
    )
    profile.restore_record(changed)

    with pytest.raises(RuntimeError, match='record changed before activation'):
        session.activate(pair.base, pair.new_index, None)

    assert not any(event[0] == 'stop' for event in pair.events)
    assert activation.read_transition_journal() is None


def test_pair_activation_keeps_a_fence_stopped_daemon_recorded_as_running(
    isolated_home, monkeypatch,
):
    # The offline fence stops the daemon before the session runs, so the stop
    # inside activation reports nothing to stop. The journal must still say a
    # daemon was running, or restoration would leave the host without one.
    pair = _PairFixture(isolated_home, monkeypatch, daemon_alive=True)
    session = pair.session(stop_daemon=lambda **_kwargs: False)
    session.capture_daemon_state()
    pair.daemon_alive = False

    session.activate(pair.base, pair.new_index, None)

    journal = activation.read_transition_journal()
    assert journal.daemon_was_running is True
    assert ('runtime', pair.new_runtime) in pair.events
    session.rollback()
    assert pair.restarts == [_candidate_exe(pair.old_runtime)]


def test_failed_verification_restores_both_pointers_and_the_record(
    isolated_home, monkeypatch,
):
    pair = _PairFixture(isolated_home, monkeypatch, daemon_alive=True)
    session = pair.session(
        verify_daemon=lambda exe, _profile_id: exe != _candidate_exe(pair.new_runtime),
    )
    session.activate(pair.base, pair.new_index, None)

    assert not session.verify_or_rollback()

    assert session.outcome.status == 'failed-restored'
    assert 'verified startup did not succeed' in session.outcome.detail
    from daecore.daemon import runtime as runtime_mod

    assert runtime_mod.current_target() == pair.old_runtime.resolve()
    assert pair.pointer.path == pair.old_index
    assert profile.active_profile().profile.profile_id == 'cpu.r3'
    # The candidate was started and rejected; the predecessor was started and
    # proved before the failure could be called restored.
    assert pair.restarts == [
        _candidate_exe(pair.new_runtime), _candidate_exe(pair.old_runtime),
    ]
    assert activation.read_transition_journal() is None


def test_abandoned_activation_restores_and_restarts_the_previous_daemon(
    isolated_home, monkeypatch,
):
    # The build failed after the pair moved; refresh abandons the activation.
    pair = _PairFixture(isolated_home, monkeypatch, daemon_alive=True)
    session = pair.session()
    session.activate(pair.base, pair.new_index, None)

    assert session.rollback()

    assert session.outcome.status == 'failed-restored'
    from daecore.daemon import runtime as runtime_mod

    assert runtime_mod.current_target() == pair.old_runtime.resolve()
    assert pair.pointer.path == pair.old_index
    assert profile.active_profile().profile.profile_id == 'cpu.r3'
    assert pair.restarts == [_candidate_exe(pair.old_runtime)]
    assert activation.read_transition_journal() is None


def test_unproven_restoration_preserves_the_journal_as_restoring(
    isolated_home, monkeypatch,
):
    # The pair state went back but the previous daemon never proved itself.
    # That is neither a committed transition nor a clean failure, so the
    # journal survives to resume recovery.
    pair = _PairFixture(isolated_home, monkeypatch, daemon_alive=True)
    session = pair.session(restart_daemon=lambda _exe: False)
    session.activate(pair.base, pair.new_index, None)

    assert not session.rollback()

    assert session.outcome.status == 'restoration-failed'
    assert 'daecore update' in session.outcome.detail
    assert any('did not restart' in note for note in session.outcome.notes)
    payload = json.loads(activation.journal_path().read_text(encoding='utf-8'))
    assert payload['status'] == 'restoring'


def test_pair_activation_refuses_a_source_generation_changed_during_reembed(
    isolated_home, monkeypatch,
):
    pair = _PairFixture(isolated_home, monkeypatch, daemon_alive=False)
    session = pair.session()
    connection = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(
        'daecore.storage.index.connections.open_db_readonly', lambda _base, **_kwargs: connection,
    )
    monkeypatch.setattr('daecore.storage.index.metadata.get_meta', lambda _conn, _key: 'newer-write')

    with pytest.raises(RuntimeError, match='changed while its replacement'):
        session.activate(
            pair.base,
            pair.new_index,
            None,
            expected_source_rebuild_nonce='copied-write',
        )

    # The refusal lands before any pointer moves, so the journal is abandoned
    # rather than left for recovery.
    assert activation.read_transition_journal() is None
    assert not session.activated
    assert ('runtime', pair.new_runtime) not in pair.events


def test_pair_activation_reads_the_source_nonce_past_a_left_behind_wal(
    isolated_home, monkeypatch,
):
    """The swap reads the served nonce even when a WAL is still on disk.

    Exclusion at this point comes from the daemon stop just above, not from an
    empty sidecar: a predecessor that had to be terminated leaves an
    uncheckpointed WAL. Refusing that read would abandon a finished rebuild
    after the daemon is already down and the journal already written.
    """
    import sqlite3

    pair = _PairFixture(isolated_home, monkeypatch, daemon_alive=True)
    session = pair.session()
    connection = SimpleNamespace(close=lambda: None)

    def _open_refusing_the_forensic_default(_base, *, allow_wal=False):
        if not allow_wal:
            raise sqlite3.OperationalError(
                'read-only evidence probe refused an index with '
                'uncheckpointed WAL data'
            )
        return connection

    monkeypatch.setattr(
        'daecore.storage.index.connections.open_db_readonly', _open_refusing_the_forensic_default,
    )
    monkeypatch.setattr(
        'daecore.storage.index.metadata.get_meta', lambda _conn, _key: 'copied-write',
    )

    installed = session.activate(
        pair.base,
        pair.new_index,
        None,
        expected_source_rebuild_nonce='copied-write',
    )

    assert installed is pair.pointer
    assert ('runtime', pair.new_runtime) in pair.events
    assert ('index', pair.base, pair.new_index) in pair.events


def test_pre_move_pair_failure_preserves_journal_when_service_restore_fails(
    isolated_home, monkeypatch,
):
    pair = _PairFixture(isolated_home, monkeypatch, daemon_alive=True)
    session = pair.session(restart_daemon=lambda _exe: False)
    connection = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(
        'daecore.storage.index.connections.open_db_readonly', lambda _base, **_kwargs: connection,
    )
    monkeypatch.setattr('daecore.storage.index.metadata.get_meta', lambda _conn, _key: 'newer-write')

    with pytest.raises(RuntimeError, match='changed while its replacement'):
        session.activate(
            pair.base,
            pair.new_index,
            None,
            expected_source_rebuild_nonce='copied-write',
        )

    assert session.outcome.status == 'restoration-failed'
    assert activation.read_transition_journal().status == 'restoring'
