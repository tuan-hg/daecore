"""Runtime-activation journal durability and crash convergence.

One journal records every uncommitted move of the runtime pointer, the served
index generation, and the persisted execution-profile record. Recovery reads
that journal and converges on the exact predecessor pair: an interrupted
transition is abandoned when nothing authoritative moved, and restored — never
completed forward — once anything did, so a served pair always carries its
owner's commit-time verification.

Each crash boundary is exercised by placing the pointers where the crash would
have left them and asserting where the journal, the pointers, and the persisted
profile record end up. A booting daemon applies the same table more
conservatively: it converges only the interruption it can prove it is not part
of and defers everything else to the explicit transition owner.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from daecore.daemon import activation
from daecore.daemon import update as daemon_update
from daecore.inference import profile
from daecore.inference.profile.contracts import ProfileError


def _record(profile_id, runtime_target):
    return profile.build_activation_record(
        requested_mode='auto',
        requested_source='auto',
        profile=profile.get_profile(profile_id),
        runtime_target=runtime_target,
        onnx_runtime_version='1.24.4',
        selection_reason='test',
        verification_detail='test',
    )


def _runtime_pair(tmp_path):
    """The two managed runtimes a transition moves between, both on disk."""
    old = tmp_path / 'runtime' / 'daecore-0.9'
    new = tmp_path / 'runtime' / 'daecore-1.0+vulkan'
    old.mkdir(parents=True)
    new.mkdir()
    return old, new


def _seed_predecessor(tmp_path, old):
    """Persist the record a transition finds in place before it starts."""
    previous = _record('cpu.r3', str(old))
    profile.restore_record(previous, tmp_path)
    return previous


def _update_state(target, version='1.0'):
    return daemon_update.UpdateState(
        source_kind='published', installed_version=version,
        runtime_target=str(target), checked_at=1.0,
    )


def _journal(
    tmp_path, *, old, new, previous=None, status='activating', write=True, **fields,
):
    journal = activation.TransitionJournal(
        phase=fields.pop('phase', 'runtime-flip'),
        status=status,
        owner_pid=fields.pop('owner_pid', os.getpid()),
        daemon_was_running=fields.pop('daemon_was_running', False),
        old_runtime_target=str(old) if old is not None else None,
        new_runtime_target=str(new),
        new_record=fields.pop('new_record', _record('vulkan.r1', str(new)).payload()),
        previous_record=previous.payload() if previous is not None else None,
        **fields,
    )
    if write:
        activation.write_transition_journal(journal, tmp_path)
    return journal


def _pair_journal(tmp_path, *, old, new, previous, **fields):
    new_state = _update_state(new)
    old_state = _update_state(old, '0.9')
    daemon_update.write_update_state(
        old_state, daemon_update.update_state_path(tmp_path),
    )
    daemon_update.write_pending_update_state(new_state, tmp_path)
    return _journal(
        tmp_path,
        old=old,
        new=new,
        previous=previous,
        phase=fields.pop('phase', 'pair-activation'),
        new_update_state=fields.pop(
            'new_update_state', daemon_update.update_state_payload(new_state),
        ),
        previous_update_state=fields.pop(
            'previous_update_state', daemon_update.update_state_payload(old_state),
        ),
        previous_pending_update_state=fields.pop(
            'previous_pending_update_state',
            daemon_update.update_state_payload(new_state),
        ),
        index_base=fields.pop('index_base', str(tmp_path / 'index.db')),
        old_index_target=fields.pop(
            'old_index_target', str(tmp_path / 'index.db.gen-0001'),
        ),
        new_index_target=fields.pop(
            'new_index_target', str(tmp_path / 'index.db.gen-0002'),
        ),
        **fields,
    )


def _store_payload(tmp_path, payload):
    """Place a journal on disk without the writer's validation."""
    activation.journal_path(tmp_path).write_text(
        json.dumps(payload), encoding='utf-8',
    )


def _point_runtime_at(tmp_path, target):
    """Write the installation's runtime pointer the way a flip leaves it."""
    pointer = tmp_path / 'runtime' / 'current'
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(str(target), encoding='utf-8')


# === Journal contract ========================================================


def test_runtime_journal_does_not_reuse_the_retired_profile_filename(tmp_path):
    """An older predecessor must not try to parse the new journal schema."""
    legacy = tmp_path / 'profile-transition.json'
    legacy.write_text('legacy-profile-journal', encoding='utf-8')
    old, new = _runtime_pair(tmp_path)

    _journal(
        tmp_path, old=old, new=new,
        previous=_seed_predecessor(tmp_path, old),
    )

    assert activation.JOURNAL_FILENAME == 'runtime-activation.json'
    assert activation.journal_path(tmp_path) != legacy
    assert activation.journal_path(tmp_path).is_file()
    assert legacy.read_text(encoding='utf-8') == 'legacy-profile-journal'

    activation.clear_transition_journal(tmp_path)
    assert not activation.journal_path(tmp_path).exists()
    assert legacy.read_text(encoding='utf-8') == 'legacy-profile-journal'


def test_journal_round_trips_with_its_schema_and_activating_status(
    tmp_path, monkeypatch,
):
    old, new = _runtime_pair(tmp_path)
    _journal(tmp_path, old=old, new=new, previous=_seed_predecessor(tmp_path, old))

    stored = json.loads(
        activation.journal_path(tmp_path).read_text(encoding='utf-8'),
    )
    assert (stored['schema'], stored['status']) == (4, 'activating')
    read = activation.read_transition_journal(tmp_path)
    assert read.phase == 'runtime-flip'
    assert read.status == 'activating'
    assert read.new_runtime_target == str(new)
    assert profile.record_from_payload(read.new_record).active_profile == 'vulkan.r1'

    synced = []
    monkeypatch.setattr(activation, 'sync_parent', synced.append)
    activation.clear_transition_journal(tmp_path)
    assert activation.read_transition_journal(tmp_path) is None
    assert synced == [activation.journal_path(tmp_path)]


def test_writing_refuses_a_status_outside_the_transition_vocabulary(tmp_path):
    old, new = _runtime_pair(tmp_path)

    with pytest.raises(activation.ActivationError, match='unknown transition status'):
        _journal(
            tmp_path, old=old, new=new,
            previous=_record('cpu.r3', str(old)), status='paused',
        )

    assert not activation.journal_path(tmp_path).exists()


def test_writing_refuses_a_record_payload_that_cannot_round_trip(tmp_path):
    old, new = _runtime_pair(tmp_path)
    broken = _record('vulkan.r1', str(new)).payload()
    broken.pop('requested_mode')

    with pytest.raises(activation.ActivationError):
        _journal(tmp_path, old=old, new=new, new_record=broken)

    assert not activation.journal_path(tmp_path).exists()


def test_writing_refuses_a_new_record_that_names_another_runtime(tmp_path):
    old, new = _runtime_pair(tmp_path)
    unrelated = tmp_path / 'runtime' / 'daecore-0.1'

    with pytest.raises(activation.ActivationError, match='does not name the new runtime'):
        _journal(
            tmp_path, old=old, new=new,
            previous=_record('cpu.r3', str(old)),
            new_record=_record('vulkan.r1', str(unrelated)).payload(),
        )

    assert not activation.journal_path(tmp_path).exists()


def test_runtime_collection_retries_a_prior_rename_residue(tmp_path):
    residue = tmp_path / 'runtime' / 'daecore-0.8.gc-tmp'
    residue.mkdir(parents=True)
    (residue / 'leftover').write_text('x', encoding='utf-8')

    assert activation.gc_runtimes(residue.parent, keep=set()) == []
    assert not residue.exists()


def test_broken_pointer_recovery_uses_the_recorded_fallback_runtime_for_relay(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    profile.invalidate_cache()
    missing = tmp_path / 'runtime' / 'missing-predecessor'
    new = tmp_path / 'runtime' / 'daecore-1.0'
    new.mkdir(parents=True)
    fallback = tmp_path / 'seed' / 'Scripts' / 'daecore.exe'
    fallback.parent.mkdir(parents=True)
    fallback.touch()
    previous = _record('cpu.r3', str(missing))
    profile.restore_record(previous, tmp_path)
    _journal(
        tmp_path, old=missing, new=new, previous=previous,
        old_runtime_executable=str(fallback), relay_replacement_started=True,
    )
    current = {'target': new}
    relay_roots = []

    outcome = activation.recover_incomplete_transition(
        stop_serving_daemon=False,
        runtime_current=lambda: current['target'],
        runtime_restore=lambda target: current.__setitem__('target', target),
        relay_restore=relay_roots.append,
    )

    assert outcome == 'restored'
    assert current['target'] == missing
    assert relay_roots == [fallback.parent.parent.resolve()]


def test_ambient_recovery_records_the_restoration_event(tmp_path, monkeypatch):
    # A converged restoration is diagnostic evidence: ambient recovery
    # appends one `update.rollback` record naming the restored predecessor
    # and the abandoned candidate. Runtime pointers and the journal remain
    # the recovery authorities; the event is a record, never an input.
    import json

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    profile.invalidate_cache()
    old = tmp_path / 'runtime' / 'daecore-0.9'
    new = tmp_path / 'runtime' / 'daecore-1.0'
    old.mkdir(parents=True)
    new.mkdir()
    previous = _record('cpu.r3', str(old))
    profile.restore_record(previous, tmp_path)
    _journal(tmp_path, old=old, new=new, previous=previous)
    current = {'target': new}

    outcome = activation.recover_incomplete_transition(
        stop_serving_daemon=False,
        runtime_current=lambda: current['target'],
        runtime_restore=lambda target: current.__setitem__('target', target),
    )

    assert outcome == 'restored'
    events = [
        json.loads(line)
        for line in (tmp_path / 'daemon_events.jsonl').read_text(
            encoding='utf-8',
        ).splitlines()
        if line.strip()
    ]
    rollback = [e for e in events if e['kind'] == 'update.rollback']
    assert len(rollback) == 1
    assert rollback[0]['target_dir'] == str(old)
    assert rollback[0]['prior_dir'] == str(new)


@pytest.mark.parametrize(('mutate', 'message'), [
    (
        lambda tmp_path: {'new_index_target': str(tmp_path / 'index.db.backup')},
        'is not a generation',
    ),
    (
        lambda tmp_path: {'old_index_target': str(tmp_path / 'other' / 'x.gen-1')},
        'is not a generation',
    ),
    (lambda tmp_path: {'previous': None}, 'requires old and new pair state'),
    (lambda tmp_path: {'index_base': None}, 'requires old and new pair state'),
    (lambda tmp_path: {'phase': 'runtime-flip'}, 'cannot carry index targets'),
])
def test_writing_refuses_a_pair_journal_without_a_true_generation_pair(
    tmp_path, mutate, message,
):
    old, new = _runtime_pair(tmp_path)
    fields = {'old': old, 'new': new, 'previous': _record('cpu.r3', str(old))}
    fields.update(mutate(tmp_path))

    with pytest.raises(activation.ActivationError, match=message):
        _pair_journal(tmp_path, **fields)

    assert not activation.journal_path(tmp_path).exists()


@pytest.mark.parametrize(('mutate', 'message'), [
    (lambda payload: payload.update(status='paused'), 'invalid values'),
    (lambda payload: payload.update(schema=3), 'unknown schema'),
    (lambda payload: payload.pop('status'), 'invalid shape'),
    (lambda payload: payload.update(owner_pid=0), 'invalid values'),
    (lambda payload: payload.update(new_update_state='broken'), 'non-object'),
])
def test_reading_refuses_a_journal_written_outside_the_contract(
    tmp_path, mutate, message,
):
    old, new = _runtime_pair(tmp_path)
    payload = _journal(
        tmp_path, old=old, new=new,
        previous=_record('cpu.r3', str(old)), write=False,
    ).payload()
    mutate(payload)
    _store_payload(tmp_path, payload)

    with pytest.raises(activation.ActivationError, match=message):
        activation.read_transition_journal(tmp_path)


# === Recovery decision table =================================================


def test_recovery_refuses_while_the_update_lock_is_held(tmp_path):
    from daecore.daemon.update import acquire_update_lock

    old, new = _runtime_pair(tmp_path)
    _seed_predecessor(tmp_path, old)
    _journal(
        tmp_path, old=old, new=new,
        previous=_record('cpu.r3', str(old)), owner_pid=4242,
    )
    # A held OS lock IS the live owner; a recycled owner pid can never wedge
    # this refusal because a dead owner's lock is released by the OS.
    lock = acquire_update_lock(activation.update_lock_path(tmp_path))
    assert lock is not None
    try:
        with pytest.raises(activation.ActivationError, match='update lock is held'):
            activation.recover_incomplete_transition(
                tmp_path, runtime_current=lambda: old,
            )
    finally:
        lock.release()

    assert activation.read_transition_journal(tmp_path) is not None
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.r3'


def test_recovery_rereads_the_journal_after_acquiring_the_lock(
    tmp_path, monkeypatch,
):
    old, new = _runtime_pair(tmp_path)
    previous = _seed_predecessor(tmp_path, old)
    _journal(tmp_path, old=old, new=new, previous=previous)
    restored = []

    class _Lock:
        def release(self):
            return None

    def _acquire(_path):
        activation.clear_transition_journal(tmp_path)
        return _Lock()

    monkeypatch.setattr(
        'daecore.daemon.update.acquire_update_lock', _acquire,
    )

    action = activation.recover_incomplete_transition(
        tmp_path,
        runtime_current=lambda: new,
        runtime_restore=restored.append,
    )

    assert action is None
    assert restored == []


def test_recovery_converges_after_its_recorded_owner_pid_is_recycled(tmp_path):
    """A live process wearing the dead owner's recycled pid changes nothing.

    The journal names this very process's pid (maximally alive), yet the
    free update lock proves the owner is gone — recovery proceeds instead of
    wedging every retry behind a pid probe.
    """
    old, new = _runtime_pair(tmp_path)
    _seed_predecessor(tmp_path, old)
    _journal(
        tmp_path, old=old, new=new,
        previous=_record('cpu.r3', str(old)), owner_pid=os.getpid(),
        status='restoring',
    )

    action = activation.recover_incomplete_transition(
        tmp_path,
        runtime_current=lambda: old,
        runtime_restore=lambda target: None,
    )

    assert action == 'restored'
    assert activation.read_transition_journal(tmp_path) is None


def test_crash_before_the_flip_abandons_the_journal_and_its_transient_pending(
    tmp_path,
):
    old, new = _runtime_pair(tmp_path)
    profile.write_activation(
        requested_mode='auto',
        requested_source='auto',
        profile=profile.get_profile('cpu.r3'),
        runtime_target=str(old),
        onnx_runtime_version='1.24.4',
        selection_reason='test',
        verification_detail='test',
        home=tmp_path,
    )
    # The dead candidate's own subprocesses realized this marker; leaving it
    # would report a rebuild-gated transition that no longer exists.
    profile.record_pending(
        profile=profile.get_profile('vulkan.r1'),
        runtime_target=str(new),
        reason='corpus-execution-change',
        served_generation=None,
        home=tmp_path,
    )
    _journal(tmp_path, old=old, new=new, previous=_record('cpu.r3', str(old)))

    outcome = activation.recover_incomplete_transition(
        tmp_path,
        runtime_current=lambda: old,
        runtime_restore=lambda _target: pytest.fail('an intact pair must not move'),
    )

    assert outcome == 'abandoned'
    assert activation.read_transition_journal(tmp_path) is None
    active = profile.active_profile(tmp_path)
    assert active.profile.profile_id == 'cpu.r3'
    assert active.record.pending is None


def test_crash_before_a_pair_flip_abandons_with_both_pointers_at_the_old_pair(
    tmp_path,
):
    old, new = _runtime_pair(tmp_path)
    _seed_predecessor(tmp_path, old)
    profile.record_pending(
        profile=profile.get_profile('vulkan.r1'), runtime_target=str(new),
        reason='corpus-execution-change', served_generation=1, home=tmp_path,
    )
    staged = profile.load_state_strict(tmp_path)
    assert staged is not None and staged.pending is not None
    _pair_journal(
        tmp_path, old=old, new=new, previous=staged,
    )
    moves = []

    outcome = activation.recover_incomplete_transition(
        tmp_path,
        runtime_current=lambda: old,
        runtime_restore=lambda target: moves.append(('runtime', target)),
        index_current=lambda _base: tmp_path / 'index.db.gen-0001',
        index_restore=lambda _base, target: moves.append(('index', target)),
    )

    assert outcome == 'abandoned-pair'
    assert moves == []
    assert not activation.journal_path(tmp_path).exists()
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.r3'
    restored = profile.load_state_strict(tmp_path)
    assert restored is not None and restored.pending is not None
    assert Path(restored.pending['runtime_target']) == new
    pending = daemon_update.read_pending_update_state(tmp_path)
    assert pending is not None and Path(pending.runtime_target) == new


def test_crash_after_the_flip_restores_the_predecessor_instead_of_completing(
    tmp_path,
):
    old, new = _runtime_pair(tmp_path)
    # The owner had already persisted the candidate's record when it crashed;
    # recovery must actively rewrite it back, not adopt it.
    profile.restore_record(_record('vulkan.r1', str(new)), tmp_path)
    _journal(tmp_path, old=old, new=new, previous=_record('cpu.r3', str(old)))
    restores = []
    pointer = [new]

    def _restore(target):
        restores.append(target)
        pointer[0] = target

    outcome = activation.recover_incomplete_transition(
        tmp_path,
        runtime_current=lambda: pointer[0],
        runtime_restore=_restore,
    )

    assert outcome == 'restored'
    assert restores == [old]
    assert activation.read_transition_journal(tmp_path) is None
    active = profile.active_profile(tmp_path)
    assert active.profile.profile_id == 'cpu.r3'
    assert active.record.active_runtime['runtime_target'] == str(old)


@pytest.mark.parametrize(('runtime_side', 'index_side'), [
    ('new', 'old'), ('old', 'new'),
])
def test_a_half_moved_pair_restores_the_predecessor_pair(
    tmp_path, runtime_side, index_side,
):
    old, new = _runtime_pair(tmp_path)
    old_index = tmp_path / 'index.db.gen-0001'
    new_index = tmp_path / 'index.db.gen-0002'
    _pair_journal(
        tmp_path, old=old, new=new, previous=_seed_predecessor(tmp_path, old),
    )
    runtime_restores, index_restores = [], []
    runtime_pointer = [new if runtime_side == 'new' else old]
    index_pointer = [new_index if index_side == 'new' else old_index]

    def _runtime_restore(target):
        runtime_restores.append(target)
        runtime_pointer[0] = target

    def _index_restore(base, target):
        index_restores.append((base, target))
        index_pointer[0] = target

    outcome = activation.recover_incomplete_transition(
        tmp_path,
        runtime_current=lambda: runtime_pointer[0],
        runtime_restore=_runtime_restore,
        index_current=lambda _base: index_pointer[0],
        index_restore=_index_restore,
    )

    assert outcome == 'restored-pair'
    assert runtime_restores == ([old] if runtime_side == 'new' else [])
    assert index_restores == (
        [(tmp_path / 'index.db', old_index)] if index_side == 'new' else []
    )
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.r3'


def test_a_fully_moved_pair_is_restored_index_first_rather_than_completed(
    tmp_path,
):
    old, new = _runtime_pair(tmp_path)
    old_index = tmp_path / 'index.db.gen-0001'
    _pair_journal(
        tmp_path, old=old, new=new, previous=_seed_predecessor(tmp_path, old),
    )
    profile.restore_record(_record('vulkan.r1', str(new)), tmp_path)
    moves = []
    runtime_pointer = [new]
    index_pointer = [tmp_path / 'index.db.gen-0002']

    def _runtime_restore(target):
        moves.append(('runtime', target))
        runtime_pointer[0] = target

    def _index_restore(_base, target):
        moves.append(('index', target))
        index_pointer[0] = target

    outcome = activation.recover_incomplete_transition(
        tmp_path,
        runtime_current=lambda: runtime_pointer[0],
        runtime_restore=_runtime_restore,
        index_current=lambda _base: index_pointer[0],
        index_restore=_index_restore,
    )

    assert outcome == 'restored-pair'
    # The index returns first, so an interruption between the two pointers
    # still leaves a served index the named runtime can read.
    assert moves == [('index', old_index), ('runtime', old)]
    active = profile.active_profile(tmp_path)
    assert active.profile.profile_id == 'cpu.r3'
    assert active.record.active_runtime['runtime_target'] == str(old)


def test_a_failed_restoration_durably_marks_the_journal_and_resumes(tmp_path):
    old, new = _runtime_pair(tmp_path)
    profile.restore_record(_record('vulkan.r1', str(new)), tmp_path)
    _journal(tmp_path, old=old, new=new, previous=_record('cpu.r3', str(old)))

    def _refuse(_target):
        raise RuntimeError('the runtime pointer is unwritable')

    with pytest.raises(RuntimeError, match='the runtime pointer is unwritable'):
        activation.recover_incomplete_transition(
            tmp_path, runtime_current=lambda: new, runtime_restore=_refuse,
        )

    marked = activation.read_transition_journal(tmp_path)
    assert marked.status == 'restoring'
    assert marked.owner_pid == os.getpid()

    restores = []
    pointer = [new]

    def _restore(target):
        restores.append(target)
        pointer[0] = target

    outcome = activation.recover_incomplete_transition(
        tmp_path, runtime_current=lambda: pointer[0], runtime_restore=_restore,
    )

    assert (outcome, restores) == ('restored', [old])
    assert activation.read_transition_journal(tmp_path) is None
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.r3'


def test_a_restoring_journal_resumes_without_moving_a_settled_pointer(tmp_path):
    old, new = _runtime_pair(tmp_path)
    profile.restore_record(_record('vulkan.r1', str(new)), tmp_path)
    _journal(
        tmp_path, old=old, new=new,
        previous=_record('cpu.r3', str(old)), status='restoring',
    )
    restores = []

    outcome = activation.recover_incomplete_transition(
        tmp_path, runtime_current=lambda: old, runtime_restore=restores.append,
    )

    # A restoration in progress is never abandoned: the pointer is already
    # back, so only the record and the journal remain to converge.
    assert (outcome, restores) == ('restored', [])
    assert activation.read_transition_journal(tmp_path) is None
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.r3'


def test_repeating_recovery_after_it_converged_changes_nothing(tmp_path):
    old, new = _runtime_pair(tmp_path)
    _journal(
        tmp_path, old=old, new=new, previous=_seed_predecessor(tmp_path, old),
    )
    pointer = [new]

    def _restore(target):
        pointer[0] = target

    first = activation.recover_incomplete_transition(
        tmp_path, runtime_current=lambda: pointer[0], runtime_restore=_restore,
    )
    second = activation.recover_incomplete_transition(
        tmp_path, runtime_current=lambda: pointer[0], runtime_restore=_restore,
    )

    assert (first, second) == ('restored', None)
    assert pointer[0] == old
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.r3'


def test_recovery_keeps_the_journal_when_a_restore_silently_does_nothing(tmp_path):
    old, new = _runtime_pair(tmp_path)
    previous = _seed_predecessor(tmp_path, old)
    _journal(tmp_path, old=old, new=new, previous=previous)

    with pytest.raises(activation.ActivationError, match='did not read back'):
        activation.recover_incomplete_transition(
            tmp_path,
            runtime_current=lambda: new,
            runtime_restore=lambda _target: None,
        )

    assert activation.read_transition_journal(tmp_path).status == 'restoring'


def test_restoring_journal_survives_until_predecessor_service_verifies(
    tmp_path, monkeypatch,
):
    old, new = _runtime_pair(tmp_path)
    old_exe = old / ('Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore')
    old_exe.parent.mkdir(parents=True)
    old_exe.touch()
    previous = _seed_predecessor(tmp_path, old)
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    _point_runtime_at(tmp_path, old)
    _journal(
        tmp_path,
        old=old,
        new=new,
        previous=previous,
        status='restoring',
        daemon_was_running=True,
    )
    monkeypatch.setattr(
        'daecore.daemon.status.build_snapshot', lambda: {'alive': False},
    )
    monkeypatch.setattr(activation, 'restart_runtime_daemon', lambda _exe: True)
    verifies = {'ok': False}
    monkeypatch.setattr(
        activation,
        'verify_activated_daemon',
        lambda _exe, _profile: verifies['ok'],
    )

    with pytest.raises(activation.ActivationError, match='did not verify'):
        activation.recover_incomplete_transition(relay_restore=lambda _target: None)
    assert activation.read_transition_journal().status == 'restoring'

    verifies['ok'] = True
    assert activation.recover_incomplete_transition(
        relay_restore=lambda _target: None,
    ) == 'restored'
    assert activation.read_transition_journal() is None


def test_settled_restoring_journal_does_not_stop_a_healthy_predecessor(
    tmp_path, monkeypatch,
):
    old, new = _runtime_pair(tmp_path)
    old_exe = old / ('Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore')
    old_exe.parent.mkdir(parents=True)
    old_exe.touch()
    previous = _seed_predecessor(tmp_path, old)
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    _point_runtime_at(tmp_path, old)
    _journal(
        tmp_path, old=old, new=new, previous=previous,
        status='restoring', daemon_was_running=True,
    )
    monkeypatch.setattr(
        'daecore.daemon.status.build_snapshot', lambda: {'alive': True},
    )
    monkeypatch.setattr(
        activation, 'request_daemon_stop',
        lambda **_kwargs: pytest.fail('a settled predecessor was stopped'),
    )
    monkeypatch.setattr(activation, 'verify_activated_daemon', lambda *_args: True)

    assert activation.recover_incomplete_transition() == 'restored'
    assert activation.read_transition_journal() is None


def test_restoration_without_a_predecessor_record_removes_the_profile_state(
    tmp_path,
):
    _old, new = _runtime_pair(tmp_path)
    profile.restore_record(_record('vulkan.r1', str(new)), tmp_path)
    _journal(tmp_path, old=None, new=new)
    restores = []
    pointer = [new]

    def _restore(target):
        restores.append(target)
        pointer[0] = target

    outcome = activation.recover_incomplete_transition(
        tmp_path, runtime_current=lambda: pointer[0], runtime_restore=_restore,
    )

    # Nothing preceded this activation, so the predecessor state is the
    # installation that never had a record at all.
    assert (outcome, restores) == ('restored', [None])
    assert not profile.state_path(tmp_path).exists()
    assert profile.active_profile(tmp_path).provenance == 'unconfigured'


def test_an_unrelated_runtime_target_preserves_the_journal(tmp_path):
    old, new = _runtime_pair(tmp_path)
    _seed_predecessor(tmp_path, old)
    _journal(tmp_path, old=old, new=new, previous=_record('cpu.r3', str(old)))

    with pytest.raises(activation.ActivationError, match='unrelated runtime target'):
        activation.recover_incomplete_transition(
            tmp_path, runtime_current=lambda: tmp_path / 'runtime' / 'daecore-0.5',
        )

    assert activation.journal_path(tmp_path).exists()
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.r3'


def test_an_unrelated_index_target_preserves_the_journal(tmp_path):
    old, new = _runtime_pair(tmp_path)
    _pair_journal(
        tmp_path, old=old, new=new, previous=_seed_predecessor(tmp_path, old),
    )

    with pytest.raises(activation.ActivationError, match='unrelated index target'):
        activation.recover_incomplete_transition(
            tmp_path,
            runtime_current=lambda: old,
            index_current=lambda _base: tmp_path / 'index.db.gen-0009',
        )

    assert activation.journal_path(tmp_path).exists()
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.r3'


def test_a_malformed_journal_refuses_recovery_without_touching_state(tmp_path):
    old, _new = _runtime_pair(tmp_path)
    _seed_predecessor(tmp_path, old)
    activation.journal_path(tmp_path).write_text('{broken', encoding='utf-8')

    with pytest.raises(activation.ActivationError, match='unreadable'):
        activation.recover_incomplete_transition(
            tmp_path, runtime_current=lambda: old,
        )

    assert activation.journal_path(tmp_path).exists()
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.r3'


def test_an_unreadable_runtime_pointer_refuses_recovery(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    old, new = _runtime_pair(tmp_path)
    _seed_predecessor(tmp_path, old)
    _journal(tmp_path, old=old, new=new, previous=_record('cpu.r3', str(old)))
    # A pointer artifact that exists but resolves to nothing must not read as
    # "no runtime pointer at all" — that would abandon a moved runtime.
    (tmp_path / 'runtime' / 'current').mkdir()

    with pytest.raises(
        activation.ActivationError, match='unreadable runtime pointer',
    ):
        activation.recover_incomplete_transition(tmp_path)

    assert activation.journal_path(tmp_path).exists()
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.r3'


# === Boot-time convergence policy ============================================


def test_daemon_boot_without_a_journal_neither_recovers_nor_defers(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

    assert activation.recover_at_daemon_boot() == (None, None)


def test_daemon_boot_defers_to_a_live_transition_owner(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    old, new = _runtime_pair(tmp_path)
    _seed_predecessor(tmp_path, old)
    _journal(
        tmp_path, old=old, new=new,
        previous=_record('cpu.r3', str(old)), owner_pid=4242,
    )
    _point_runtime_at(tmp_path, old)
    from daecore.daemon.update import acquire_update_lock

    lock = acquire_update_lock(activation.update_lock_path(tmp_path))
    assert lock is not None
    try:
        action, deferred = activation.recover_at_daemon_boot()
    finally:
        lock.release()

    # The owner's own verification window spawns this very daemon.
    assert action is None
    assert 'pid 4242' in deferred
    assert activation.journal_path(tmp_path).exists()


def test_daemon_boot_defers_when_the_pointer_names_the_uncommitted_candidate(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    old, new = _runtime_pair(tmp_path)
    _seed_predecessor(tmp_path, old)
    _journal(tmp_path, old=old, new=new, previous=_record('cpu.r3', str(old)))
    _point_runtime_at(tmp_path, new)

    action, deferred = activation.recover_at_daemon_boot()

    # This process IS the candidate; restoring the pointer underneath itself
    # would churn the launcher into replacing it.
    assert action is None
    assert 'daecore update' in deferred
    assert activation.journal_path(tmp_path).exists()


def test_daemon_boot_abandons_a_transition_that_never_moved(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    old, new = _runtime_pair(tmp_path)
    _seed_predecessor(tmp_path, old)
    _journal(tmp_path, old=old, new=new, previous=_record('cpu.r3', str(old)))
    _point_runtime_at(tmp_path, old)
    monkeypatch.setattr(
        'daecore.daemon.runtime.publish_relay', lambda _target: None,
    )

    assert activation.recover_at_daemon_boot() == ('abandoned', None)
    assert not activation.journal_path(tmp_path).exists()
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.r3'


def test_daemon_boot_resumes_a_restoring_journal_from_the_old_pointer(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    old, new = _runtime_pair(tmp_path)
    profile.restore_record(_record('vulkan.r1', str(new)), tmp_path)
    _journal(
        tmp_path, old=old, new=new,
        previous=_record('cpu.r3', str(old)), status='restoring',
    )
    _point_runtime_at(tmp_path, old)
    monkeypatch.setattr(
        'daecore.daemon.runtime.publish_relay', lambda _target: None,
    )

    assert activation.recover_at_daemon_boot() == ('restored', None)
    assert not activation.journal_path(tmp_path).exists()
    assert profile.active_profile(tmp_path).profile.profile_id == 'cpu.r3'


def test_daemon_boot_defers_an_unreadable_journal_to_the_doctor(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    activation.journal_path(tmp_path).write_text('{broken', encoding='utf-8')

    action, deferred = activation.recover_at_daemon_boot()

    assert action is None
    assert 'daecore doctor' in deferred
    assert activation.journal_path(tmp_path).exists()


# === Pending completion plan =================================================


class TestPendingCompletionPlan:
    def _floor_activation(self, tmp_path):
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

    def test_no_pending_means_no_plan(self, tmp_path):
        assert activation.plan_pending_completion(tmp_path) is None
        self._floor_activation(tmp_path)
        assert activation.plan_pending_completion(tmp_path) is None

    def test_plan_names_the_candidate_and_its_mode(self, tmp_path, monkeypatch):
        candidate = tmp_path / 'runtime' / 'daecore-1.1+vulkan'
        candidate.mkdir(parents=True)
        self._floor_activation(tmp_path)
        profile.record_pending(
            profile=profile.get_profile('vulkan.r1'),
            runtime_target=str(candidate),
            reason='corpus-execution-change',
            served_generation=None,
            home=tmp_path,
        )
        monkeypatch.setattr(
            'daecore.daemon.identity.runtime_version_for_install',
            lambda _candidate: '1.1.0',
        )
        daemon_update.write_pending_update_state(
            _update_state(candidate, '1.1.0'), tmp_path,
        )

        plan = activation.plan_pending_completion(tmp_path)

        assert plan.candidate == candidate
        assert plan.candidate_version == '1.1.0'
        assert plan.profile_id == 'vulkan.r1'
        assert plan.mode == 'vulkan'

    def test_a_missing_candidate_names_the_restaging_repair(self, tmp_path):
        self._floor_activation(tmp_path)
        profile.record_pending(
            profile=profile.get_profile('vulkan.r1'),
            runtime_target=str(tmp_path / 'runtime' / 'gone'),
            reason='corpus-execution-change',
            served_generation=None,
            home=tmp_path,
        )

        with pytest.raises(ProfileError, match='--accelerator vulkan'):
            activation.plan_pending_completion(tmp_path)

    def test_an_unverified_candidate_identity_cannot_be_completed(self, tmp_path):
        candidate = tmp_path / 'runtime' / 'daecore-1.1+vulkan'
        candidate.mkdir(parents=True)
        self._floor_activation(tmp_path)
        profile.record_pending(
            profile=profile.get_profile('vulkan.r1'),
            runtime_target=str(candidate), reason='corpus-execution-change',
            served_generation=None, home=tmp_path,
        )

        with pytest.raises(ProfileError, match='no verifiable Daecore package'):
            activation.plan_pending_completion(tmp_path)
