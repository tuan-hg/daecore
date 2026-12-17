"""Generation-pointer index scheme — prune safety, reopen token, install atomicity.

Pins the invariants of `daecore.storage.index.generations`, the corruption-fix
core (side-by-side generation files installed by one atomic pointer flip).
These are the most destructive helpers in the index layer — they delete
generation files and decide which one the daemon serves — and were previously
unpinned by any test.

Fault models covered:
  - prune_generations must never evict the pointer's live generation, keeps
    exactly `keep` newest, and is a no-op before a pointer is born. Within a
    victim it deletes sidecars before the bare file (a held sidecar aborts the
    victim; the bare name anchors rediscovery), sweeps sidecars already
    orphaned from their generation, and in the activated-but-corrupt-pointer
    fail-closed state reclaims everything but the newest generation instead of
    raising.
  - The corrupt-pointer recovery branch of begin_generation reclaims prior
    failed attempts (no per-retry accretion) while never reusing their
    numbers.
  - Once a pointer exists, the legacy bare ``index.db`` is retired. This is the
    load-bearing fact behind the daemon serving-path fixes: after the first
    generational build the bare path is gone, so any raw ``index.db`` access
    that skips the pointer silently reads nothing.
  - generation_token must change across a flip even when the pointer file's
    (mtime, size) collide, else the daemon serves — then prunes out from under
    itself — a stale generation.
  - commit_generation publishes the pointer durably: the staged pointer is
    flushed before the rename (a flush failure aborts instead of installing a
    non-durable pointer), the rename is issued write-through on Windows and
    retried on a transient sharing violation, a non-transient rename failure
    surfaces as the durability error rather than a raw OSError, and the
    installed pointer is read back to reject a torn write.
  - The exception contract distinguishes the replacement boundary: a failure
    before the pointer replacement is attempted reports ``committed=False``
    (the target is unreferenced and safe to discard); a failure at or after it
    reports ``committed=True`` (the pointer may already name the target, so a
    caller that deletes it strands every reader on a dangling pointer).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from daecore import _durable_file as durable_file
from daecore.storage.index import chunk_projection, connections
from daecore.storage.index import generations as ig
from daecore.storage.index import pointer as _pointer
from daecore.storage.index.generations import commit_generation, generation_token, prune_generations
from daecore.storage.index.pointer import (
    generation_path,
    pointer_path,
    read_pointer,
    resolve_index_path,
)

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def test_preplaced_control_temporaries_cannot_redirect_pointer_or_activation_writes(tmp_path):
    base = tmp_path / 'index.db'
    protected = tmp_path / 'private'
    protected.write_bytes(b'private original')
    controls = [pointer_path(base), _pointer.generation_activation_marker(base)]
    for control in controls:
        control.with_name(control.name + f'.tmp.{os.getpid()}').hardlink_to(protected)
    built = _valid_db(generation_path(base, 1))
    commit_generation(base, built)
    assert read_pointer(base).generation == 1
    assert protected.read_bytes() == b'private original'
    for control in controls:
        assert control.with_name(control.name + f'.tmp.{os.getpid()}').read_bytes() == b'private original'


def test_generation_discovery_helpers_share_prune_and_doctor_predicates(tmp_path):
    base = tmp_path / 'index.db'
    first = _pointer.generation_path(base, 1)
    second = _pointer.generation_path(base, 2)
    first.write_bytes(b'one')
    second.write_bytes(b'two')
    orphan_wal = _pointer.generation_path(base, 3).with_name(
        _pointer.generation_path(base, 3).name + '-wal'
    )
    orphan_wal.write_bytes(b'wal')

    # Listing order is the file system's; callers sort when order matters.
    assert sorted(ig.numeric_generations(base)) == [(1, first), (2, second)]
    assert ig.orphaned_generation_sidecars(base) == [orphan_wal]


def test_served_generation_state_is_one_tolerant_pointer_observation(tmp_path):
    base = tmp_path / 'index.db'
    generation = ig.begin_generation(base)
    conn = connections.open_db(generation)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        conn.commit()
    finally:
        conn.close()
    ig.commit_generation(base, generation)
    pointer = _pointer.read_pointer(base)

    assert ig.served_generation_state(base) == (
        pointer.generation,
        pointer.created_at,
    )
    assert ig.served_generation_state(tmp_path / 'missing.db') == (None, None)


def _valid_db(path):
    """Create a minimal valid encrypted database (passes PRAGMA quick_check).

    Encrypted generations are mandatory, so any artifact that reaches
    ``commit_generation`` must decrypt under the ambient home key. Journal
    mode is flipped off WAL before close so no -wal/-shm sidecars linger —
    several prune tests count sidecar files as their oracle.
    """
    conn = connections.open_db(path)
    try:
        conn.execute('CREATE TABLE proof(value TEXT)')
        conn.commit()
        conn.execute('PRAGMA journal_mode=DELETE')
    finally:
        conn.close()
    return path


def _touch_generations(base, numbers):
    """Create empty generation files so read_pointer/prune see them on disk."""
    for n in numbers:
        generation_path(base, n).write_bytes(b'')


def _surviving_generations(base):
    prefix = base.name + '.gen-'
    out = set()
    for p in base.parent.glob(base.name + '.gen-*'):
        tail = p.name[len(prefix):]
        if tail.isdigit():
            out.add(int(tail))
    return out


def _write_activation_marker(base, *, schema=None):
    selected = _pointer._ACTIVATION_MARKER_SCHEMA if schema is None else schema
    _pointer.generation_activation_marker(base).write_text(
        json.dumps({'schema': selected, 'activated_at': 0.0}),
        encoding='utf-8',
    )


def test_unknown_pointer_schema_refuses_recovery_without_deleting_generations(
    tmp_path,
):
    base = tmp_path / 'index.db'
    first = generation_path(base, 1)
    second = generation_path(base, 2)
    first.write_bytes(b'first')
    second.write_bytes(b'second')
    _write_activation_marker(base)
    pointer_path(base).write_text(
        json.dumps({
            'schema': 2,
            'generation': 1,
            'filename': first.name,
            'created_at': 0.0,
        }),
        encoding='utf-8',
    )

    with pytest.raises(_pointer.GenerationSchemaError, match='unsupported schema'):
        read_pointer(base)
    with pytest.raises(_pointer.GenerationSchemaError, match='unsupported schema'):
        ig.begin_generation(base)
    with pytest.raises(_pointer.GenerationSchemaError, match='unsupported schema'):
        ig.prune_generations(base)

    assert first.read_bytes() == b'first'
    assert second.read_bytes() == b'second'


def test_unknown_activation_marker_schema_preserves_current_pointer_and_generation(
    tmp_path,
):
    base = tmp_path / 'index.db'
    target = generation_path(base, 1)
    target.write_bytes(b'index')
    _write_activation_marker(base, schema=2)
    pointer_path(base).write_text(
        json.dumps({
            'schema': _pointer._POINTER_SCHEMA,
            'generation': 1,
            'filename': target.name,
            'created_at': 0.0,
        }),
        encoding='utf-8',
    )

    with pytest.raises(_pointer.GenerationSchemaError, match='activation marker'):
        read_pointer(base)
    with pytest.raises(_pointer.GenerationSchemaError, match='activation marker'):
        ig.begin_generation(base)
    with pytest.raises(_pointer.GenerationSchemaError, match='activation marker'):
        ig.prune_generations(base)

    assert target.read_bytes() == b'index'


# --- prune_generations: never evict the live generation --------------------

def test_prune_keeps_pointer_and_next_candidate_when_numerically_old(tmp_path):
    base = tmp_path / 'index.db'
    # Point at gen 2 — numerically old (a rollback / crashed-later-build state).
    # Create the valid encrypted generation before placeholder siblings; empty
    # files are not ciphertext and must not become key-resolution witnesses.
    _valid_db(generation_path(base, 2))
    _touch_generations(base, [1, 3, 4, 5])
    commit_generation(base, generation_path(base, 2))

    prune_generations(base, keep=2)

    survivors = _surviving_generations(base)
    assert 2 in survivors, 'the pointed-to generation must never be pruned'
    assert {4, 5} <= survivors, 'the `keep` newest generations survive'
    assert 3 in survivors, 'the pointer-relative unserved candidate remains resumable'
    assert 1 not in survivors, 'older unreferenced generations go'
    assert resolve_index_path(base) == generation_path(base, 2)


def _selected_for(base, seconds):
    """Date the pointer as if its generation had been selected that long ago."""
    path = pointer_path(base)
    payload = json.loads(path.read_text(encoding='utf-8'))
    path.write_text(json.dumps({**payload, 'created_at': time.time() - seconds}), encoding='utf-8')


@pytest.mark.parametrize('selected_for, predecessor_stays', [
    (ig.PREDECESSOR_GRACE_SECONDS - 600, True),
    (ig.PREDECESSOR_GRACE_SECONDS + 600, False),
    # A clock that moved back cannot show how long the generation has served.
    (-7 * ig.PREDECESSOR_GRACE_SECONDS, True),
])
def test_prune_releases_the_predecessor_after_its_grace(tmp_path, selected_for, predecessor_stays):
    base = tmp_path / 'index.db'
    _valid_db(generation_path(base, 2))
    _touch_generations(base, [1])
    commit_generation(base, generation_path(base, 2))
    _selected_for(base, selected_for)

    prune_generations(base)

    assert _surviving_generations(base) == ({1, 2} if predecessor_stays else {2})
    _touch_generations(base, [3])  # a build that can still be resumed
    prune_generations(base)
    assert {2, 3} <= _surviving_generations(base)
    assert resolve_index_path(base) == generation_path(base, 2)


def test_prune_retires_legacy_bare_index_once_a_pointer_exists(tmp_path):
    base = tmp_path / 'index.db'
    _valid_db(base)  # legacy bare index
    _valid_db(generation_path(base, 1))
    commit_generation(base, generation_path(base, 1))
    assert base.exists(), 'bare index present before prune'

    prune_generations(base, keep=2)

    assert not base.exists(), 'legacy bare index.db must be retired once a pointer exists'
    assert resolve_index_path(base) == generation_path(base, 1)


def test_prune_is_a_noop_before_a_pointer_is_born(tmp_path):
    base = tmp_path / 'index.db'
    _valid_db(base)
    _touch_generations(base, [1, 2])

    removed = prune_generations(base, keep=1)

    assert removed == 0, 'no pointer → direct base file is untouched'
    assert base.exists()
    assert _surviving_generations(base) == {1, 2}


# --- generation_token: distinguish generations under a stat collision -------

def test_generation_token_changes_across_flip_despite_colliding_stat(tmp_path):
    base = tmp_path / 'index.db'
    _touch_generations(base, [1, 2])  # read_pointer requires the gen file to exist
    pp = pointer_path(base)
    fixed_mtime = 1_000_000_000.0

    def _write_pointer(generation: int) -> None:
        # gen-0001 vs gen-0002 are same-length; identical created_at → identical
        # byte length → identical (mtime, size) once we pin mtime below.
        pp.write_text(json.dumps({
            'schema': 1,
            'generation': generation,
            'filename': generation_path(base, generation).name,
            'created_at': 111.0,
        }), encoding='utf-8')
        os.utime(pp, (fixed_mtime, fixed_mtime))

    _write_pointer(1)
    tok1 = generation_token(base)
    _write_pointer(2)
    tok2 = generation_token(base)

    assert tok1 != tok2, (
        'reopen token must distinguish generations even when the pointer file '
        '(mtime, size) collide — else a flip is missed and the served '
        'generation is pruned out from under the daemon'
    )


def test_capture_generation_snapshot_retries_until_identity_is_stable(
    tmp_path, monkeypatch,
):
    base = tmp_path / 'index.db'
    generation = _valid_db(generation_path(base, 1))
    pointer = _pointer.Pointer(generation=1, path=generation, created_at=1.0)
    tokens = iter([
        (1, 1.0, 10),
        (2, 2.0, 10),
        (1, 3.0, 10),
        (1, 3.0, 10),
    ])
    monkeypatch.setattr(ig, 'generation_token', lambda _base: next(tokens))
    monkeypatch.setattr(_pointer, 'read_pointer', lambda _base: pointer)

    snapshot = ig.capture_generation_snapshot(base)

    assert snapshot.base == base
    assert snapshot.path == generation
    assert snapshot.generation == 1
    assert snapshot.token == (1, 3.0, 10)


def test_capture_generation_snapshot_fails_after_bounded_contention(
    tmp_path, monkeypatch,
):
    base = tmp_path / 'index.db'
    generation = _valid_db(generation_path(base, 1))
    pointer = _pointer.Pointer(generation=1, path=generation, created_at=1.0)
    counter = iter(range(20))
    monkeypatch.setattr(
        ig,
        'generation_token',
        lambda _base: (next(counter), 0.0, 0),
    )
    monkeypatch.setattr(_pointer, 'read_pointer', lambda _base: pointer)

    with pytest.raises(ig.GenerationSnapshotChangedError):
        ig.capture_generation_snapshot(base, max_attempts=3)


# --- commit_generation: durable pointer publication -------------------------

def test_commit_generation_aborts_when_pointer_flush_fails(tmp_path, monkeypatch):
    """A failed flush of the staged pointer must abort publication, not proceed.

    The pointer tmp write is fsynced before the rename; if that flush fails
    (a full or failing device) publication must raise instead of installing a
    pointer whose bytes may never have reached disk. The previously served
    pointer and its generation must survive untouched, and the aborted tmp is
    cleaned up.

    Fault caught: the flush error being swallowed (the historical
    ``try/except OSError: pass`` around the tmp fsync) so a non-durable pointer
    installs anyway. Kills that mutation: with the error swallowed the second
    commit succeeds and advances the served pointer to generation 2, so
    ``pytest.raises`` fails and the survival assertions break.
    """
    base = tmp_path / 'index.db'
    _valid_db(generation_path(base, 1))
    commit_generation(base, generation_path(base, 1))
    assert read_pointer(base).generation == 1

    second = _valid_db(generation_path(base, 2))
    pp = pointer_path(base)

    def _flush_fails(_fd):
        raise OSError(28, 'no space left on device')

    # The activation marker already exists from the first commit, so the sole
    # fsync reached during the second commit is the pointer tmp flush.
    monkeypatch.setattr(ig.os, 'fsync', _flush_fails)

    with pytest.raises(ig.PointerDurabilityError) as excinfo:
        commit_generation(base, second)

    monkeypatch.undo()
    assert excinfo.value.committed is False, (
        'a staging failure precedes the replacement — the target is provably '
        'unreferenced and callers may discard it'
    )
    assert ig.generation_may_be_referenced(excinfo.value) is False
    assert read_pointer(base).generation == 1, 'served pointer survives a failed publish'
    assert resolve_index_path(base) == generation_path(base, 1)
    assert not list(pp.parent.glob(pp.name + '.tmp.*')), 'no pointer temp is published beside the index'


def test_commit_generation_rejects_torn_pointer_readback(tmp_path, monkeypatch):
    """The post-rename readback must reject a pointer whose bytes differ.

    After the rename the pointer is reopened and compared to the exact bytes
    staged; content that does not match (a torn or partially flushed write)
    aborts with the durability error. This is the last line of defense when the
    filesystem cannot honor a write-through rename.

    Fault caught: dropping the readback comparison entirely. Kills that
    mutation: without the readback the corrupted pointer installs and commit
    returns normally, so ``pytest.raises`` fails.
    """
    base = tmp_path / 'index.db'
    g = _valid_db(generation_path(base, 1))
    real_durable = ig.durable_replace

    def _torn_replace(src, dst):
        real_durable(src, dst)
        if dst.name.endswith(_pointer.POINTER_SUFFIX):
            dst.write_bytes(b'{"schema": 1, "generation": 1, "filename": "torn"}')

    monkeypatch.setattr(ig, 'durable_replace', _torn_replace)

    with pytest.raises(ig.PointerDurabilityError) as excinfo:
        commit_generation(base, g)

    assert excinfo.value.committed is True, (
        'the replacement already ran — whatever the pointer now holds, deleting '
        'the generation could strand it'
    )
    assert g.exists(), 'a post-replacement verification failure destroys nothing'


def test_post_replacement_readback_failure_is_committed_and_the_new_pointer_serves(
    tmp_path, monkeypatch,
):
    """A transient I/O failure on the pointer readback must read as committed.

    The rename is the commit point; the readback that follows it is
    verification. When that verification cannot run, the pointer on disk
    already names the new generation, so the raised error must (a) carry
    ``committed=True`` so no caller discards the generation the pointer now
    serves, and (b) leave a state where a reader resolves the pointer and
    opens the new generation normally once the transient clears.

    Fault caught: treating every commit exception as pre-commit. Kills that
    mutation: with ``committed`` hardcoded ``False`` (or the attribute
    dropped), the committed assertion fails, and any caller-side discard would
    also break the resolve/open assertions below.
    """
    base = tmp_path / 'index.db'
    _valid_db(generation_path(base, 1))
    commit_generation(base, generation_path(base, 1))
    assert read_pointer(base).generation == 1

    second = _valid_db(generation_path(base, 2))
    real_read_bytes = Path.read_bytes

    def _readback_fails(self):
        if self.name.endswith(_pointer.POINTER_SUFFIX):
            raise OSError(5, 'injected transient I/O error on readback')
        return real_read_bytes(self)

    monkeypatch.setattr(Path, 'read_bytes', _readback_fails)

    with pytest.raises(ig.PointerDurabilityError) as excinfo:
        commit_generation(base, second)

    monkeypatch.undo()
    assert excinfo.value.committed is True
    assert ig.generation_may_be_referenced(excinfo.value) is True
    assert isinstance(excinfo.value.__cause__, OSError)
    # The failure was verification, not the flip: the new generation serves.
    assert second.exists()
    assert read_pointer(base).generation == 2
    assert resolve_index_path(base) == second
    connections.open_db_readonly(second).close()


def test_generation_may_be_referenced_classifies_foreign_exceptions_as_safe():
    """Only a committed durability error forbids discarding the target.

    Build failures, integrity failures, and staging failures are all pre-commit
    by construction; classifying any of them as possibly-referenced would leak
    every failed build's candidate forever.
    """
    assert ig.generation_may_be_referenced(RuntimeError('build failed')) is False
    assert ig.generation_may_be_referenced(ig.IndexIntegrityError('bad db')) is False
    assert ig.generation_may_be_referenced(
        ig.PointerDurabilityError('stage failed', committed=False)
    ) is False
    assert ig.generation_may_be_referenced(
        ig.PointerDurabilityError('readback failed', committed=True)
    ) is True


def test_commit_generation_wraps_nontransient_pointer_replace_failure(tmp_path, monkeypatch):
    """A non-transient replace failure on the pointer surfaces as the durability error.

    The bounded transient-sharing-violation retry lives inside
    ``durable_replace``; anything that escapes it (a persistent access error,
    a full device) is non-transient and must not leak from ``commit_generation``
    as a raw ``OSError`` — callers only handle ``PointerDurabilityError``. The
    previously served pointer stays intact because the rename never landed.

    Fault caught: dropping the wrap so the raw OSError escapes. Kills that
    mutation: ``pytest.raises(PointerDurabilityError)`` would instead see the
    bare OSError. Platform-independent — the ``durable_replace`` seam is faked
    wholesale, so no real rename primitive is exercised.
    """
    base = tmp_path / 'index.db'
    _valid_db(generation_path(base, 1))
    commit_generation(base, generation_path(base, 1))  # served gen 1 + activation marker
    assert read_pointer(base).generation == 1

    second = _valid_db(generation_path(base, 2))
    real_durable = ig.durable_replace

    def _replace_fails_on_pointer(src, dst):
        # The activation marker already exists, so the only rename this second
        # commit reaches is the pointer's; fail it non-transiently.
        if dst.name.endswith(_pointer.POINTER_SUFFIX):
            raise OSError(13, 'permission denied')
        return real_durable(src, dst)

    monkeypatch.setattr(ig, 'durable_replace', _replace_fails_on_pointer)

    with pytest.raises(ig.PointerDurabilityError) as excinfo:
        commit_generation(base, second)

    monkeypatch.undo()
    assert excinfo.value.committed is True, (
        'a failed replace ATTEMPT is ambiguous — a filesystem may apply the '
        'rename before reporting the failure, so the target must not be '
        'discarded on this arm either'
    )
    assert second.exists()
    assert read_pointer(base).generation == 1, 'served pointer survives a non-transient replace failure'
    assert resolve_index_path(base) == generation_path(base, 1)


@pytest.mark.skipif(os.name != 'nt', reason='write-through rename is a Windows primitive')
def test_pointer_commit_requests_write_through_replace(tmp_path, monkeypatch):
    """The pointer rename must request MOVEFILE_WRITE_THROUGH on Windows.

    No byte-level oracle can observe whether a rename was flushed through the
    disk cache, so this pins the promised durability flag at the ctypes seam.

    Fault caught: issuing the rename without the write-through bit (a plain
    ``os.replace`` or MOVEFILE_REPLACE_EXISTING alone). Kills that mutation: the
    recorded flags for the pointer rename would not equal REPLACE_EXISTING set
    together with WRITE_THROUGH.
    """
    base = tmp_path / 'index.db'
    g = _valid_db(generation_path(base, 1))
    real_move = durable_file._win_move_file_ex
    seen = []

    def _spy(src, dst, flags):
        seen.append((dst, flags))
        return real_move(src, dst, flags)

    monkeypatch.setattr(durable_file, '_win_move_file_ex', _spy)

    commit_generation(base, g)

    pointer_flags = [flags for dst, flags in seen if dst.endswith(_pointer.POINTER_SUFFIX)]
    assert pointer_flags, 'the pointer commit did not use the write-through rename primitive'
    expected = durable_file._MOVEFILE_REPLACE_EXISTING | durable_file._MOVEFILE_WRITE_THROUGH
    assert all(flags == expected for flags in pointer_flags)


@pytest.mark.skipif(os.name != 'nt', reason='sharing-violation retry is a Windows path')
def test_pointer_commit_retries_transient_sharing_violation(tmp_path, monkeypatch):
    """A serving reader holding the pointer open triggers a retried rename.

    On Windows a reader without FILE_SHARE_DELETE makes the rename fail with a
    sharing violation (error 32); that handle is short-lived, so the bounded
    retry wins and the commit still lands a valid pointer.

    Fault caught: not retrying the sharing violation (raising on the first
    failure). Kills that mutation: only one attempt is recorded and the commit
    raises instead of returning generation 1.
    """
    base = tmp_path / 'index.db'
    g = _valid_db(generation_path(base, 1))
    real_move = durable_file._win_move_file_ex
    calls = {'pointer': 0}

    def _flaky_move(src, dst, flags):
        if dst.endswith(_pointer.POINTER_SUFFIX):
            calls['pointer'] += 1
            if calls['pointer'] == 1:
                raise OSError(13, 'sharing violation', dst, durable_file._ERROR_SHARING_VIOLATION)
        return real_move(src, dst, flags)

    monkeypatch.setattr(durable_file, '_win_move_file_ex', _flaky_move)
    monkeypatch.setattr(ig.time, 'sleep', lambda _s: None)

    ptr = commit_generation(base, g)

    assert calls['pointer'] >= 2, 'the pointer rename must retry a transient sharing violation'
    assert ptr.generation == 1
    assert read_pointer(base).generation == 1


@pytest.mark.skipif(os.name != 'nt', reason='sharing-violation retry is a Windows path')
def test_pointer_commit_raises_after_persistent_sharing_violation(tmp_path, monkeypatch):
    """A sharing violation that never clears must raise after the bounded retry.

    Fault caught: an unbounded retry loop, or giving up before the envelope is
    spent. Kills those mutations: the attempt count is pinned to exactly
    ``_POINTER_REPLACE_RETRIES`` and the commit must raise. An exhausted retry
    is a genuine pointer-durability failure, so it surfaces as
    ``PointerDurabilityError`` (the original OSError chained), not a raw OSError.
    """
    base = tmp_path / 'index.db'
    g = _valid_db(generation_path(base, 1))
    real_move = durable_file._win_move_file_ex
    attempts = {'pointer': 0}

    def _always_busy(src, dst, flags):
        if dst.endswith(_pointer.POINTER_SUFFIX):
            attempts['pointer'] += 1
            raise OSError(13, 'sharing violation', dst, durable_file._ERROR_SHARING_VIOLATION)
        return real_move(src, dst, flags)

    monkeypatch.setattr(durable_file, '_win_move_file_ex', _always_busy)
    monkeypatch.setattr(ig.time, 'sleep', lambda _s: None)

    with pytest.raises(ig.PointerDurabilityError) as excinfo:
        commit_generation(base, g)

    assert attempts['pointer'] == durable_file._REPLACE_RETRIES
    assert isinstance(excinfo.value.__cause__, OSError)


def test_generation_lease_covers_entire_local_lifecycle(tmp_path):
    base = tmp_path / 'index.db'

    with ig.generation_lease(base):
        with pytest.raises(ig.GenerationLeaseHeldError):
            with ig.generation_lease(base):
                pass

    with ig.generation_lease(base):
        assert ig.generation_lease_path(base).exists()


def test_a_waiting_lease_outlasts_a_short_holder_but_not_a_long_one(tmp_path):
    import threading

    base = tmp_path / 'index.db'
    held, release = threading.Event(), threading.Event()

    def hold():
        with ig.generation_lease(base):
            held.set()
            release.wait(5)

    holder = threading.Thread(target=hold)
    holder.start()
    assert held.wait(5)
    with pytest.raises(ig.GenerationLeaseHeldError):
        with ig.generation_lease(base, wait_seconds=0.1):
            pass
    threading.Timer(0.2, release.set).start()
    with ig.generation_lease(base, wait_seconds=5):
        assert not holder.is_alive() or release.is_set()
    holder.join()


def test_candidate_acquisition_adopts_only_when_probe_accepts(tmp_path):
    base = tmp_path / 'index.db'
    candidate = _valid_db(generation_path(base, 1))

    acquired = ig.adopt_or_begin_generation(
        base,
        adopt_probe=lambda path: path == candidate,
    )

    assert acquired.target == candidate
    assert acquired.adopted is True
    assert acquired.quarantined == ()
    assert candidate.exists()


def test_candidate_acquisition_quarantines_rejected_candidate_and_sidecars(tmp_path):
    base = tmp_path / 'index.db'
    candidate = _valid_db(generation_path(base, 1))
    Path(str(candidate) + '-wal').write_bytes(b'wal')
    Path(str(candidate) + '-shm').write_bytes(b'shm')

    acquired = ig.adopt_or_begin_generation(base, adopt_probe=lambda _path: False)

    assert acquired.target == candidate
    assert acquired.adopted is False
    assert len(acquired.quarantined) == 3
    assert not candidate.exists()
    assert all(path.exists() for path in acquired.quarantined)
    assert ig.numeric_generations(base) == []


def test_candidate_probe_error_preserves_candidate_for_environmental_retry(tmp_path):
    base = tmp_path / 'index.db'
    candidate = _valid_db(generation_path(base, 1))

    def _unavailable(_path):
        raise RuntimeError('key service unavailable')

    with pytest.raises(RuntimeError, match='key service unavailable'):
        ig.adopt_or_begin_generation(base, adopt_probe=_unavailable)

    assert candidate.exists()
    assert list(tmp_path.glob('*.quarantined-*')) == []


def test_full_rebuild_can_heal_marker_before_pointer_crash(tmp_path):
    base = tmp_path / 'index.db'
    orphan = generation_path(base, 1)
    _valid_db(orphan)
    _write_activation_marker(base)

    with pytest.raises(_pointer.GenerationActivationError):
        resolve_index_path(base)

    with ig.generation_lease(base):
        target = ig.begin_generation(base)
        assert target == generation_path(base, 2)
        _valid_db(target)
        commit_generation(base, target)

    assert resolve_index_path(base) == target


def test_full_rebuild_can_heal_corrupt_activated_pointer(tmp_path):
    base = tmp_path / 'index.db'
    _valid_db(generation_path(base, 4))
    _write_activation_marker(base)
    pointer_path(base).write_text('{not-json}', encoding='utf-8')

    with ig.generation_lease(base):
        target = ig.begin_generation(base)

    assert target == generation_path(base, 5)


def test_corrupt_pointer_recovery_reclaims_prior_orphans(tmp_path):
    """While the pointer stays corrupt, reads fail closed — no extant
    generation can ever be served again, so each recovery `begin_generation`
    reclaims the prior attempts instead of accreting one full-size copy per
    retry (which would starve the recovery build itself of disk). Allocation
    still advances past the highest number ever seen, reclaimed or not: a
    straggler-held file can never collide with a new build and numbering
    stays monotonic.
    """
    base = tmp_path / 'index.db'
    orphan = generation_path(base, 4)
    _valid_db(orphan)
    _write_activation_marker(base)
    pointer_path(base).write_text('{not-json}', encoding='utf-8')

    with ig.generation_lease(base):
        first_retry = ig.begin_generation(base)
    assert first_retry == generation_path(base, 5)
    assert not orphan.exists(), 'recovery reclaims the unreadable predecessor'
    _valid_db(first_retry)  # simulate a second failed attempt that also built a file

    with ig.generation_lease(base):
        second_retry = ig.begin_generation(base)
    assert second_retry == generation_path(base, 6), 'reclaimed numbers are never reused'
    assert not first_retry.exists(), 'each retry reclaims its failed predecessor'


def test_prune_reclaims_all_but_newest_while_pointer_is_corrupt(tmp_path):
    """Activated-but-corrupt is fail-closed: nothing can serve any extant
    generation until a verified rebuild heals the pointer, so prune reclaims
    them (and the forbidden legacy file) instead of raising. The newest alone
    survives — a recovery build may be writing it, and prune is not
    guaranteed the generation lease.
    """
    base = tmp_path / 'index.db'
    _valid_db(base)  # legacy bare file — forbidden once activated
    _touch_generations(base, [3, 4])
    in_flight = _valid_db(generation_path(base, 5))
    _write_activation_marker(base)
    pointer_path(base).write_text('{not-json}', encoding='utf-8')

    removed = prune_generations(base)

    assert removed >= 3
    assert _surviving_generations(base) == {5}
    assert in_flight.exists()
    assert not base.exists()


def test_prune_unlinks_sidecars_before_the_database_file(tmp_path, monkeypatch):
    """Deletion order within a victim: -wal, -shm, then the bare file, and a
    held sidecar aborts the victim. Rediscovery keys on bare generation
    filenames, so the old bare-file-first order turned a held or crashed
    sidecar unlink into a PERMANENT orphan; with the bare name deleted last
    the whole set is simply retried by the next prune.
    """
    base = tmp_path / 'index.db'
    doomed = generation_path(base, 1)
    _valid_db(doomed)
    doomed_wal = doomed.with_name(doomed.name + '-wal')
    doomed_wal.write_bytes(b'w')
    doomed.with_name(doomed.name + '-shm').write_bytes(b's')
    _valid_db(generation_path(base, 2))
    _valid_db(generation_path(base, 3))
    commit_generation(base, generation_path(base, 3))

    real_unlink = Path.unlink
    attempts = []

    def holding_unlink(self, *args, **kwargs):
        if self.name.startswith(doomed.name):
            attempts.append(self.name)
            if self.name.endswith('-wal'):
                raise PermissionError(13, 'held open')
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'unlink', holding_unlink)
    prune_generations(base, keep=1)

    assert attempts == [doomed_wal.name], 'a held sidecar aborts its victim'
    assert doomed.exists(), 'the bare file (the rediscovery anchor) outlives its sidecars'

    monkeypatch.setattr(Path, 'unlink', real_unlink)
    prune_generations(base, keep=1)
    assert not doomed.exists()
    assert not doomed_wal.exists()


def test_prune_sweeps_sidecars_orphaned_from_their_generation(tmp_path):
    """Crash debris between a victim's unlinks leaves `gen-NNNN-wal`/`-shm`
    with no bare file; rediscovery keys on bare filenames, so only a
    dedicated sweep ever revisits them. Sidecars of live generations are
    untouched.
    """
    base = tmp_path / 'index.db'
    _valid_db(generation_path(base, 3))
    commit_generation(base, generation_path(base, 3))
    orphan_wal = base.with_name(base.name + '.gen-0001-wal')
    orphan_shm = base.with_name(base.name + '.gen-0001-shm')
    orphan_wal.write_bytes(b'w')
    orphan_shm.write_bytes(b's')
    live_wal = base.with_name(base.name + '.gen-0003-wal')
    live_wal.write_bytes(b'w')

    removed = prune_generations(base, keep=2)

    assert removed >= 2
    assert not orphan_wal.exists()
    assert not orphan_shm.exists()
    assert live_wal.exists(), 'sidecars of a live generation are untouched'


def test_scheduled_cleanup_retries_a_numeric_generation_without_another_build(tmp_path, monkeypatch):
    from daecore.artifact_cleanup import reclaim_space
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    base = tmp_path / 'index.db'
    old, previous, current = [_valid_db(generation_path(base, number)) for number in (1, 2, 3)]
    sidecar = Path(str(old) + '-wal')
    sidecar.write_bytes(b'held sidecar')
    commit_generation(base, current)
    unlink = Path.unlink

    def held(path, *args, **kwargs):
        if path == sidecar:
            raise PermissionError('old generation still has a reader')
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as reader:
        reader.setattr(Path, 'unlink', held)
        prune_generations(base)
    assert old.exists() and sidecar.exists()
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        result = reclaim_space(tmp_path, index_path=base)
    assert not old.exists() and not sidecar.exists()
    assert previous.exists() and current.exists()
    assert any(item.path == old and item.status == 'removed' for item in result['outcomes'])

    _selected_for(base, 25 * 60 * 60)
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        result = reclaim_space(tmp_path, index_path=base)
    assert not previous.exists() and current.exists()
    assert any(item.path == previous and item.status == 'removed' for item in result['outcomes'])


@pytest.fixture
def publication_config(tmp_path, isolated_daecore_home, model_free_release):
    from daecore.config import load_config
    from daecore.workspace.registry import WorkspaceEntry
    from tests._authority_fixtures import write_authority
    from tests._helpers.workspace_registry import register_workspace

    root = tmp_path / 'docs'
    root.mkdir()
    register_workspace(WorkspaceEntry('ws-a', 'Docs', str(root)))
    write_authority(isolated_daecore_home, workspace_ids=('ws-a',))
    return replace(load_config(repo_root=tmp_path), index_path=tmp_path / 'index.db')


def test_global_build_validator_runs_before_pointer_commit(tmp_path, publication_config):
    from daecore.retrieval import rebuild
    from daecore.retrieval.build.state import read_finalized_build_receipt
    from daecore.workspace.registry import load_registry

    config = publication_config
    registry = load_registry()

    with pytest.raises(RuntimeError, match='semantic proof failed'):
        rebuild.build_global_index(
            config,
            registry,
            precommit_validator=lambda _path: (_ for _ in ()).throw(
                RuntimeError('semantic proof failed')
            ),
        )

    assert not pointer_path(config.index_path).exists()
    candidates = list(tmp_path.glob('index.db.gen-*'))
    assert len(candidates) == 1
    conn = connections.open_db(candidates[0])
    try:
        assert read_finalized_build_receipt(conn) is not None
    finally:
        conn.close()


def test_global_build_retains_generation_on_key_unavailable(tmp_path, monkeypatch, publication_config):
    """An environmental publication failure preserves resumable work."""
    from daecore.retrieval import rebuild
    from daecore.storage.index.key import IndexKeyUnavailable
    from daecore.workspace.registry import load_registry

    config = publication_config
    registry = load_registry()

    def fake_commit(_base, _target, **_kwargs):
        raise IndexKeyUnavailable('keychain locked')

    with monkeypatch.context() as locked, pytest.raises(IndexKeyUnavailable):
        locked.setattr(ig, 'commit_generation', fake_commit)
        rebuild.build_global_index(config, registry)

    assert not pointer_path(config.index_path).exists()
    candidates = list(tmp_path.glob('index.db.gen-*'))
    assert len(candidates) == 1
    rebuild.build_global_index(config, registry)
    assert read_pointer(config.index_path).path == candidates[0]


def test_manual_build_priority_fence_lifecycle(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.storage.index import generations as gens

    assert gens.manual_build_priority_requested_by_other() is False
    with gens.manual_build_priority('manual refresh'):
        assert gens.build_priority_path().exists()
        # The holder itself never observes its own fence: the prioritized
        # build runs the same pipeline without self-cancelling.
        assert gens.manual_build_priority_requested_by_other() is False
    assert not gens.build_priority_path().exists()


def _build_fence_owned_by(monkeypatch, tmp_path, pid):
    import json as _json

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.storage.index import generations as gens

    gens.build_priority_path().parent.mkdir(parents=True, exist_ok=True)
    gens.build_priority_path().write_text(
        _json.dumps({'schema': 1, 'pid': pid, 'reason': 'x', 'created_at': 0}), encoding='utf-8',
    )
    return gens


@pytest.mark.skipif(os.name != 'nt', reason='a Windows process object outlives its exit')
def test_a_build_fence_whose_owner_exited_is_inactive_while_a_handle_keeps_its_pid(monkeypatch, tmp_path):
    owner = subprocess.Popen([sys.executable, '-c', 'pass'])
    owner.wait(timeout=60)
    gens = _build_fence_owned_by(monkeypatch, tmp_path, owner.pid)
    assert gens.manual_build_priority_requested_by_other() is False


@pytest.mark.skipif(os.name != 'nt', reason='the System process refuses inspection')
def test_a_build_fence_whose_owner_cannot_be_inspected_stays_active(monkeypatch, tmp_path):
    gens = _build_fence_owned_by(monkeypatch, tmp_path, 4)
    assert gens.manual_build_priority_requested_by_other() is True


def test_manual_build_priority_foreign_and_stale_owners(monkeypatch, tmp_path):
    import json as _json
    import os as _os

    import pytest as _pytest

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.relay_support import processes
    from daecore.storage.index import generations as gens

    gens.build_priority_path().parent.mkdir(parents=True, exist_ok=True)
    gens.build_priority_path().write_text(
        _json.dumps({'schema': 1, 'pid': 999999, 'reason': 'x', 'created_at': 0}),
        encoding='utf-8',
    )

    # A LIVE foreign owner is observed and refuses a second fence.
    monkeypatch.setattr(processes, 'pid_is_alive', lambda pid: True)
    assert gens.manual_build_priority_requested_by_other() is True
    with _pytest.raises(gens.GenerationLeaseHeldError):
        with gens.manual_build_priority():
            pass

    # A DEAD owner's fence is inactive and reclaimed by the next holder —
    # a crashed refresh can never wedge automatic synchronization off.
    monkeypatch.setattr(processes, 'pid_is_alive', lambda pid: False)
    assert gens.manual_build_priority_requested_by_other() is False
    with gens.manual_build_priority():
        payload = _json.loads(
            gens.build_priority_path().read_text(encoding='utf-8')
        )
        assert payload['pid'] == _os.getpid()


@pytest.mark.parametrize('payload', [
    {'schema': 2, 'pid': 123, 'reason': 'future'},
    {'schema': ig._BUILD_PRIORITY_SCHEMA, 'pid': 0},
    'malformed',
])
def test_manual_build_priority_refuses_an_unreadable_fence(
    monkeypatch,
    tmp_path,
    payload,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.storage.index import generations as gens

    gens.build_priority_path().parent.mkdir(parents=True, exist_ok=True)
    gens.build_priority_path().write_text(
        json.dumps(payload) if isinstance(payload, dict) else payload,
        encoding='utf-8',
    )

    with pytest.raises(gens.BuildPriorityFenceError):
        gens.manual_build_priority_requested_by_other()
    with pytest.raises(gens.BuildPriorityFenceError):
        with gens.manual_build_priority():
            pass
