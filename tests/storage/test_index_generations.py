"""Generation-pointer index scheme — prune safety, reopen token, install atomicity.

Pins the invariants of `daecore.storage.index_generations`, the corruption-fix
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
  - commit_generation must survive a transient Windows sharing violation on the
    pointer replace (a serving daemon holds the pointer open for read).
"""
from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from daecore import storage
from daecore.storage import index_generations as ig
from daecore.storage.index_generations import (
    commit_generation,
    generation_path,
    generation_token,
    pointer_path,
    prune_generations,
    read_pointer,
    resolve_index_path,
)

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def _valid_db(path):
    """Create a minimal valid SQLite database (passes PRAGMA quick_check)."""
    sqlite3.connect(str(path)).close()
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


# --- prune_generations: never evict the live generation --------------------

def test_prune_keeps_pointer_generation_even_when_numerically_old(tmp_path):
    base = tmp_path / 'index.db'
    _touch_generations(base, [1, 2, 3, 4, 5])
    # Point at gen 2 — numerically old (a rollback / crashed-later-build state).
    _valid_db(generation_path(base, 2))
    commit_generation(base, generation_path(base, 2))

    prune_generations(base, keep=2)

    survivors = _surviving_generations(base)
    assert 2 in survivors, 'the pointed-to generation must never be pruned'
    assert {4, 5} <= survivors, 'the `keep` newest generations survive'
    assert 1 not in survivors and 3 not in survivors, 'older non-pointer gens go'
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

    assert removed == 0, 'no pointer → legacy layout is untouched'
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
    pointer = ig.Pointer(generation=1, path=generation, created_at=1.0)
    tokens = iter([
        (1, 1.0, 10),
        (2, 2.0, 10),
        (1, 3.0, 10),
        (1, 3.0, 10),
    ])
    monkeypatch.setattr(ig, 'generation_token', lambda _base: next(tokens))
    monkeypatch.setattr(ig, 'read_pointer', lambda _base: pointer)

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
    pointer = ig.Pointer(generation=1, path=generation, created_at=1.0)
    counter = iter(range(20))
    monkeypatch.setattr(
        ig,
        'generation_token',
        lambda _base: (next(counter), 0.0, 0),
    )
    monkeypatch.setattr(ig, 'read_pointer', lambda _base: pointer)

    with pytest.raises(ig.GenerationSnapshotChangedError):
        ig.capture_generation_snapshot(base, max_attempts=3)


# --- commit_generation: survive a transient Windows sharing violation -------

def test_commit_generation_retries_pointer_replace_on_transient_permission_error(
    tmp_path, monkeypatch,
):
    base = tmp_path / 'index.db'
    g = _valid_db(generation_path(base, 1))
    real_replace = os.replace
    calls = {'n': 0}

    def _flaky_replace(src, dst):
        calls['n'] += 1
        if calls['n'] == 1:
            raise PermissionError(13, 'The process cannot access the file')
        return real_replace(src, dst)

    monkeypatch.setattr(ig.os, 'replace', _flaky_replace)

    ptr = commit_generation(base, g)

    assert calls['n'] >= 2, 'pointer replace must retry after a transient PermissionError'
    assert ptr.generation == 1
    assert read_pointer(base).generation == 1


def test_generation_lease_covers_entire_local_lifecycle(tmp_path):
    base = tmp_path / 'index.db'

    with ig.generation_lease(base):
        with pytest.raises(ig.GenerationLeaseHeldError):
            with ig.generation_lease(base):
                pass

    with ig.generation_lease(base):
        assert ig.generation_lease_path(base).exists()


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
    assert ig._numeric_generations(base) == []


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
    ig.generation_activation_marker(base).write_text('{}', encoding='utf-8')

    with pytest.raises(ig.GenerationActivationError):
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
    ig.generation_activation_marker(base).write_text('{}', encoding='utf-8')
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
    ig.generation_activation_marker(base).write_text('{}', encoding='utf-8')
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
    ig.generation_activation_marker(base).write_text('{}', encoding='utf-8')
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


def test_global_build_validator_runs_before_pointer_commit(tmp_path, monkeypatch):
    from daecore.config import SecurityConfig, load_config
    from daecore.retrieval import indexer

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    config = load_config(repo_root=tmp_path)
    config = replace(
        config,
        index_path=tmp_path / 'index.db',
        # This test isolates publication ordering.  Keep it out of the host
        # keychain; encrypted first-build behavior has dedicated coverage.
        security=SecurityConfig(encrypt_at_rest=False),
    )
    registry = type('Registry', (), {'workspaces': []})()

    with pytest.raises(RuntimeError, match='semantic proof failed'):
        indexer._build_global_index_leased(
            config,
            registry,
            precommit_validator=lambda _path: (_ for _ in ()).throw(
                RuntimeError('semantic proof failed')
            ),
        )

    assert not pointer_path(config.index_path).exists()
    candidates = list(tmp_path.glob('index.db.gen-*'))
    assert len(candidates) == 1
    from daecore.retrieval.build.state import read_finalized_build_receipt

    conn = storage.open_db(candidates[0])
    try:
        assert read_finalized_build_receipt(conn) is not None
    finally:
        conn.close()


def test_global_build_retains_generation_on_key_unavailable(tmp_path, monkeypatch):
    """An environmental publication failure preserves resumable work."""
    from daecore.config import SecurityConfig, load_config
    from daecore.retrieval import indexer
    from daecore.storage.index_key import IndexKeyUnavailable

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    config = load_config(repo_root=tmp_path)
    config = replace(
        config,
        index_path=tmp_path / 'index.db',
        security=SecurityConfig(encrypt_at_rest=False),
    )
    registry = type('Registry', (), {'workspaces': []})()

    def fake_commit(_base, _target):
        raise IndexKeyUnavailable('keychain locked')

    monkeypatch.setattr(ig, 'commit_generation', fake_commit)

    with pytest.raises(IndexKeyUnavailable):
        indexer._build_global_index_leased(config, registry)

    assert not pointer_path(config.index_path).exists()
    candidates = list(tmp_path.glob('index.db.gen-*'))
    assert len(candidates) == 1
