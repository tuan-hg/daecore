"""Cleanup removes what nothing serves, side files first, and never the served index or a build that can go on."""
from __future__ import annotations

from pathlib import Path

import pytest

from daecore.storage.index import pointer as _pointer
from daecore.storage.index.generations import retention
from daecore.storage.index.generations.publication import commit_generation
from daecore.storage.index.generations.retention import prune_generations
from daecore.storage.index.pointer import (
    generation_path,
    pointer_path,
    resolve_index_path,
)
from tests._helpers.index_files import (
    date_pointer,
    surviving_generations,
    touch_generations,
    valid_db,
    write_activation_marker,
)

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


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
    assert sorted(retention.numeric_generations(base)) == [(1, first), (2, second)]
    assert retention.orphaned_generation_sidecars(base) == [orphan_wal]


def test_prune_keeps_pointer_and_next_candidate_when_numerically_old(tmp_path):
    base = tmp_path / 'index.db'
    # Point at gen 2 — numerically old (a rollback / crashed-later-build state).
    # Create the valid encrypted generation before placeholder siblings; empty
    # files are not ciphertext and must not become key-resolution witnesses.
    valid_db(generation_path(base, 2))
    touch_generations(base, [1, 3, 4, 5])
    commit_generation(base, generation_path(base, 2))

    prune_generations(base, keep=2)

    survivors = surviving_generations(base)
    assert 2 in survivors, 'the pointed-to generation must never be pruned'
    assert {4, 5} <= survivors, 'the `keep` newest generations survive'
    assert 3 in survivors, 'the pointer-relative unserved candidate remains resumable'
    assert 1 not in survivors, 'older unreferenced generations go'
    assert resolve_index_path(base) == generation_path(base, 2)


@pytest.mark.parametrize('selected_for, predecessor_stays', [
    (retention.PREDECESSOR_GRACE_SECONDS - 600, True),
    (retention.PREDECESSOR_GRACE_SECONDS + 600, False),
    # A clock that moved back cannot show how long the generation has served.
    (-7 * retention.PREDECESSOR_GRACE_SECONDS, True),
])
def test_prune_releases_the_predecessor_after_its_grace(tmp_path, selected_for, predecessor_stays):
    base = tmp_path / 'index.db'
    valid_db(generation_path(base, 2))
    touch_generations(base, [1])
    commit_generation(base, generation_path(base, 2))
    date_pointer(base, selected_for)

    prune_generations(base)

    assert surviving_generations(base) == ({1, 2} if predecessor_stays else {2})
    touch_generations(base, [3])  # a build that can still be resumed
    prune_generations(base)
    assert {2, 3} <= surviving_generations(base)
    assert resolve_index_path(base) == generation_path(base, 2)


def test_prune_retires_legacy_bare_index_once_a_pointer_exists(tmp_path):
    base = tmp_path / 'index.db'
    valid_db(base)  # legacy bare index
    valid_db(generation_path(base, 1))
    commit_generation(base, generation_path(base, 1))
    assert base.exists(), 'bare index present before prune'

    prune_generations(base, keep=2)

    assert not base.exists(), 'legacy bare index.db must be retired once a pointer exists'
    assert resolve_index_path(base) == generation_path(base, 1)


def test_prune_is_a_noop_before_a_pointer_is_born(tmp_path):
    base = tmp_path / 'index.db'
    valid_db(base)
    touch_generations(base, [1, 2])

    removed = prune_generations(base, keep=1)

    assert removed == 0, 'no pointer → direct base file is untouched'
    assert base.exists()
    assert surviving_generations(base) == {1, 2}


def test_prune_reclaims_all_but_newest_while_pointer_is_corrupt(tmp_path):
    """Activated-but-corrupt is fail-closed: nothing can serve any extant
    generation until a verified rebuild heals the pointer, so prune reclaims
    them (and the forbidden legacy file) instead of raising. The newest alone
    survives — a recovery build may be writing it, and prune is not
    guaranteed the generation lease.
    """
    base = tmp_path / 'index.db'
    valid_db(base)  # legacy bare file — forbidden once activated
    touch_generations(base, [3, 4])
    in_flight = valid_db(generation_path(base, 5))
    write_activation_marker(base)
    pointer_path(base).write_text('{not-json}', encoding='utf-8')

    removed = prune_generations(base)

    assert removed >= 3
    assert surviving_generations(base) == {5}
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
    valid_db(doomed)
    doomed_wal = doomed.with_name(doomed.name + '-wal')
    doomed_wal.write_bytes(b'w')
    doomed.with_name(doomed.name + '-shm').write_bytes(b's')
    valid_db(generation_path(base, 2))
    valid_db(generation_path(base, 3))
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
    valid_db(generation_path(base, 3))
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
    old, previous, current = [valid_db(generation_path(base, number)) for number in (1, 2, 3)]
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

    date_pointer(base, 25 * 60 * 60)
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        result = reclaim_space(tmp_path, index_path=base)
    assert not previous.exists() and current.exists()
    assert any(item.path == previous and item.status == 'removed' for item in result['outcomes'])
