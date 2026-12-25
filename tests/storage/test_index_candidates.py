"""Which file the next build writes: a stopped build goes on, a rejected one is kept aside, and a new one never reuses a number."""
from __future__ import annotations

from pathlib import Path

import pytest

from daecore.storage.index import pointer as _pointer
from daecore.storage.index.generations import candidates, lease, retention
from daecore.storage.index.generations.publication import commit_generation
from daecore.storage.index.pointer import (
    generation_path,
    pointer_path,
    resolve_index_path,
)
from tests._helpers.index_files import valid_db, write_activation_marker

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def test_candidate_acquisition_adopts_only_when_probe_accepts(tmp_path):
    base = tmp_path / 'index.db'
    candidate = valid_db(generation_path(base, 1))

    acquired = candidates.adopt_or_begin_generation(
        base,
        adopt_probe=lambda path: path == candidate,
    )

    assert acquired.target == candidate
    assert acquired.adopted is True
    assert acquired.quarantined == ()
    assert candidate.exists()


def test_candidate_acquisition_quarantines_rejected_candidate_and_sidecars(tmp_path):
    base = tmp_path / 'index.db'
    candidate = valid_db(generation_path(base, 1))
    Path(str(candidate) + '-wal').write_bytes(b'wal')
    Path(str(candidate) + '-shm').write_bytes(b'shm')

    acquired = candidates.adopt_or_begin_generation(base, adopt_probe=lambda _path: False)

    assert acquired.target == candidate
    assert acquired.adopted is False
    assert len(acquired.quarantined) == 3
    assert not candidate.exists()
    assert all(path.exists() for path in acquired.quarantined)
    assert retention.numeric_generations(base) == []


def test_candidate_probe_error_preserves_candidate_for_environmental_retry(tmp_path):
    base = tmp_path / 'index.db'
    candidate = valid_db(generation_path(base, 1))

    def _unavailable(_path):
        raise RuntimeError('key service unavailable')

    with pytest.raises(RuntimeError, match='key service unavailable'):
        candidates.adopt_or_begin_generation(base, adopt_probe=_unavailable)

    assert candidate.exists()
    assert list(tmp_path.glob('*.quarantined-*')) == []


def test_full_rebuild_can_heal_marker_before_pointer_crash(tmp_path):
    base = tmp_path / 'index.db'
    orphan = generation_path(base, 1)
    valid_db(orphan)
    write_activation_marker(base)

    with pytest.raises(_pointer.GenerationActivationError):
        resolve_index_path(base)

    with lease.generation_lease(base):
        target = candidates.begin_generation(base)
        assert target == generation_path(base, 2)
        valid_db(target)
        commit_generation(base, target)

    assert resolve_index_path(base) == target


def test_full_rebuild_can_heal_corrupt_activated_pointer(tmp_path):
    base = tmp_path / 'index.db'
    valid_db(generation_path(base, 4))
    write_activation_marker(base)
    pointer_path(base).write_text('{not-json}', encoding='utf-8')

    with lease.generation_lease(base):
        target = candidates.begin_generation(base)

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
    valid_db(orphan)
    write_activation_marker(base)
    pointer_path(base).write_text('{not-json}', encoding='utf-8')

    with lease.generation_lease(base):
        first_retry = candidates.begin_generation(base)
    assert first_retry == generation_path(base, 5)
    assert not orphan.exists(), 'recovery reclaims the unreadable predecessor'
    valid_db(first_retry)  # simulate a second failed attempt that also built a file

    with lease.generation_lease(base):
        second_retry = candidates.begin_generation(base)
    assert second_retry == generation_path(base, 6), 'reclaimed numbers are never reused'
    assert not first_retry.exists(), 'each retry reclaims its failed predecessor'


@pytest.mark.parametrize('left', [[], [1]], ids=['no other file', 'the one before it'])
def test_a_new_file_never_takes_the_name_of_the_lost_one(tmp_path, left):
    """The pointer keeps naming the lost file until a build is complete, so a file under that name would be served at
    once, half built."""
    base = tmp_path / 'index.db'
    for _build in range(2):
        commit_generation(base, valid_db(candidates.begin_generation(base)))
    for number in {1, 2} - set(left):
        generation_path(base, number).unlink()

    target = valid_db(candidates.begin_generation(base))

    assert target == generation_path(base, 3)
    with pytest.raises(_pointer.GenerationActivationError, match='dangling'):
        resolve_index_path(base)
    commit_generation(base, target)
    assert resolve_index_path(base) == target
