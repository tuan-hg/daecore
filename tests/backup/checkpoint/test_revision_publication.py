"""A published restore retires old edit handles; an unpublished rollback does not."""
from contextlib import closing

import pytest

from daecore.backup.checkpoint.contracts import CheckpointError
from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.memory.canonical.database import CanonicalDatabase
from daecore.security.key_material import derive_project_key
from tests.backup.checkpoint._restore_fixtures import (
    MASTER_KEY,
    _canonical_mutation,
    _config,
    _offline_restore_host,  # noqa: F401 -- offline host fixture
    _project_with,
    _restore,
    _seed_project,
    _share_home_identity,
    seeded_reference,
)


def _observe(home, body):
    with closing(CanonicalDatabase(home / 'projects' / 'default', derive_project_key(MASTER_KEY, 'default'),
                                  mode='recovery-ro')) as reader:
        return reader.observe_record(seeded_reference(body))


def test_each_successful_restore_invalidates_prior_handles_even_for_identical_payloads(tmp_path, monkeypatch):
    source, destination, checkpoint = (tmp_path / name for name in ('source', 'destination', 'checkpoint'))
    body = 'Exactly the same retained state after restoration.'
    with _canonical_mutation():
        _seed_project(source, 'source', body)
        CanonicalCheckpointEngine(source, MASTER_KEY).create_explicit(checkpoint)
        _share_home_identity(source, destination)
        _seed_project(destination, 'destination', 'A current record before restoration.')
    before = _observe(source, body)
    _project_with(monkeypatch, tmp_path, lambda _config: 1)
    engine = CanonicalCheckpointEngine(destination, MASTER_KEY)

    _restore(engine, _config(destination), checkpoint)
    first = _observe(destination, body)
    _restore(engine, _config(destination), checkpoint)
    second = _observe(destination, body)

    assert first.record.to_dict() == second.record.to_dict() == before.record.to_dict()
    assert len({before.memory_revision, first.memory_revision, second.memory_revision}) == 3
    assert _observe(source, body).memory_revision == before.memory_revision


def test_an_unpublished_failed_restore_preserves_the_live_token(tmp_path, monkeypatch):
    source, destination, checkpoint = (tmp_path / name for name in ('source', 'destination', 'checkpoint'))
    with _canonical_mutation():
        _seed_project(source, 'source', 'The checkpoint record.')
        CanonicalCheckpointEngine(source, MASTER_KEY).create_explicit(checkpoint)
        _share_home_identity(source, destination)
        _seed_project(destination, 'destination', 'Keep this live record.')
    before = _observe(destination, 'Keep this live record.')

    def refuse(_config):
        raise RuntimeError('publication qualification failed')

    _project_with(monkeypatch, tmp_path, refuse)
    with pytest.raises(CheckpointError, match='publication qualification failed'):
        _restore(CanonicalCheckpointEngine(destination, MASTER_KEY), _config(destination), checkpoint)

    after = _observe(destination, 'Keep this live record.')
    assert after.record.to_dict() == before.record.to_dict()
    assert after.memory_revision == before.memory_revision
