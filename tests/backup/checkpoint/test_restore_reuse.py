"""A checkpoint stays restorable after a restore that did not finish."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.backup.checkpoint._restore_fixtures import (  # noqa: F401
    MASTER_KEY,
    _canonical_mutation,
    _config,
    _offline_restore_host,
    _read_project,
    _restore,
    _seed_governed_state,
    _seed_project,
    _share_home_identity,
    seeded_reference,
)


def _checkpoint_inventory(checkpoint: Path) -> dict[str, int]:
    return {
        str(path.relative_to(checkpoint).as_posix()): path.stat().st_size
        for path in sorted(checkpoint.rglob('*'))
        if path.is_file()
    }


def test_a_failed_restore_leaves_the_checkpoint_restorable(
    tmp_path,
    monkeypatch,
) -> None:
    """Reading a checkpoint must not alter it, or one failure destroys it.

    Staging opens the checkpoint's SQLCipher databases, and opening a SQLite
    database writes `-wal` and `-shm` beside it. Those files are not in the
    sealed manifest, so the checkpoint's own file-set verification refuses it
    from then on: a restore that failed for an unrelated reason — the index
    rebuild deferring on a low-memory host is the measured one — would leave
    the operator holding a checkpoint that can never be restored again.
    """
    from daecore.backup.checkpoint import restore as restore_module
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    source_home = tmp_path / "source"
    destination_home = tmp_path / "destination"
    checkpoint = tmp_path / "checkpoint"
    with _canonical_mutation():
        _seed_project(source_home, "source-record", "from checkpoint")
        CanonicalCheckpointEngine(source_home, MASTER_KEY).create_explicit(checkpoint)
        _share_home_identity(source_home, destination_home)
        _seed_project(destination_home, "destination-record", "keep me")
    sealed = _checkpoint_inventory(checkpoint)

    def _fail_rebuild(_config, *, required):
        raise RuntimeError("rebuild failed")

    monkeypatch.setattr(restore_module, "_rebuild_derived_index", _fail_rebuild)
    with pytest.raises(Exception, match="rebuild failed"):
        engine = CanonicalCheckpointEngine(destination_home, MASTER_KEY)
        _restore(
            engine, _config(destination_home), checkpoint,
        )

    assert _checkpoint_inventory(checkpoint) == sealed

    # The claim is that the checkpoint is still usable, not merely that its
    # directory listing matches: a second restore has to run and land.
    monkeypatch.setattr(
        restore_module, "_rebuild_derived_index", lambda _config, *, required: None,
    )
    engine = CanonicalCheckpointEngine(destination_home, MASTER_KEY)
    result = _restore(
        engine, _config(destination_home), checkpoint,
    )

    assert result.project_count == 1
    assert set(_read_project(destination_home)) == {
        seeded_reference("from checkpoint")
    }
