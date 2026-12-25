"""A built index is served only once its pointer reached the disk, and a failed switch says which file may be served."""
from __future__ import annotations

import os
import time
from dataclasses import replace
from pathlib import Path

import pytest

from daecore import _durable_file as durable_file
from daecore.storage.index import connections
from daecore.storage.index import pointer as _pointer
from daecore.storage.index.generations import publication
from daecore.storage.index.generations.publication import commit_generation
from daecore.storage.index.pointer import (
    generation_path,
    pointer_path,
    read_pointer,
    resolve_index_path,
)
from tests._helpers.index_files import valid_db

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def test_preplaced_control_temporaries_cannot_redirect_pointer_or_activation_writes(tmp_path):
    base = tmp_path / 'index.db'
    protected = tmp_path / 'private'
    protected.write_bytes(b'private original')
    controls = [pointer_path(base), _pointer.generation_activation_marker(base)]
    for control in controls:
        control.with_name(control.name + f'.tmp.{os.getpid()}').hardlink_to(protected)
    built = valid_db(generation_path(base, 1))
    commit_generation(base, built)
    assert read_pointer(base).generation == 1
    assert protected.read_bytes() == b'private original'
    for control in controls:
        assert control.with_name(control.name + f'.tmp.{os.getpid()}').read_bytes() == b'private original'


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
    valid_db(generation_path(base, 1))
    commit_generation(base, generation_path(base, 1))
    assert read_pointer(base).generation == 1

    second = valid_db(generation_path(base, 2))
    pp = pointer_path(base)

    def _flush_fails(_fd):
        raise OSError(28, 'no space left on device')

    # The activation marker already exists from the first commit, so the sole
    # fsync reached during the second commit is the pointer tmp flush.
    monkeypatch.setattr(os, 'fsync', _flush_fails)

    with pytest.raises(publication.PointerDurabilityError) as excinfo:
        commit_generation(base, second)

    monkeypatch.undo()
    assert excinfo.value.committed is False, (
        'a staging failure precedes the replacement — the target is provably '
        'unreferenced and callers may discard it'
    )
    assert publication.generation_may_be_referenced(excinfo.value) is False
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
    g = valid_db(generation_path(base, 1))
    real_durable = publication.durable_replace

    def _torn_replace(src, dst):
        real_durable(src, dst)
        if dst.name.endswith(_pointer.POINTER_SUFFIX):
            dst.write_bytes(b'{"schema": 1, "generation": 1, "filename": "torn"}')

    monkeypatch.setattr(publication, 'durable_replace', _torn_replace)

    with pytest.raises(publication.PointerDurabilityError) as excinfo:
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
    valid_db(generation_path(base, 1))
    commit_generation(base, generation_path(base, 1))
    assert read_pointer(base).generation == 1

    second = valid_db(generation_path(base, 2))
    real_read_bytes = Path.read_bytes

    def _readback_fails(self):
        if self.name.endswith(_pointer.POINTER_SUFFIX):
            raise OSError(5, 'injected transient I/O error on readback')
        return real_read_bytes(self)

    monkeypatch.setattr(Path, 'read_bytes', _readback_fails)

    with pytest.raises(publication.PointerDurabilityError) as excinfo:
        commit_generation(base, second)

    monkeypatch.undo()
    assert excinfo.value.committed is True
    assert publication.generation_may_be_referenced(excinfo.value) is True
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
    assert publication.generation_may_be_referenced(RuntimeError('build failed')) is False
    assert publication.generation_may_be_referenced(publication.IndexIntegrityError('bad db')) is False
    assert publication.generation_may_be_referenced(
        publication.PointerDurabilityError('stage failed', committed=False)
    ) is False
    assert publication.generation_may_be_referenced(
        publication.PointerDurabilityError('readback failed', committed=True)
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
    valid_db(generation_path(base, 1))
    commit_generation(base, generation_path(base, 1))  # served gen 1 + activation marker
    assert read_pointer(base).generation == 1

    second = valid_db(generation_path(base, 2))
    real_durable = publication.durable_replace

    def _replace_fails_on_pointer(src, dst):
        # The activation marker already exists, so the only rename this second
        # commit reaches is the pointer's; fail it non-transiently.
        if dst.name.endswith(_pointer.POINTER_SUFFIX):
            raise OSError(13, 'permission denied')
        return real_durable(src, dst)

    monkeypatch.setattr(publication, 'durable_replace', _replace_fails_on_pointer)

    with pytest.raises(publication.PointerDurabilityError) as excinfo:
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
    g = valid_db(generation_path(base, 1))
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
    g = valid_db(generation_path(base, 1))
    real_move = durable_file._win_move_file_ex
    calls = {'pointer': 0}

    def _flaky_move(src, dst, flags):
        if dst.endswith(_pointer.POINTER_SUFFIX):
            calls['pointer'] += 1
            if calls['pointer'] == 1:
                raise OSError(13, 'sharing violation', dst, durable_file._ERROR_SHARING_VIOLATION)
        return real_move(src, dst, flags)

    monkeypatch.setattr(durable_file, '_win_move_file_ex', _flaky_move)
    monkeypatch.setattr(time, 'sleep', lambda _s: None)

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
    g = valid_db(generation_path(base, 1))
    real_move = durable_file._win_move_file_ex
    attempts = {'pointer': 0}

    def _always_busy(src, dst, flags):
        if dst.endswith(_pointer.POINTER_SUFFIX):
            attempts['pointer'] += 1
            raise OSError(13, 'sharing violation', dst, durable_file._ERROR_SHARING_VIOLATION)
        return real_move(src, dst, flags)

    monkeypatch.setattr(durable_file, '_win_move_file_ex', _always_busy)
    monkeypatch.setattr(time, 'sleep', lambda _s: None)

    with pytest.raises(publication.PointerDurabilityError) as excinfo:
        commit_generation(base, g)

    assert attempts['pointer'] == durable_file._REPLACE_RETRIES
    assert isinstance(excinfo.value.__cause__, OSError)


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
        locked.setattr(publication, 'commit_generation', fake_commit)
        rebuild.build_global_index(config, registry)

    assert not pointer_path(config.index_path).exists()
    candidates = list(tmp_path.glob('index.db.gen-*'))
    assert len(candidates) == 1
    rebuild.build_global_index(config, registry)
    assert read_pointer(config.index_path).path == candidates[0]
