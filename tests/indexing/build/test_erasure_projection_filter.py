"""The memory projection build drops records the erasure authority fences."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.canonical.erasure_ledger import (
    ErasureAuthority,
    ErasureAuthorityError,
    ErasureTarget,
)
from daecore.memory.store import MemoryStore
from daecore.retrieval.build.pipeline import _erasure_admitted_batches
from tests._helpers.erasure import seal_erasure

_NOW = datetime(2026, 8, 29, 12, tzinfo=UTC)


def _config(root):
    return SimpleNamespace(
        repo_root=root / 'project',
        memory_root=root / 'home' / 'memory',
    )


def _remember(store, content, *, now=_NOW):
    return store.remember(content, now=now).record


def test_rebuild_batches_drop_marked_records_and_keep_recreated_ones(tmp_path):
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    config = _config(tmp_path)
    home = tmp_path / 'home'
    store = MemoryStore(config)
    erased = _remember(store, 'replayed around the gates', now=_NOW)
    kept = _remember(store, 'ordinary record', now=_NOW)
    recreated = _remember(
        store, 're-created after erasure', now=_NOW + timedelta(days=2),
    )
    with operation_scope(
        'daecore.background.due_forget_sweep', initiator=Initiator.SCHEDULER,
    ):
        with ErasureAuthority.open(home, key_config=config, create=True) as authority:
            seal_erasure(
                authority,
                [
                    ErasureTarget(erased.id, erased.incarnation_id),
                    ErasureTarget(recreated.id, 'f' * 64),
                ],
                request_id='fg_' + 'd' * 32,
                at=_NOW + timedelta(days=1),
            )

    batches = list(_erasure_admitted_batches(
        config,
        store,
        store.iter_record_batches(include_inactive=True, batch_size=2),
    ))

    projected = {record.id for batch in batches for record in batch}
    assert erased.id not in projected
    assert kept.id in projected
    assert recreated.id in projected


def test_rebuild_fails_closed_when_the_ledger_is_rolled_back(tmp_path):
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    config = _config(tmp_path)
    store = MemoryStore(config)
    record = _remember(store, 'floor mismatch build', now=_NOW)
    with operation_scope(
        'daecore.background.due_forget_sweep', initiator=Initiator.SCHEDULER,
    ):
        # A completed erasure recorded its floor in the store, then the
        # ledger disappeared: the build must refuse rather than republish.
        store.database.commit_erasure(
            {record.id: record.incarnation_id}, erasure_generation=1,
        )

    with pytest.raises(ErasureAuthorityError, match='is missing'):
        list(_erasure_admitted_batches(
            config,
            store,
            store.iter_record_batches(include_inactive=True, batch_size=2),
        ))


def test_project_memories_reraises_authority_errors_instead_of_degrading(
    monkeypatch, tmp_path,
):
    """The fail-closed gate must FAIL the build, not degrade it.

    `_project_memories` converts most projection failures into a degraded
    memory-less publish. An `ErasureAuthorityError` is the tamper signal the
    admission seam exists to raise — swallowing it would report a successful
    refresh over a store that cannot prove its erasures. The degraded branch
    would touch the connection (`clear_projected_memory_rows`), so passing an
    inert object proves the typed branch re-raised before any handling.
    """
    from types import SimpleNamespace

    from daecore.memory import store as memory_store
    from daecore.retrieval.build import pipeline
    from daecore.workspace.project_links import ProjectView

    class _Database:
        # Citation roots come from the store's projects; this one has no links.
        project_view = staticmethod(ProjectView)

        @staticmethod
        def erasure_generation_floor() -> int:
            return 1

    class _Store:
        database = _Database()

        def iter_record_batches(self, **_kwargs):
            return iter([])

        def close(self):
            pass

    seen = []

    def open_store(_cfg, *, create):
        seen.append(create)
        return _Store()

    monkeypatch.setattr(memory_store, 'MemoryStore', open_store)
    monkeypatch.setattr(
        pipeline, '_serving_vectors_compatible', lambda *a, **k: False,
    )

    def _raise_authority(*_args, **_kwargs):
        raise ErasureAuthorityError('ledger rolled back')

    monkeypatch.setattr(pipeline, 'project_memory_records', _raise_authority)

    with pytest.raises(ErasureAuthorityError, match='ledger rolled back'):
        pipeline._project_memories(
            object(),
            serving=None,
            root_config=SimpleNamespace(memory_root=tmp_path / 'projects'),
            contract=SimpleNamespace(embedder_model='m'),
            embedder=None,
            now_epoch=1,
            reuse_inference_artifacts=False,
        )
    assert seen == [False]
