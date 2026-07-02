"""MemoryStore writes populate schema-v2 defaults and validate before commit."""
from __future__ import annotations

import types
from pathlib import Path

import pytest

from daecore.memory.coordinates import ActionVector, MemoryKind
from daecore.memory.schema import MemoryRecord, MemoryTier
from daecore.memory.store import MemoryStore
from daecore.memory.validation import RecordValidationError

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )


def _store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(types.SimpleNamespace(memory_root=tmp_path))


def test_add_populates_content_type_from_types_first_value(tmp_path: Path) -> None:
    store = _store(tmp_path)
    rec = _remember_typed(store, 'trap content', ['trap'], tier=MemoryTier.LONG)
    assert rec.content_type == 'trap'


def test_remember_stamps_active_workspace(tmp_path: Path) -> None:
    # A new memory is stamped with the active workspace at write time.
    from daecore.workspace.registry import (
        WorkspaceEntry,
        register_workspace,
        write_active_workspace,
    )

    register_workspace(WorkspaceEntry(
        workspace_id='ws-active', display_name='r', root_path=str(tmp_path / 'r'),
    ))
    write_active_workspace('ws-active')
    store = _store(tmp_path / 'mem')
    rec = _remember_typed(store, 'x', ['observation'], tier=MemoryTier.LONG)
    assert rec.workspace_id == 'ws-active'


def test_remember_without_active_workspace_is_unstamped(tmp_path: Path) -> None:
    # No active pointer (single-repo / not yet `daecore use`d) -> NULL stamp.
    store = _store(tmp_path / 'mem')
    rec = _remember_typed(store, 'x', ['observation'], tier=MemoryTier.LONG)
    assert rec.workspace_id is None


def test_record_to_chunk_carries_workspace_id_and_memory_class(tmp_path: Path) -> None:
    # The projection carries the origin tag onto the chunk row AND marks it
    # memory_class != 'corpus', so the corpus workspace filter exempts it.
    from daecore.memory.index_projection import record_to_chunk

    rec = MemoryRecord(
        id='m', content='x', tier=MemoryTier.LONG, types=['observation'],
        workspace_id='ws-xyz',
    )
    chunk = record_to_chunk(rec)
    assert chunk['workspace_id'] == 'ws-xyz'
    assert chunk['memory_class'] != 'corpus'


def test_add_populates_action_vector_from_content_type_default(tmp_path: Path) -> None:
    store = _store(tmp_path)
    rec = _remember_typed(store, 'trap content', ['trap'], tier=MemoryTier.LONG)
    assert rec.action_vector == ActionVector.GUARD.value


def test_add_populates_memory_kind_from_content_type_default(tmp_path: Path) -> None:
    store = _store(tmp_path)
    rec = _remember_typed(store, 'constraint content', ['constraint'], tier=MemoryTier.LONG)
    assert rec.memory_kind == MemoryKind.SEMANTIC.value


def test_add_defaults_observed_at_to_created_at(tmp_path: Path) -> None:
    store = _store(tmp_path)
    rec = _remember_typed(store, 'x', ['observation'], tier=MemoryTier.LONG)
    assert rec.observed_at is not None
    assert rec.observed_at == rec.created_at


def test_add_zone_unanchored_when_no_code_anchors(tmp_path: Path) -> None:
    store = _store(tmp_path)
    rec = _remember_typed(store, 'x', ['observation'], tier=MemoryTier.LONG)
    assert rec.zone == 'unanchored'


def test_add_validates_before_commit_unknown_content_type(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(RecordValidationError, match='content_type'):
        _remember_typed(store, 'x', ['trap'], tier=MemoryTier.LONG, content_type='unknown_type')


def test_add_validates_before_commit_unknown_memory_kind(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(RecordValidationError, match='memory_kind'):
        _remember_typed(store, 'x', ['trap'], tier=MemoryTier.LONG, memory_kind='invalid_kind')


def test_add_explicit_content_type_overrides_types_inference(tmp_path: Path) -> None:
    store = _store(tmp_path)
    # If caller explicitly sets content_type, that wins over types[0] inference
    rec = _remember_typed(store, 'x', ['trap'], tier=MemoryTier.LONG, content_type='constraint')
    assert rec.content_type == 'constraint'
    # action_vector + memory_kind re-derive from the EXPLICIT content_type
    assert rec.action_vector == ActionVector.REQUIRE.value  # constraint default


def test_add_explicit_action_vector_overrides_default(tmp_path: Path) -> None:
    store = _store(tmp_path)
    rec = _remember_typed(store, 'x', ['trap'], tier=MemoryTier.LONG, action_vector='require')
    assert rec.action_vector == 'require'  # explicit override stays


def test_add_code_anchors_derives_zone(tmp_path: Path) -> None:
    store = _store(tmp_path)
    anchors = [{
        'file_path_pattern': 'api/src/transactions/x.ts',
        'symbol_name': 'svc',
        'ast_node_hash': None,
    }]
    rec = _remember_typed(
        store, 'x', ['observation'],
        tier=MemoryTier.LONG, code_anchors=anchors,
    )
    assert rec.zone == 'api.transactions.x'  # derive_zone() output


def test_save_record_validates_before_commit_unknown_content_type(tmp_path: Path) -> None:
    store = _store(tmp_path)
    rec = MemoryRecord(
        id='mem_bad',
        content='x',
        tier=MemoryTier.LONG,
        types=['trap'],
        content_type='unknown_type',
    )
    with pytest.raises(RecordValidationError, match='content_type'):
        store.save_record(rec)
    assert store.list_records(include_inactive=True) == []


def test_update_many_validates_before_commit_unknown_memory_kind(tmp_path: Path) -> None:
    store = _store(tmp_path)
    rec = _remember_typed(store, 'x', ['trap'], tier=MemoryTier.LONG)
    rec.memory_kind = 'invalid_kind'
    with pytest.raises(RecordValidationError, match='memory_kind'):
        store.update_many([rec])
    assert store.get(rec.id).memory_kind == MemoryKind.SEMANTIC.value
