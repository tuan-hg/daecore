"""Shared canonical-home fixtures for the checkpoint restore drills.

The autouse host fixture is imported by name into each consuming module so
it applies there; a conftest would apply it to the whole package, silently
redirecting DAECORE_HOME for the engine and retention suites too.
"""
from __future__ import annotations

import json
import shutil
from contextlib import contextmanager
from pathlib import Path

import pytest

MASTER_KEY = b"r" * 32


def _publish_index_bytes(base, payload: bytes, generation: int) -> Path:
    """Stand in for a built index: ``payload`` as one generation its pointer names."""
    from daecore.storage.index.pointer import generation_path, pointer_path

    base = Path(base)
    target = generation_path(base, generation)
    target.write_bytes(payload)
    pointer_path(base).write_text(json.dumps({
        'schema': 1, 'generation': generation, 'filename': target.name, 'created_at': 1,
    }), encoding='utf-8')
    return base


@pytest.fixture(autouse=True)
def _offline_restore_host(tmp_path, monkeypatch, offline_restore_transport):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "destination"))


def _project_with(monkeypatch, tmp_path, rebuild=None, *, workspaces: bool = True):
    """Give restore its projection owners: the workspace registry and the public index rebuild.

    ``rebuild(config)`` stands in for the build and returns its chunk count; it
    is asked for a cold build that leaves workspace availability alone. Without
    registered workspaces the restore calls the memory-only builder.
    """
    from daecore.workspace.registry import Registry, WorkspaceEntry

    root = tmp_path / "workspace"
    root.mkdir(exist_ok=True)
    registry = Registry(workspaces=(
        WorkspaceEntry(workspace_id="ws-restore", display_name="restore", root_path=str(root)),
    ) if workspaces else ())
    from tests._authority_fixtures import docs_source_stanza, write_stanzas

    write_stanzas({'ws-restore': docs_source_stanza('ws-restore')} if workspaces else {})
    monkeypatch.setattr("daecore.workspace.registry.load_registry", lambda: registry)

    if not workspaces:
        def rebuild_restored_memories(config, observed, *, restore, documents_sealed):
            assert observed is registry and restore
            documents_sealed(None)
            return {"chunk_count": rebuild(config) if rebuild is not None else 0}

        monkeypatch.setattr("daecore.retrieval.rebuild.rebuild_restored_memories", rebuild_restored_memories)
        return

    def rebuild_index(config, observed, *, cold, persist_workspace_availability, restore, documents_sealed):
        assert observed is registry
        assert cold is True and persist_workspace_availability is False and restore
        assert not any(root.iterdir())
        documents_sealed(None)
        return {"chunk_count": rebuild(config) if rebuild is not None else 0}

    monkeypatch.setattr("daecore.retrieval.rebuild.rebuild_index", rebuild_index)


def _config(home):
    from daecore.config import Config
    from daecore.storage.index.model_policy import DEFAULT_EMBED_MODEL, DEFAULT_RERANKER_MODEL

    return Config(
        config_path=None,
        repo_root=home / "workspace",
        memory_root=home / "memory",
        index_path=home / "index.db",
        embedder_model=DEFAULT_EMBED_MODEL,
        reranker_model=DEFAULT_RERANKER_MODEL,
        sources=(),
    )


def _share_home_identity(source_home, destination_home) -> None:
    """Model two states of the same installation in separate test directories."""
    source = source_home / '.keystore' / 'home-id.json'
    target = destination_home / '.keystore' / 'home-id.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _restore(engine, config, checkpoint):
    plan = engine.plan_explicit_restore(checkpoint)
    return engine.restore_explicit(config, plan)


@contextmanager
def _canonical_mutation():
    """Seed fixtures under the ordinary canonical-store writer capability."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
        initiator=Initiator.INTERNAL,
    ):
        yield


def seeded_reference(content: str) -> str:
    """The exact production identity for one fixture body."""

    from daecore.memory.records.contracts import memory_id

    return memory_id(content)


def _record(record_id: str, content: str):
    from datetime import UTC, datetime

    from daecore.memory.records.coordinates import Origin
    from daecore.memory.records.schema import MemoryRecord

    now = datetime(2026, 8, 14, tzinfo=UTC)
    return MemoryRecord(
        id=record_id,
        content=content,
        origin=Origin.AUTHORED,
        origin_subtype="test",
        workspace_id="default",
        created_at=now,
        updated_at=now,
    )


def _seed_project(home, record_id: str, content: str) -> None:
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.security.key_material import derive_project_key
    from tests._helpers.records import make_created_event

    database = CanonicalDatabase(
        home / "projects" / "default",
        derive_project_key(MASTER_KEY, "default"),
    )
    try:
        record = _record(seeded_reference(content), content)
        database.commit_remember(
            record, make_created_event(record.id, at=record.created_at),
        )
    finally:
        database.close()


def _read_project(home):
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.security.key_material import derive_project_key

    database = CanonicalDatabase(
        home / "projects" / "default",
        derive_project_key(MASTER_KEY, "default"),
        mode="recovery-ro",
    )
    try:
        return database.read_records()
    finally:
        database.close()


def _seed_governed_state(home) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.storage.meta_store import open_meta_store

    store = open_meta_store(home, MASTER_KEY)
    try:
        store.assurance_ledger().append(
            AssuranceEventType.DECISION_COMMITTED,
            {"decision_kind": "restore_fixture", "outcome": "accepted"},
            correlation_id="checkpoint-restore-test",
        )
    finally:
        store.close()
