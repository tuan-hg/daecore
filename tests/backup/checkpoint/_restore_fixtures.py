"""Shared canonical-home fixtures for the checkpoint restore drills.

The autouse host fixture is imported by name into each consuming module so
it applies there; a conftest would apply it to the whole package, silently
redirecting DAECORE_HOME for the engine and retention suites too.
"""
from __future__ import annotations

import shutil
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

MASTER_KEY = b"r" * 32


@pytest.fixture(autouse=True)
def _offline_restore_host(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "destination"))
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(
        mcp_launcher,
        "daemon_endpoint_alive",
        lambda *_args, **_kwargs: False,
    )


def _config(home):
    return SimpleNamespace(
        repo_root=home / "workspace",
        memory_root=home / "memory",
        index_path=home / "index.db",
    )


def _share_home_identity(source_home, destination_home) -> None:
    """Model two states of the same installation in separate test directories."""
    source = source_home / '.keystore' / 'home-id.json'
    target = destination_home / '.keystore' / 'home-id.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _restore(engine, config, checkpoint):
    plan = engine.plan_explicit_restore(config, checkpoint)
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

    from daecore.memory.schema import memory_id

    return memory_id(content)


def _record(record_id: str, content: str):
    from datetime import UTC, datetime

    from daecore.memory.coordinates import Origin
    from daecore.memory.schema import MemoryRecord, TierMode

    now = datetime(2026, 8, 14, tzinfo=UTC)
    return MemoryRecord(
        id=record_id,
        content=content,
        tier_mode=TierMode.PINNED_LONG,
        origin=Origin.AUTHORED,
        origin_subtype="test",
        content_types=["observation"],
        facet_posteriors={"observation": 1.0},
        classifier_version="checkpoint-restore-test",
        tau_version="checkpoint-restore-test",
        workspace_id="default",
        created_at=now,
        updated_at=now,
        observed_at=now,
        zone="unanchored",
    )


def _seed_project(home, record_id: str, content: str) -> None:
    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security.key_material import derive_project_key
    from tests._helpers.records import make_created_event

    backend = SqlcipherBackend(
        home / "projects" / "default",
        derive_project_key(MASTER_KEY, "default"),
    )
    try:
        record = _record(seeded_reference(content), content)
        backend.commit_remember(
            record, make_created_event(record.id, at=record.created_at),
        )
    finally:
        backend.close()


def _read_project(home):
    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security.key_material import derive_project_key

    backend = SqlcipherBackend(
        home / "projects" / "default",
        derive_project_key(MASTER_KEY, "default"),
        mode="recovery-ro",
    )
    try:
        return backend.read_records()
    finally:
        backend.close()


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
