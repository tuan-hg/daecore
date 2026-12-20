"""Reconcile permanent erasures and restore the derived index."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import file_probe

from .contracts import (
    CheckpointError,
    RestorePlan,
)


def _enforce_erasure_authority(
    config: Any,
    home: Path,
    master_key: bytes | None,
    *,
    generation_floor: int,
    texts,
) -> int:
    """Use the exact document sources selected for this restore to enforce permanent decisions."""
    from contextlib import nullcontext

    from daecore.memory.canonical.erasure_ledger import ErasureAuthority, erasure_admission
    from daecore.memory.correction_dependencies import source_view
    from daecore.memory.exclusion_recovery import converge_exclusions
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.security.key_material import derive_memory_key

    if master_key is None:
        return 0
    try:
        store = MemoryStore(
            config, encryption_key=derive_memory_key(master_key), create=generation_floor > 0
        )
    except StoreNotProvisionedError:
        return 0
    try:
        snapshot = erasure_admission(
            home,
            generation_floor=max(generation_floor, store.database.erasure_generation_floor()),
            master_key=master_key,
        )
        if snapshot.generation == 0:
            return 0
        proof = (
            source_view(texts)
            if texts is not None
            else nullcontext((lambda _identity: set(), None))
        )
        with (
            proof as (references, deadline),
            ErasureAuthority.open(home, master_key=master_key) as authority,
        ):
            counts = converge_exclusions(
                store,
                snapshot.exclusions,
                source_references=references,
                deadline=deadline,
                admit=authority.import_exclusions,
            )
            authority.complete_pending_cancellations()
        return counts.records_deleted
    finally:
        store.close()


def _prepare_restored_memory(config: Any, master_key: bytes | None) -> None:
    """Rotate edit handles and discard derived labels before publishing restored records."""
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.security.key_material import derive_memory_key
    from daecore.workspace.project_membership import local_descriptor
    from daecore.workspace.registry import load_registry

    if master_key is None:
        return
    registry = load_registry()
    entries = registry.workspaces if registry is not None else ()
    try:
        store = MemoryStore(
            config, encryption_key=derive_memory_key(master_key), create=bool(entries)
        )
    except StoreNotProvisionedError:
        return
    try:
        missing_entries = entries
        if entries and file_probe.path_exists(store.database.store_path):
            existing = store.database.project_view(registry).descriptors
            missing_entries = [entry for entry in entries if entry.workspace_id not in existing]
        # Only a fresh observation can distinguish a network remote from a local Git path.
        missing = [local_descriptor(entry) for entry in missing_entries]
        store.database.rotate_publication_epoch(
            registered_projects=tuple(e.workspace_id for e in entries), missing_descriptors=missing
        )
        store.purge_facet_labels()
    finally:
        store.close()


@dataclass(frozen=True)
class _IndexWork:
    registry: Any
    documents: bool
    required: bool


def _index_inputs(config, record_count: int) -> _IndexWork:
    from daecore.retrieval.rebuild import derived_index_artifacts_exist
    from daecore.workspace.registry import load_registry

    required = record_count > 0 or derived_index_artifacts_exist(config)
    try:
        registry = load_registry()
    except ValueError as exc:
        raise CheckpointError(f'could not read workspaces for restore: {exc}') from exc
    documents = registry is not None and bool(registry.enabled_workspaces())
    return _IndexWork(registry, documents, required or documents)


def index_rebuild_required(config, record_count: int) -> bool:
    """Preview only. Restore reads the current inputs again under its fence."""
    return _index_inputs(config, record_count).required


def _rebuild_derived_index(
    config, *, record_count: int, restore: str, documents_sealed
) -> int | None:
    from daecore.retrieval.rebuild import rebuild_index, rebuild_restored_memories
    from daecore.storage.index.generations import manual_build_priority

    work = _index_inputs(config, record_count)
    if not work.required:
        documents_sealed(None)
        return None
    with manual_build_priority("checkpoint restore"):
        if not work.documents:
            result = rebuild_restored_memories(
                config, work.registry, restore=restore, documents_sealed=documents_sealed
            )
        else:
            result = rebuild_index(
                config,
                work.registry,
                cold=True,
                persist_workspace_availability=False,
                restore=restore,
                documents_sealed=documents_sealed,
            )
    incomplete = result.get("publication_incomplete")
    if incomplete:
        raise CheckpointError(f"restored index publication did not complete: {incomplete}")
    return int(result.get("chunk_count", 0) or 0)


def restore_index(
    config, plan: RestorePlan, journal_id: str, record_count: int
) -> tuple[int | None, int]:
    from daecore.testing.crashpoints import crashpoint

    erasure_refused_count = 0

    def prove_documents(connection):
        from contextlib import nullcontext

        from daecore.retrieval.build.source_selection import sealed_document_texts

        nonlocal erasure_refused_count
        documents = (
            closing(sealed_document_texts(connection)) if connection is not None else nullcontext()
        )
        with documents as texts:
            erasure_refused_count = _enforce_erasure_authority(
                config,
                plan.destination_home,
                plan.master_key,
                generation_floor=plan.erasure_generation,
                texts=texts,
            )
        crashpoint('restore-converged-pre-index')
        _prepare_restored_memory(config, plan.master_key)

    chunks = _rebuild_derived_index(
        config,
        record_count=record_count,
        restore=journal_id,
        documents_sealed=prove_documents,
    )
    return chunks, erasure_refused_count
