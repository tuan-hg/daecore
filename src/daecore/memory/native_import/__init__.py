"""Public interface for importing consented Claude Code and Codex memory files."""
from __future__ import annotations

from typing import Any

from daecore.memory import consent as _consent
from daecore.memory.native_import.consented_routes import (
    consented_native_memory_routes,
    consented_watch_routes,
    refresh_consented_native_memory_sources,
    select_consented_native_memory_sources,
)
from daecore.memory.native_import.contracts import (
    ClearedBy,
    ImportProblem,
    NativeImportReport,
    NativeMemoryChunk,
    NativeMemoryFile,
    NativeMemorySource,
    NativeReconciliation,
)
from daecore.memory.native_import.discovery import discover_native_memory_sources
from daecore.memory.native_import.folder_scan import (
    is_importable_native_memory_file,
    refresh_native_memory_source,
)
from daecore.memory.native_import.import_pass import (
    import_native_memory_sources,
    native_file_event,
)
from daecore.memory.native_import.stored_sources import (
    move_native_source,
    native_paths_outside,
    native_source_identities,
)
from daecore.memory.store import MemoryStore, StoreNotProvisionedError


def native_mirror_record_ids(
    config: Any,
    consent_key: str,
) -> tuple[str, ...]:
    """Return exact record ids for one native consent unit, held rows included."""

    try:
        store = MemoryStore(config, create=False)
    except StoreNotProvisionedError:
        return ()
    try:
        return store.database.read_native_mirror_record_ids(consent_key)
    finally:
        store.close()


def remove_native_mirror(
    config: Any,
    consent_key: str,
    record_ids: tuple[str, ...],
) -> int:
    """Delete exactly the operator-reviewed family set after consent is revoked.

    The caller owns consent revocation. This function deletes only the exact
    mirror population approved by the caller.
    """

    consent = _consent.consent_state().get(consent_key)
    if consent is None:
        if record_ids:
            raise ValueError(
                'native import consent changed after removal planning; re-run the plan'
            )
        return 0
    if (
        consent.get('enabled') is True
        or consent.get('lifecycle') not in {'disconnecting', 'disconnected'}
    ):
        raise ValueError(
            'native import consent must be revoked before mirror cleanup'
        )
    try:
        store = MemoryStore(config, create=False)
    except StoreNotProvisionedError:
        if record_ids:
            raise ValueError(
                'native mirror store changed after removal planning; re-run the plan'
            ) from None
        return 0
    try:
        with store._locked():
            return store.database.commit_native_mirror_removal(
                consent_key,
                set(record_ids),
                consent['source_id'],
            )
    finally:
        store.close()


__all__ = [
    'ClearedBy',
    'ImportProblem',
    'NativeImportReport',
    'NativeMemoryChunk',
    'NativeMemoryFile',
    'NativeMemorySource',
    'NativeReconciliation',
    'consented_native_memory_routes',
    'consented_watch_routes',
    'discover_native_memory_sources',
    'import_native_memory_sources',
    'is_importable_native_memory_file',
    'move_native_source',
    'native_file_event',
    'native_mirror_record_ids',
    'native_paths_outside',
    'native_source_identities',
    'remove_native_mirror',
    'refresh_consented_native_memory_sources',
    'refresh_native_memory_source',
    'select_consented_native_memory_sources',
]
