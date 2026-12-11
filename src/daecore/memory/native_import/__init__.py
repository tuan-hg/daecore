"""Import native Claude Code / Codex memory files into Daecore memory.

This is the cross-runtime import path. It intentionally reads only
the dedicated host memory directories:

* ``projects/<encoded-project>/memory/`` under Claude Code's configuration
  folder, and the folder ``autoMemoryDirectory`` names in its user settings
* ``memories/`` and ``memories_v2/`` under ``$CODEX_HOME`` or ``~/.codex``

It does not scan rule files, instructions, skills or arbitrary project docs.

Imports land as Daecore generated-memory records. Import mode packs each file
into token-bounded passages along its own headings, and each file's accepted
version lists them in order, but they are not embedded into the canonical
corpus SQLite index during import; recall consumes them through the
generated-memory store.

The implementation lives in this package's modules. `discovery` runs every
provider's finder in one bounded pass; `claude` and `codex` find each host's
folders, and `claude` also places them in workspaces. `store_rules` says which
files in a store are memory, and `folder_scan` reads one folder as it is now.
`consented_routes` turns the folders consent already names into sources.
`import_pass` runs one import over them, or refreshes one file; `mapping` owns
file parsing, identity matching and the write of each file with its version,
including the move of a source's mirrors to another source identity, and
`reconcile` owns mirror convergence.
Consent lives in `daecore.memory.consent`.
This initializer is the package's whole interface: code outside it, tests
included, imports only this.
"""
from __future__ import annotations

from typing import Any

from daecore.memory import consent as _consent
from daecore.memory.native_import.consented_routes import (
    consented_native_memory_routes,
    refresh_consented_native_memory_sources,
    select_consented_native_memory_sources,
)
from daecore.memory.native_import.contracts import (
    NativeImportReport,
    NativeMemoryChunk,
    NativeMemoryFile,
    NativeMemorySource,
    NativeReconciliation,
    SkippedItem,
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
from daecore.memory.native_import.mapping import (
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
    'NativeImportReport',
    'NativeMemoryChunk',
    'NativeMemoryFile',
    'NativeMemorySource',
    'NativeReconciliation',
    'SkippedItem',
    'consented_native_memory_routes',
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
