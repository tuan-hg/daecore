"""Passive citation upkeep alongside, and outside, Doctor's sealed proofs."""
from __future__ import annotations

import logging
from contextlib import closing
from pathlib import Path


def inspect_citation_upkeep(home: Path, index_path: Path, master_key: bytes | None):
    """Read support snapshots without making upkeep an operational health gate."""
    if master_key is None:
        return None
    from daecore.memory.canonical.backend import SqlcipherBackend
    from daecore.memory.canonical.erasure_ledger import erasure_admission
    from daecore.memory.citation_upkeep import citation_backlog
    from daecore.memory.consent import consent_state
    from daecore.memory.policy import consented_source_ids
    from daecore.security.key_material import derive_memory_key
    from daecore.storage.index import connections
    from daecore.workspace.registry import load_registry_cached

    try:
        consent, registry = consent_state(), load_registry_cached()
        scopes = (*consented_source_ids(consent),
                  *(entry.workspace_id for entry in registry.workspaces if not entry.disabled))
        roots = {entry.workspace_id: entry.root_path for entry in registry.workspaces if entry.root_path}
        with closing(SqlcipherBackend(home / 'projects' / 'default',
                                      derive_memory_key(master_key), mode='recovery-ro')) as store:
            with store.query_snapshot() as reader:
                floor = reader.erasure_generation_floor()

                def check_erasure():
                    snapshot = erasure_admission(home, generation_floor=floor, master_key=master_key)
                    if snapshot.generation != floor:
                        raise RuntimeError('citation upkeep awaits canonical erasure convergence')

                check_erasure()
                with closing(connections.open_db_readonly(index_path, allow_wal=True, metadata_only=True)) as index:
                    index.execute('BEGIN')
                    try:
                        report = citation_backlog(reader._connection(), index, scopes=scopes,
                                                  roots=roots, consent=consent)
                        check_erasure()
                        return report
                    finally:
                        index.rollback()
    except Exception:  # noqa: BLE001 - a passive report never changes a sealed proof's outcome
        logging.getLogger(__name__).warning('citation upkeep could not be read', exc_info=True)
        return None
