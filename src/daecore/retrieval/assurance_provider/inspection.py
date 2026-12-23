"""What an inspection of the served search index finds, and the bounded inspection the monitor repeats."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from typing import Any

from daecore import file_probe

# The invariants that tell whether the parts of one generation match each other.
_CONSISTENCY = (
    'config_hash_faults', 'fts_faults', 'payload_faults', 'authority_hash_faults', 'workspace_ledger_faults',
    'functional_probe_faults', 'publication_faults', 'source_coverage_faults',
)


@dataclass(frozen=True, slots=True)
class RetrievalInspection:
    present: bool
    generation: int | None = None
    chunk_count: int | None = None
    source_count: int | None = None
    ledger_workspaces: int | None = None
    # A fault count is None when this inspection did not look for it.
    config_hash_faults: int = 0
    fts_faults: int | None = None
    payload_faults: int | None = None
    authority_hash_faults: int = 0
    workspace_ledger_faults: int | None = None
    functional_probe_faults: int | None = None
    publication_faults: int | None = None
    source_coverage_faults: int | None = None
    functional_probes: int | None = None
    # The generation cannot serve both search lanes under the installed models,
    # so the daemon refuses every content call until it is rebuilt.
    index_faults: int = 0

    def _consistency(self) -> dict[str, int]:
        return {name: value for name in _CONSISTENCY if (value := getattr(self, name)) is not None}

    @property
    def consistency_faults(self) -> int:
        """One total derived from the named generation invariants."""
        return sum(self._consistency().values())

    def counts(self) -> dict[str, int]:
        """The health facts. The generation is one, because freshness reads it to notice a replaced index."""
        counts = {'consistency_faults': self.consistency_faults}
        if self.index_faults:
            counts['index_faults'] = self.index_faults
        if self.functional_probes == 1:
            counts['keyword_probe_skipped'] = 1
        counts |= self._consistency()
        if self.generation is not None:
            counts['generation'] = self.generation
        return counts

    def measures(self) -> dict[str, int]:
        """Totals that only grow with the corpus, so they are no health facts."""
        totals = {'chunks': self.chunk_count, 'ledger_workspaces': self.ledger_workspaces, 'sources': self.source_count}
        return {name: value for name, value in totals.items() if value is not None}


def inspect_retrieval_generation(config: Any, master_key: bytes) -> RetrievalInspection:
    """Validate one stable served generation without query-side telemetry."""
    return inspect_served(config, master_key, _look_quickly)


def inspect_served(config: Any, master_key: bytes, look: Callable[..., RetrievalInspection]) -> RetrievalInspection:
    """Open the served index read-only and let ``look`` inspect it, or say that there is none or that it cannot open."""
    from daecore.security.key_material import derive_index_key
    from daecore.storage.index import connections, errors
    from daecore.storage.index.generations import capture_generation_snapshot

    snapshot = capture_generation_snapshot(config.index_path)
    if not file_probe.path_is_file(snapshot.path):
        return RetrievalInspection(present=False)
    try:
        connection = connections.open_db_readonly(
            snapshot.path, encryption_key=derive_index_key(bytes(master_key)), allow_wal=True)
    except errors.SchemaMismatchError:
        # Shared payload ownership is necessary even before body inspection.
        # Report the failed component instead of aborting Doctor's other checks;
        # serving refuses the same generation as an index fault.
        return RetrievalInspection(present=True, generation=snapshot.generation, payload_faults=1, index_faults=1)
    with closing(connection):
        return look(config, snapshot.generation, connection)


def _look_quickly(config: Any, generation: int | None, connection: Any) -> RetrievalInspection:
    from daecore.retrieval.searcher import index_fault

    if index_fault(connection, config.embedder_model) is not None:
        return RetrievalInspection(present=True, generation=generation, index_faults=1)
    return RetrievalInspection(present=True, generation=generation, **settings_faults(config, connection))


def settings_faults(config: Any, connection: Any) -> dict[str, int]:
    """Whether the index was built under the settings in force now."""
    from daecore.config import AUTHORITY_GEOMETRY_HASH_META

    expected = config.registry_signature if bool(getattr(config, "is_global", False)) else config.index_signature()
    faults = {'config_hash_faults': int(_read_meta(connection, "config_hash") != expected), 'authority_hash_faults': 0}
    if authority := getattr(config, "authority_geometry_hash", None):
        faults['authority_hash_faults'] = int(_read_meta(connection, AUTHORITY_GEOMETRY_HASH_META) != authority)
    return faults


def _read_meta(connection: Any, key: str) -> str | None:
    row = connection.execute("SELECT value FROM daecore_meta WHERE key=?", (key,)).fetchone()
    return None if row is None else str(row[0])


__all__ = ['RetrievalInspection', 'inspect_retrieval_generation', 'inspect_served', 'settings_faults']
