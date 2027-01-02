"""What an inspection of the served search index finds, and the bounded inspection the monitor repeats."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import file_probe

# The invariants that tell whether the parts of one generation match each other.
_CONSISTENCY = (
    'fts_faults', 'payload_faults', 'authority_hash_faults', 'workspace_ledger_faults', 'functional_probe_faults',
    'publication_faults', 'source_coverage_faults',
)


@dataclass(frozen=True, slots=True)
class RetrievalInspection:
    present: bool
    generation: int | None = None
    chunk_count: int | None = None
    source_count: int | None = None
    ledger_workspaces: int | None = None
    # A fault count is None when this inspection did not look for it.
    fts_faults: int | None = None
    payload_faults: int | None = None
    authority_hash_faults: int = 0
    workspace_ledger_faults: int | None = None
    functional_probe_faults: int | None = None
    publication_faults: int | None = None
    source_coverage_faults: int | None = None
    functional_probes: int | None = None
    # Workspaces still to follow the current rules, None when the rules cannot be read. The service or a sync applies
    # them in place, so this is work to come, not a fault of the generation.
    workspaces_owing_rules: int | None = 0
    # The command that clears each workspace the index holds and the workspace list no longer names.
    leftovers: tuple[str, ...] = ()
    # The generation cannot serve both search lanes under the installed models,
    # so the daemon refuses every content call until it is rebuilt.
    index_faults: int = 0
    # Why this version cannot tell which generation is served, naming the file that would say.
    unknown_format: str | None = None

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
        if self.workspaces_owing_rules:
            counts['workspaces_owing_rules'] = self.workspaces_owing_rules
        if self.leftovers:
            counts['leftover_workspaces'] = len(self.leftovers)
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


# The index this process last looked at, with what it has compared of it.
_checked: tuple[tuple, Any] | None = None


def _checked_coverage(snapshot: Any) -> Any:
    """The record of the served index; another file or generation starts a new one."""
    global _checked
    from daecore.storage.index.coverage_checks import CheckedCoverage

    served = (snapshot.path, snapshot.token, snapshot.path.stat().st_ino)
    if _checked is None or _checked[0] != served:
        _checked = served, CheckedCoverage()
    return _checked[1]


def inspect_served(config: Any, master_key: bytes, look: Callable[..., RetrievalInspection]) -> RetrievalInspection:
    """Open the served index read-only and let ``look`` inspect it, or say that there is none or why it cannot be read."""
    from daecore.retrieval.damaged_index import blames_the_file
    from daecore.sqlite_identity import DatabaseIntegrityError
    from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable
    from daecore.storage.index.pointer import (
        GenerationActivationError,
        GenerationSchemaError,
        capture_generation_snapshot,
    )

    try:
        snapshot = capture_generation_snapshot(config.index_path)
    except GenerationActivationError:
        return RetrievalInspection(present=True, index_faults=1)
    except GenerationSchemaError as exc:
        return RetrievalInspection(present=True, unknown_format=str(exc))
    if not file_probe.path_is_file(snapshot.path):
        return RetrievalInspection(present=False)
    try:
        return _look_inside(config, master_key, snapshot, look)
    except (DatabaseIntegrityError, EncryptedDbUnavailable, *DB_ERRORS) as exc:
        if not blames_the_file(config, exc):
            raise
        return RetrievalInspection(present=True, generation=snapshot.generation, index_faults=1)


def _look_inside(config: Any, master_key: bytes, snapshot: Any, look: Callable[..., RetrievalInspection]):
    from daecore.security.key_material import derive_index_key
    from daecore.storage.index import connections, errors

    try:
        connection = connections.open_db_readonly(
            snapshot.path, encryption_key=derive_index_key(bytes(master_key)), allow_wal=True)
    except errors.SchemaMismatchError:
        # Shared payload ownership is necessary even before body inspection.
        # Report the failed component instead of aborting Doctor's other checks;
        # serving refuses the same generation as an index fault.
        return RetrievalInspection(present=True, generation=snapshot.generation, payload_faults=1, index_faults=1)
    with closing(connection):
        return look(config, snapshot, connection)


def capture_served(index_path: Path) -> tuple[Any | None, dict[str, object]]:
    """The served generation, or None, and the identity of what selects it, so that Doctor can plan either way."""
    from daecore.assurance.campaign import path_identity
    from daecore.storage.index.pointer import (
        GenerationActivationError,
        GenerationSchemaError,
        capture_generation_snapshot,
        generation_activation_marker,
        pointer_path,
    )

    try:
        snapshot = capture_generation_snapshot(index_path)
    except (GenerationActivationError, GenerationSchemaError):
        return None, {'pointer': path_identity(pointer_path(index_path)),
                      'activation': path_identity(generation_activation_marker(index_path))}
    return snapshot, {'generation': snapshot.generation, 'token': list(snapshot.token)}


def _look_quickly(config: Any, snapshot: Any, connection: Any) -> RetrievalInspection:
    from daecore.retrieval.searcher import index_fault
    from daecore.retrieval.workspace_withdrawal import leftover_removals
    from daecore.sqlite_identity import read_snapshot

    with read_snapshot(connection):
        if index_fault(connection, config.embedder_model) is not None or _checked_coverage(snapshot).is_incomplete(connection):
            return RetrievalInspection(present=True, generation=snapshot.generation, index_faults=1)
        return RetrievalInspection(
            present=True, generation=snapshot.generation, leftovers=leftover_removals(config, connection, named=False),
            **settings_faults(config, connection))


def settings_faults(config: Any, connection: Any) -> dict[str, int | None]:
    """Whether the index follows the settings in force now.

    Each workspace's own record answers for its rules. The index's `config_hash` cannot: only a build writes it, while
    the service applies changed rules in place.
    """
    from daecore.config import AUTHORITY_GEOMETRY_HASH_META, workspaces_owing_rules

    try:
        owing = len(workspaces_owing_rules(connection))
    except (OSError, ValueError):
        owing = None  # A damaged settings file or workspace list is the finding of the checks that read those files.
    faults = {'authority_hash_faults': 0, 'workspaces_owing_rules': owing}
    if authority := getattr(config, "authority_geometry_hash", None):
        faults['authority_hash_faults'] = int(_read_meta(connection, AUTHORITY_GEOMETRY_HASH_META) != authority)
    return faults


def _read_meta(connection: Any, key: str) -> str | None:
    row = connection.execute("SELECT value FROM daecore_meta WHERE key=?", (key,)).fetchone()
    return None if row is None else str(row[0])


__all__ = [
    'RetrievalInspection', 'capture_served', 'inspect_retrieval_generation', 'inspect_served', 'settings_faults',
]
