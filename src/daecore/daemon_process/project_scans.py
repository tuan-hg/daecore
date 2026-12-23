"""List every registered project's files for the hourly code reference check."""
from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import closing, suppress
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore.config import load_authority, resolve_workspace_policy
from daecore.document_extraction.level import check_daemon_sweep
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.retrieval.name_scan import (
    NameScanWalk,
    scan_with_survey,
    scan_workspace,
    unavailable_workspace,
)
from daecore.sqlite_space import clear_wal
from daecore.storage.database import DB_ERRORS
from daecore.storage.index import file_ledger, generations
from daecore.storage.index.connections import open_db
from daecore.storage.index.name_inventory import (
    name_inventory_faults,
    remove_workspace_inventory,
)
from daecore.storage.index.pointer import resolve_index_path
from daecore.storage.index.schema import schema_version_fault
from daecore.workspace.registry import load_registry


def observe_names(config, *, boot_id: str, registry=None, cancelled=None, clock=time.time, file_turns=None):
    """List each project's files under its last published discovery policy, or None when the index cannot serve.

    With ``file_turns`` the walk that lists a project also checks its files for changes.
    """
    require_operation_authority(Authority.INDEX_GENERATION, Effect.REPLACE)
    registry = load_registry() if registry is None else registry
    entries = () if registry is None else registry.workspaces
    if not generations.index_exists(config.index_path):
        # A scan needs the index; with no enabled project, such as on a fresh installation, there is
        # nothing to check either.
        return None if any(not entry.disabled for entry in entries) else ()
    opened_path = resolve_index_path(Path(config.index_path))
    authority = load_authority('ordinary')
    with closing(open_db(opened_path)) as conn:
        if schema_version_fault(conn) or name_inventory_faults(conn):
            return None
        scans = _Scans(conn, config, opened_path, authority, boot_id, cancelled, clock, file_turns)
        scans.check_cancelled()
        scans.remove_unregistered({entry.workspace_id for entry in entries})
        for entry in entries:
            scans.scan(entry)
        # The walk's own snapshot kept the log growing, to 194 MB for 264,000 paths. The scan is already stored.
        with suppress(*DB_ERRORS):
            clear_wal(conn)
    return tuple(scans.results)


@dataclass(eq=False)
class _Scans:
    """One check's listings, all written to the index generation it opened."""

    conn: Any
    config: Any
    opened_path: Path
    authority: Any
    boot_id: str
    cancelled: Callable[[], bool] | None
    clock: Callable[[], float]
    file_turns: Any
    results: list = field(default_factory=list)
    # Runs once, after the first survey.
    after_survey: Callable[[], object] = field(default_factory=lambda: cache(check_daemon_sweep))

    def check_cancelled(self) -> None:
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError('name observation cancelled')

    def remove_unregistered(self, registered: set[str]) -> None:
        for (workspace_id,) in self.conn.execute('SELECT workspace_id FROM name_scans').fetchall():
            if workspace_id not in registered:
                with self.conn:
                    remove_workspace_inventory(self.conn, workspace_id)
                self._unavailable(workspace_id, 'workspace removed')

    def scan(self, entry) -> None:
        # Before the workspace's own errors are caught: a cancelled round ends here, and leaves every
        # current scan as it was rather than recording the rest as unavailable.
        self.check_cancelled()
        policy = None
        try:
            if entry.disabled or entry.availability != 'available':
                raise OSError('workspace unavailable')
            policy = resolve_workspace_policy(self.authority, entry.workspace_id)
            applied = file_ledger.read_workspace(self.conn, entry.workspace_id)
            if applied is None or not applied.has_applied(policy.policy_hash):
                raise ValueError('published workspace policy unavailable')
        except (OSError, ValueError) as exc:
            self._unavailable(entry.workspace_id, exception_text.type_name(exc), root_identity=entry.root_identity,
                              policy_hash='' if policy is None else policy.policy_hash)
            return
        self._scan_available(entry, policy)

    def _unavailable(self, workspace_id, error, *, policy_hash='', root_identity='') -> None:
        self.results.append(unavailable_workspace(
            self.conn, workspace_id=workspace_id, policy_hash=policy_hash, root_identity=root_identity,
            boot_id=self.boot_id, error=error, clock=self.clock))

    def _scan_available(self, entry, policy) -> None:
        def current():
            return self._is_current(entry, policy)

        options = dict(
            root=Path(entry.root_path), workspace_id=entry.workspace_id,
            policy_hash=policy.policy_hash, boot_id=self.boot_id,
            declared_sources=tuple(source for source in policy.sources if source.origin == 'declared'),
            ignore_patterns=policy.ignore_patterns,
            discovery_enabled=policy.discovery.enabled,
            expected_root_identity=entry.root_identity, cancelled=self.cancelled, verify_current=current, clock=self.clock,
        )
        if self.file_turns is None:
            self.results.append(scan_workspace(self.conn, **options))
        else:
            self._scan_with_survey(entry, options, current)

    def _is_current(self, entry, policy) -> bool:
        """Whether the registry, the published index and the policy are still those this scan started from."""
        latest = load_registry()
        return (latest is not None and latest.get(entry.workspace_id) == entry
                and resolve_index_path(Path(self.config.index_path)) == self.opened_path
                and resolve_workspace_policy(load_authority('ordinary'), entry.workspace_id).policy_hash == policy.policy_hash)

    def _scan_with_survey(self, entry, options, current) -> None:
        def shared(walk):
            if not current():
                raise InterruptedError('workspace changed before its name scan')
            names, surveyed = scan_with_survey(NameScanWalk(self.conn, **options), walk)
            self.results.append(names)
            return surveyed

        result = self.file_turns.check_workspace(
            replace(self.config, repo_root=Path(entry.root_path), workspace_id=entry.workspace_id),
            trigger='names', survey_with=shared)
        if not result.kind.compared:
            raise InterruptedError('the serving generation is unavailable for the name scan')
        self.after_survey()


__all__ = ['observe_names']
