"""Mark one edited file for its turn, or ask for a sweep when the edit alone cannot say what it needs."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from daecore import file_probe
from daecore.eligibility.discovery import DiscoveredFile, consider_discovered
from daecore.filesystem_walk import logical_relative_path, renamed_by_case
from daecore.ignore_policy import WorkspaceIgnore
from daecore.retrieval.build import ledger_rows
from daecore.retrieval.file_owners import awaits_membership, root_available
from daecore.retrieval.sweep import commit, owe_sweep, record_sweep_owed
from daecore.storage.index import file_ledger
from daecore.storage.index.file_ledger import LedgerFile


def mark_observed(conn, config, key: str, policy, now: datetime) -> str | None:
    """Mark one edit. A renamed key or a new key that needs declared selection owes a survey."""
    return _ReportedEdit(conn, config, key, policy, now).mark()


class _ReportedEdit:
    """An edit the watcher reported under ``key``, and what the ledger needs to learn of it."""

    def __init__(self, conn, config, key: str, policy, now: datetime):
        self._conn, self._root, self._scope = conn, Path(config.repo_root), config.workspace_id
        self._key, self._policy, self._now = key, policy, now

    def mark(self) -> str | None:
        """Mark the file for its turn and return None, or say why it gets none yet."""
        conn, root, scope, key = self._conn, self._root, self._scope, self._key
        if not root_available(root):
            return 'deferred'
        path = root / key
        try:
            reported = logical_relative_path(path, root)
            if reported.casefold() != key.casefold():
                return 'ignored'
        except (ValueError, OSError):
            return 'ignored'
        workspace = file_ledger.read_workspace(conn, scope)
        row = file_ledger.read_file(conn, scope, key)
        if workspace and awaits_membership(key, row, workspace):
            return self._survey('folder needs a new listing')
        if workspace is None or not workspace.has_applied(self._policy.policy_hash):
            commit(conn, lambda: self._wait_for_policy(row))
            return 'policy'
        try:
            moved = renamed_by_case(path, root, reported=reported, deletion_hint=row is not None)
        except OSError:
            return self._survey('file could not be examined')
        if moved:
            # The hint named an old key. Survey both spellings before giving either a turn.
            return self._survey('file renamed by case')
        return self._enroll() if row is None else self._reread(row)

    def _survey(self, reason: str) -> str:
        owe_sweep(self._conn, self._scope, reason, self._now)
        return 'survey'

    def _wait_for_policy(self, row: LedgerFile | None) -> None:
        if row is not None and row.pending not in {'held', 'confirm'}:
            file_ledger.mark(self._conn, self._scope, {self._key: 'read'}, ledger_rows.ledger_time(self._now))
        record_sweep_owed(self._conn, self._scope, 'workspace policy changed', self._now)

    def _enroll(self) -> str | None:
        """Give a path the ledger does not hold a row when discovery takes it."""
        # A declaration can reach this key through a different spelling. Only expansion can choose its owner.
        if self._policy.sources:
            return self._survey('new path under workspace declarations')
        if not self._policy.discovery.enabled:
            return 'ignored'
        decision = consider_discovered(
            self._root, self._root / self._key, ignore_rules=WorkspaceIgnore(self._root, self._policy.ignore_patterns))
        if not isinstance(decision, DiscoveredFile):
            return 'ignored' if decision.examined else self._survey('file could not be examined')
        row = LedgerFile(self._scope, self._key, 'discovered', queued_at=ledger_rows.ledger_time(self._now),
                         pending='read')
        commit(self._conn, lambda: file_ledger.add_files(self._conn, [row]))
        return None

    def _reread(self, row: LedgerFile) -> str | None:
        """Mark a known file, and wake one whose failed read was waiting if it changed since that attempt."""
        if row.pending in {'held', 'confirm'}:
            return self._survey('held file changed')
        conn, at = self._conn, ledger_rows.ledger_time(self._now)

        def mark():
            file_ledger.mark(conn, self._scope, {self._key: 'read'}, at)
            if row.next_attempt_at is not None:
                info = file_probe.path_stat(self._root / self._key)
                if info is None or (info.st_mtime_ns, info.st_size) != (row.observed_mtime_ns, row.observed_size):
                    file_ledger.wake(conn, self._scope, [self._key], at)

        commit(conn, mark)
        return None


__all__ = ['mark_observed']
