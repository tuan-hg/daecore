"""Mark one edited file for its turn, or ask for a sweep when the edit alone cannot say what it needs."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from daecore import file_probe
from daecore.eligibility.declared import anchor_key, own_spelling, selected_by
from daecore.eligibility.discovery import DiscoveredFile, consider_discovered
from daecore.eligibility.file_evidence import file_exclusion
from daecore.filesystem_walk import logical_relative_path, renamed_by_case
from daecore.ignore_policy import WorkspaceIgnore
from daecore.retrieval.build import ledger_rows
from daecore.retrieval.file_owners import awaits_membership, root_available
from daecore.retrieval.sweep import commit, owe_sweep, record_sweep_owed
from daecore.storage.index import file_ledger
from daecore.storage.index.file_ledger import LedgerFile, LedgerWorkspace

# How many files of a new file's folder show whether a declaration reaches that folder through a link.
_NEIGHBORS = 64


def mark_observed(conn, config, key: str, policy, now: datetime) -> str | None:
    """Mark one edit. A renamed key, or a new one whose source its path alone cannot tell, owes a survey."""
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
        return self._enroll(workspace) if row is None else self._reread(row)

    def _survey(self, reason: str) -> str:
        owe_sweep(self._conn, self._scope, reason, self._now)
        return 'survey'

    def _wait_for_policy(self, row: LedgerFile | None) -> None:
        if row is not None and row.pending not in {'held', 'confirm'}:
            file_ledger.mark(self._conn, self._scope, {self._key: 'read'}, ledger_rows.ledger_time(self._now))
        record_sweep_owed(self._conn, self._scope, 'workspace policy changed', self._now)

    def _enroll(self, workspace: LedgerWorkspace) -> str | None:
        """Give a path the ledger does not hold a row when a source takes it, as a survey would."""
        try:
            info = file_probe.path_stat(self._root / self._key)
        except OSError:
            return self._survey('file could not be examined')
        if info is None:
            return 'ignored'  # It is gone again, and no row holds it.
        claims = self._claims(workspace)
        if claims is None:
            return self._survey('new path that a declaration may reach another way')
        if not claims:
            return self._discover()
        if file_exclusion(info):
            return 'ignored'
        (name, spelling), *_ = claims
        return self._add(LedgerFile(self._scope, self._key, 'declared', name, selected_as=spelling,
                                    selectors=json.dumps([claim[0] for claim in claims], separators=(',', ':'))))

    def _claims(self, workspace: LedgerWorkspace) -> list[tuple[str, str]] | None:
        """The declarations that take this path by its own place below them, in their order, each with its spelling.

        None when only a survey can tell: the last one did not list a declared folder around the path, a declaration
        names the file itself, or one may reach it through a link.
        """
        sources = self._policy.sources
        try:
            anchors = {source.name: anchor_key(source.path, self._root) for source in sources}
            own = {name: own_spelling(anchor, self._key) for name, anchor in anchors.items()}
            if self._reached_by_link(anchors):
                return None
        except (OSError, ValueError):
            return None
        around = [source for source in sources if own[source.name] is not None]
        if any(not source.files or workspace.anchors.get(source.name) != [source.path, 'folder'] for source in around):
            return None
        return [(source.name, own[source.name]) for source in around if selected_by(
            source.path, source.files, self._root, own[source.name], self._root / self._key)]

    def _reached_by_link(self, anchors: dict[str, str]) -> bool:
        """Whether a declaration took a file near this path by another spelling than the file's own place gives it."""
        near = file_ledger.declared_neighbors(
            self._conn, self._scope, self._key.rpartition('/')[0], limit=_NEIGHBORS) if anchors else ()
        return any((own := own_spelling(anchors[name], path)) is None or own != spelling
                   for path, name, spelling in near if name in anchors)

    def _discover(self) -> str | None:
        """Give the path a row when discovery takes it."""
        if not self._policy.discovery.enabled:
            return 'ignored'
        decision = consider_discovered(
            self._root, self._root / self._key, ignore_rules=WorkspaceIgnore(self._root, self._policy.ignore_patterns))
        if not isinstance(decision, DiscoveredFile):
            return 'ignored' if decision.examined else self._survey('file could not be examined')
        return self._add(LedgerFile(self._scope, self._key, 'discovered'))

    def _add(self, row: LedgerFile) -> None:
        queued = replace(row, queued_at=ledger_rows.ledger_time(self._now), pending='read')
        commit(self._conn, lambda: file_ledger.add_files(self._conn, [queued]))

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
