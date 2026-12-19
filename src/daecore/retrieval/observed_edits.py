"""Mark one edited file for its turn, or ask for a sweep when the edit alone cannot say what it needs."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from daecore import eligibility, file_probe
from daecore.filesystem_walk import logical_relative_path, renamed_by_case
from daecore.ignore_policy import WorkspaceIgnore
from daecore.retrieval.build import ledger_rows
from daecore.retrieval.due_files import awaits_membership, root_available
from daecore.retrieval.sweep import commit, owe_sweep, record_sweep_owed
from daecore.storage.index import file_ledger
from daecore.storage.index.file_ledger import LedgerFile


def mark_observed(conn, config, key: str, policy, now: datetime) -> str | None:
    """Mark one edit. A renamed key or a new key that needs declared selection owes a survey."""
    root, scope = Path(config.repo_root), config.workspace_id
    if not root_available(root):
        return 'deferred'

    def survey(reason: str) -> str:
        owe_sweep(conn, scope, reason, now)
        return 'survey'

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
        return survey('folder needs a new listing')
    if workspace is None or workspace.policy_sha256 != policy.policy_hash or workspace.policy_owed is not None:
        _wait_for_policy(conn, scope, key, row, now)
        return 'policy'
    try:
        moved = renamed_by_case(path, root, reported=reported, deletion_hint=row is not None)
    except OSError:
        return survey('file could not be examined')
    if moved:
        # The hint named an old key. Survey both spellings before giving either a turn.
        return survey('file renamed by case')
    if row is None:
        return _enroll(conn, root, scope, key, policy, now, survey)
    if row.pending in {'held', 'confirm'}:
        return survey('held file changed')
    _mark_for_reading(conn, path, scope, key, row, now)
    return None


def _wait_for_policy(conn, scope: str, key: str, row: LedgerFile | None, now: datetime) -> None:
    def wait():
        if row is not None and row.pending not in {'held', 'confirm'}:
            file_ledger.mark(conn, scope, {key: 'read'}, ledger_rows.ledger_time(now))
        record_sweep_owed(conn, scope, 'workspace policy changed', now)

    commit(conn, wait)


def _enroll(conn, root: Path, scope: str, key: str, policy, now: datetime, survey) -> str | None:
    """Give a path the ledger does not hold a row when discovery takes it."""
    # A declaration can reach this key through a different spelling. Only expansion can choose its owner.
    if policy.sources:
        return survey('new path under workspace declarations')
    if not policy.discovery.enabled:
        return 'ignored'
    decision = eligibility.consider_discovered(root, root / key, ignore_rules=WorkspaceIgnore(root, policy.ignore_patterns))
    if not isinstance(decision, eligibility.DiscoveredFile):
        return 'ignored' if decision.examined else survey('file could not be examined')
    at = ledger_rows.ledger_time(now)
    commit(conn, lambda: file_ledger.add_files(conn, [LedgerFile(scope, key, 'discovered', queued_at=at, pending='read')]))
    return None


def _mark_for_reading(conn, path: Path, scope: str, key: str, row: LedgerFile, now: datetime) -> None:
    """Mark a known file, and wake one whose failed read was waiting if it changed since that attempt."""
    at = ledger_rows.ledger_time(now)

    def mark():
        file_ledger.mark(conn, scope, {key: 'read'}, at)
        if row.next_attempt_at is not None:
            info = file_probe.path_stat(path)
            if info is None or (info.st_mtime_ns, info.st_size) != (row.observed_mtime_ns, row.observed_size):
                file_ledger.wake(conn, scope, [key], at)

    commit(conn, mark)


__all__ = ['mark_observed']
