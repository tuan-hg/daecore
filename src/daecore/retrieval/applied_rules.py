"""Whether what a workspace holds was made under the rules it has now. Nothing here writes.

A sweep or a policy pass records the policy and the ignore files it ran under. These questions compare that record with
the rules of the moment: before a sweep writes, before a setup reuses an index, and before a watcher trusts one.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from daecore.retrieval.build import ledger_rows
from daecore.retrieval.ledger_comparison import compare
from daecore.retrieval.workspace_rules import WorkspaceRules
from daecore.storage.index import file_ledger
from daecore.storage.index.file_ledger import LedgerWorkspace


def under_other_rules(current: LedgerWorkspace | None, survey, policy_sha256: str) -> bool:
    """Whether a survey ran under rules other than those the workspace's policy was applied with: another policy,
    one still owed, or an ignore file that is new, changed or gone."""
    if current is None or not current.has_applied(policy_sha256):
        return True
    return '.' not in survey.inaccessible and current.ignore_files != ledger_rows.ignore_files_json(survey.ignore_files)


def matches_survey(conn, rules: WorkspaceRules, survey, now: datetime) -> bool:
    """Read-only setup proof: every local fingerprint agrees and no recorded or unproven work remains.

    Files in a folder that cannot be listed count as settled, because a rebuild would leave them as they are too."""
    if survey.unusable or needs_policy_pass(conn, rules.workspace_id, rules.policy_sha256, survey=survey):
        return False
    found = compare(conn, rules, survey, now=now, fingerprint_all=True).result
    unproven = found.unexamined.keys() - found.membership_wait.keys()
    if found.due or found.held or unproven:
        return False
    return conn.execute('SELECT 1 FROM ledger_files WHERE workspace_id = ? AND pending IS NOT NULL LIMIT 1',
                        (rules.workspace_id,)).fetchone() is None


def needs_policy_pass(conn, workspace_id: str, policy_sha256: str, *, survey=None) -> bool:
    """Whether the workspace's recorded policy, or an ignore file its last walk read, differs from now."""
    from daecore.ignore_policy import ignore_file_digest

    current = file_ledger.read_workspace(conn, workspace_id)
    if survey is not None:
        return under_other_rules(current, survey, policy_sha256)
    if current is None or not current.has_applied(policy_sha256):
        return True
    return any(ignore_file_digest(Path(path), in_tree=in_tree) != digest
               for path, in_tree, digest in json.loads(current.ignore_files))


def walked_under(conn, workspace_id: str, policy_sha256: str, ignore_files) -> bool:
    """Whether the workspace's last walk was made under this policy and read these ignore files as given, and it
    owes neither a policy pass nor any loss. A guard can hold the removal of files a new rule excludes while the
    walk records that rule, so only a workspace that owes no loss holds nothing its rules exclude.
    ``ignore_files`` holds the path, in-tree flag and digest of each file a set of rules consulted; a file the
    walk did not record was absent to it."""
    current = file_ledger.read_workspace(conn, workspace_id)
    if current is None or not current.has_applied(policy_sha256):
        return False
    recorded = {os.path.normcase(path): digest for path, _in_tree, digest in json.loads(current.ignore_files)}
    if any(recorded.get(os.path.normcase(path)) != digest for path, _in_tree, digest in ignore_files):
        return False
    losses = sorted(file_ledger.LOSS_PENDING)
    return conn.execute(
        f"SELECT 1 FROM ledger_files WHERE workspace_id = ? AND pending IN ({', '.join('?' * len(losses))}) LIMIT 1",
        (workspace_id, *losses),
    ).fetchone() is None


def index_walked_under(config, ignore_files) -> bool:
    """Whether the served index's last walk of ``config``'s workspace was made under its current policy and these
    ignore files. Reads only that workspace's record; a workspace or index that cannot answer has not."""
    from contextlib import closing

    from daecore.retrieval import workspace_resolution
    from daecore.storage.index import connections, pointer

    policy = workspace_resolution.available_workspace_policy(config)
    if policy is None or not pointer.index_exists(config.index_path):
        return False
    with closing(connections.open_db_readonly(config.index_path, allow_wal=True, metadata_only=True)) as conn:
        return walked_under(conn, config.workspace_id, policy.policy_hash, ignore_files)


__all__ = ['index_walked_under', 'matches_survey', 'needs_policy_pass', 'under_other_rules', 'walked_under']
