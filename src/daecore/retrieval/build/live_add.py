"""Add a new workspace to the index in use, without building a copy of the whole index first."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime
from pathlib import Path

from daecore.config import Config
from daecore.retrieval import sweep
from daecore.retrieval.build import identity, loss_checks, results, settling
from daecore.retrieval.build.candidate_start import CandidateRequest, LedgerStart
from daecore.retrieval.build.workspaces import (
    Approval,
    ApprovalStale,
    CandidateWorkspace,
    check_approval,
)
from daecore.retrieval.due_files import has_passages
from daecore.retrieval.file_passages import check_index_contracts
from daecore.storage.database import DB_ERRORS
from daecore.storage.index import connections, file_ledger, metadata
from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.generations import candidates


def index_in_use_takes(config: Config, request: CandidateRequest, start: LedgerStart, serving: Path) -> bool:
    """Whether the one approved workspace of this build can go straight into ``serving``.

    It can when the index holds no passage of it that an unfinished add could spoil, and passes the check the service
    makes before it writes a file there. Any doubt is left to the build of a copy, which reads the index in full and
    protects the work of a build that stopped earlier."""
    if start.start != 'copy' or request.scope not in request.approvals or request.target_encryption_key is not None:
        return False
    if candidates.next_generation_candidate(Path(config.index_path)) is not None:
        return False
    try:
        with closing(connections.open_db_readonly(serving, allow_wal=True)) as conn:
            check_index_contracts(conn, start.geometry)
            return _holds_nothing_of(conn, request.scope)
    except (SchemaMismatchError, *DB_ERRORS):
        return False


def _holds_nothing_of(conn, workspace_id: str) -> bool:
    """Whether the workspace is new to the index, or stopped after its files were queued and before one was read."""
    if has_passages(conn, workspace_id):
        return False
    if file_ledger.read_workspace(conn, workspace_id) is not None:
        return file_ledger.initial_indexing(conn, (workspace_id,))
    return conn.execute('SELECT 1 FROM ledger_files WHERE workspace_id=? LIMIT 1', (workspace_id,)).fetchone() is None


def enroll(conn, config: Config, workspace: CandidateWorkspace, approval: Approval, start: LedgerStart, *,
           now: datetime, watch) -> dict:
    """Queue the approved files in the index in use, before any of them is read, and return the build's result so far.

    Searches see the workspace from here on, and are told that its files are still being indexed. The request for a
    sweep comes first and bears the same time as the files' marks: wherever the add stops after that, the files stay
    queued, and a later add or the service reads them."""
    from daecore.testing.crashpoints import crashpoint

    key = workspace.workspace_id
    approved = check_approval(workspace, approval).restricted_to(approval.files)
    sweep.owe_sweep(conn, key, file_ledger.INITIAL_INDEXING, now)
    crashpoint('live-add-requested')
    if settling.enroll_approved(conn, approval.rules_for(workspace), approved, now=now, watch=watch) is None:
        raise ApprovalStale(f'the approval of {key} cannot be applied: its folder could not be listed')
    loss_checks.guard_declarations(conn, None, key, approved, allow_loss=False)
    if not file_ledger.initial_indexing(conn, (key,)):
        sweep.owe_sweep(conn, key, settling.NOT_LISTED, now)
    sweep.commit(conn, lambda: identity.stamp_index_identity(
        conn, config, embedder_model=start.contract.embedder_model, embedder_dim=start.contract.embedder_dim,
        watermark=metadata.IndexWatermark.now(), config_hash=identity.serving_signature(config)))
    crashpoint('live-add-enrolled')
    return results.build_result(conn, embedded=0, cached=0, outcomes={key: 'indexing'})


__all__ = ['enroll', 'index_in_use_takes']
