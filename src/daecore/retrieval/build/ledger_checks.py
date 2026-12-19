"""Check a candidate's file ledger against what its build saw, before the seal binds it."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from itertools import islice

from daecore.retrieval import ledger_comparison
from daecore.retrieval.build import state
from daecore.retrieval.build.loss_checks import EmptyRebuildError
from daecore.retrieval.build.served_evidence import record_json
from daecore.retrieval.build.settling import Look
from daecore.retrieval.build.workspaces import CandidateWorkspace
from daecore.storage.index import file_ledger


def verify_ledger(conn, copied: dict[str, tuple[str, str | None]] | None, workspaces: tuple[CandidateWorkspace, ...],
                   outcomes: dict[str, str], looks: dict[str, Look]) -> None:
    """Check the candidate's file ledger against what the build saw, before the seal binds it.

    A workspace brought up to date holds a row for every file its last look selected, under the owner that look
    chose, and no row the look does not account for. A workspace the build kept as the copy held it holds the
    rows and record ``copied`` says the copy held before the build wrote to it. In every workspace, each file's
    passages are as many as its row records.
    """
    by_id = {workspace.workspace_id: workspace for workspace in workspaces}
    faults = [fault for workspace_id, look in looks.items() for fault in _settled_faults(conn, by_id[workspace_id], look)]
    # Only a copy keeps workspaces as it held them; an empty candidate holds only what it read.
    kept = set() if copied is None else (set(copied) | set(outcomes)) - set(looks)
    for workspace_id in sorted(kept):
        owed = by_id[workspace_id].policy.policy_hash if outcomes.get(workspace_id) == 'root unlisted' else None
        faults += kept_faults(conn, copied.get(workspace_id, (NO_ROWS, None)), workspace_id, owed)
    faults.extend(islice(file_ledger.passage_faults(conn), 5))
    if faults:
        more = f' (and {len(faults) - 5} more)' if len(faults) > 5 else ''
        raise state.BuildStateIntegrityError(
            f'candidate file ledger disagrees with what the build saw: {"; ".join(faults[:5])}{more}')


def _settled_faults(conn, workspace: CandidateWorkspace, look: Look) -> list[str]:
    workspace_id, survey = workspace.workspace_id, look.survey
    record = file_ledger.read_workspace(conn, workspace_id)
    # Rules the policy was not applied with, met while the files were read, leave the policy pass owed and the rows as
    # the last look written left them; with none written, as the policy pass or the copy left them.
    owed = workspace.policy.policy_hash if look.policy_owed else None
    recorded = record is not None and (record.policy_sha256, record.policy_owed) == (workspace.policy.policy_hash, owed)
    faults = [] if recorded else [f'{workspace_id} does not record the policy the build applied']
    if survey is None:
        return faults
    found = _anchor_faults(workspace_id, survey, json.loads(record.declared_anchors) if record is not None else {})
    rows = file_ledger.read_files(conn, workspace_id)
    found += _selected_faults(survey, look.result.membership_wait, rows)
    found += _unselected_faults(survey, look.result.unexamined, rows)
    return faults + [f'{workspace_id}: {fault}' for fault in found]


def _anchor_faults(workspace_id: str, survey, anchors: dict) -> list[str]:
    """Where a declaration's recorded evidence differs from what the last look found."""
    faults = []
    for name, (path, kind) in survey.anchors.items():
        previous = anchors.get(name)
        if kind == 'missing' and previous == [path, 'folder']:
            raise EmptyRebuildError(f'{workspace_id}: declared folder {path!r} of {name!r} disappeared')
        if kind in ('folder', 'file') and previous != [path, kind]:
            faults.append(f'declaration {name!r} has different anchor evidence from its survey')
    return faults


def _selected_faults(survey, waiting: dict, rows: dict) -> list[str]:
    """Where a row differs from the file the last look selected for it, or from the row an unresolved file had."""
    faults = [f'{key} changed while its membership was unresolved'
              for key, expected in waiting.items() if rows.get(key) != expected]
    for key, seen in survey.files.items():
        if key not in waiting:  # The comparison withheld that observation; it authorized no row or owner change.
            faults += _row_faults(key, rows.get(key), seen, survey.selectors.get(key, ()))
    return faults


def _row_faults(key: str, row: file_ledger.LedgerFile | None, seen, selecting: tuple[str, ...]) -> list[str]:
    if row is None:
        return [f'{key} is selected but has no row']
    faults = []
    held = (row.lane, row.source_name, row.selected_as)
    chosen = (seen.lane, seen.source_name, seen.spelling)
    if held != chosen:
        faults.append(f'{key} is owned by {held[1] or held[0]}, not {chosen[1] or chosen[0]}')
    if tuple(json.loads(row.selectors)) != selecting:
        faults.append(f'{key} has different selecting declarations from its survey')
    return faults


def _unselected_faults(survey, unexamined: dict, rows: dict) -> list[str]:
    """The rows of files the last look did not select. One stays while a loss is owed for it, or where the look could
    not see."""
    return [f'{key} has a row but is neither selected nor owed a loss' for key, row in rows.items()
            if key not in survey.files and row.pending not in file_ledger.LOSS_PENDING and key not in unexamined
            and not ledger_comparison.within(key, survey.inaccessible)]


NO_ROWS = hashlib.sha256().hexdigest()


def kept_faults(conn, copied: tuple[str, str | None], workspace_id: str, owed: str | None) -> list[str]:
    """Where a workspace the build kept differs from what the copy held. ``owed`` is the policy a build that could not
    list the root leaves owed, the one change such a workspace may show."""
    faults = []
    rows_sha256, before = copied
    if file_ledger.file_rows_sha256(conn, workspace_id) != rows_sha256:
        faults.append(f'{workspace_id} was kept as the copy held it, but its rows changed')
    if owed is None:
        if record_json(conn, workspace_id) != before:
            faults.append(f'{workspace_id} was kept as the copy held it, but its record changed')
        return faults
    return faults + _unlisted_root_faults(conn, workspace_id, before, owed)


def _unlisted_root_faults(conn, workspace_id: str, before: str | None, owed: str) -> list[str]:
    """Where the record of a workspace whose root could not be listed shows more than that."""
    after = file_ledger.read_workspace(conn, workspace_id)
    previous = (file_ledger.LedgerWorkspace(**json.loads(before)) if before is not None else
                file_ledger.LedgerWorkspace(workspace_id, None, '[]', False))
    if after is None or '.' not in after.listing.inaccessible:
        return [f'{workspace_id} does not record its unlisted root']
    if after != replace(previous, walk_complete=False, walk_error=after.walk_error, last_sweep_at=after.last_sweep_at,
                        unlisted_folders=after.unlisted_folders, membership_epoch=after.membership_epoch,
                        policy_owed=owed if previous.policy_sha256 != owed or previous.policy_owed else None):
        return [f'{workspace_id} changed work beyond the failed root listing']
    return []
