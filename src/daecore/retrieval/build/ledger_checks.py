"""Check a candidate's file ledger against what its build saw, before the seal binds it."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from itertools import islice

from daecore.retrieval import sweep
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
    faults = []
    record = file_ledger.read_workspace(conn, workspace_id)
    # Rules the policy was not applied with, met while the files were read, leave the policy pass owed and the rows as
    # the last look written left them; with none written, as the policy pass or the copy left them.
    owed = workspace.policy.policy_hash if look.policy_owed else None
    if record is None or record.policy_sha256 != workspace.policy.policy_hash or record.policy_owed != owed:
        faults.append(f'{workspace_id} does not record the policy the build applied')
    if survey is None:
        return faults
    anchors = json.loads(record.declared_anchors) if record is not None else {}
    for name, (path, kind) in survey.anchors.items():
        previous = anchors.get(name)
        if kind in ('folder', 'file') and previous != [path, kind]:
            faults.append(f'{workspace_id}: declaration {name!r} has different anchor evidence from its survey')
        if kind == 'missing' and previous == [path, 'folder']:
            raise EmptyRebuildError(f'{workspace_id}: declared folder {path!r} of {name!r} disappeared')
    rows = file_ledger.read_files(conn, workspace_id)
    for key, expected in look.result.membership_wait.items():
        if rows.get(key) != expected:
            faults.append(f'{workspace_id}: {key} changed while its membership was unresolved')
    for key, seen in survey.files.items():
        if key in look.result.membership_wait:
            continue  # The comparison withheld this observation; it authorized no row or owner change.
        row = rows.get(key)
        if row is None:
            faults.append(f'{workspace_id}: {key} is selected but has no row')
            continue
        held = (row.lane, row.source_name, row.selected_as)
        chosen = (seen.lane, seen.source_name, seen.spelling)
        if held != chosen:
            faults.append(f'{workspace_id}: {key} is owned by {held[1] or held[0]}, not {chosen[1] or chosen[0]}')
        if tuple(json.loads(row.selectors)) != survey.selectors.get(key, ()):
            faults.append(f'{workspace_id}: {key} has different selecting declarations from its survey')
    for key, row in rows.items():
        # A row the look did not select stays while a loss is owed for it, or where the look could not see.
        if key not in survey.files and row.pending not in file_ledger.LOSS_PENDING and key not in look.result.unexamined \
                and not sweep.within(key, survey.inaccessible):
            faults.append(f'{workspace_id}: {key} has a row but is neither selected nor owed a loss')
    return faults


NO_ROWS = hashlib.sha256().hexdigest()


def kept_faults(conn, copied: tuple[str, str | None], workspace_id: str, owed: str | None) -> list[str]:
    faults = []
    rows_sha256, before = copied
    if file_ledger.file_rows_sha256(conn, workspace_id) != rows_sha256:
        faults.append(f'{workspace_id} was kept as the copy held it, but its rows changed')
    if owed is None:
        if record_json(conn, workspace_id) != before:
            faults.append(f'{workspace_id} was kept as the copy held it, but its record changed')
        return faults
    after = file_ledger.read_workspace(conn, workspace_id)
    previous = (file_ledger.LedgerWorkspace(**json.loads(before)) if before is not None else
                file_ledger.LedgerWorkspace(workspace_id, None, '[]', False))
    if after is None or '.' not in after.listing.inaccessible:
        faults.append(f'{workspace_id} does not record its unlisted root')
    elif after != replace(previous, walk_complete=False, walk_error=after.walk_error, last_sweep_at=after.last_sweep_at,
                          unlisted_folders=after.unlisted_folders, membership_epoch=after.membership_epoch,
                          policy_owed=owed if previous.policy_sha256 != owed or previous.policy_owed else None):
        faults.append(f'{workspace_id} changed work beyond the failed root listing')
    return faults
