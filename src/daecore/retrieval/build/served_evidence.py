"""What an index generation holds of each workspace: the evidence a build protects and is compared with."""
from __future__ import annotations

import json
from dataclasses import asdict

from daecore.chunk_identity import canonical_json, sha256_text
from daecore.schema_versions import INDEX_SCHEMA_VERSION
from daecore.storage.index import file_ledger, metadata
from daecore.storage.index.held_workspaces import held_workspaces


def holds_ledger(generation) -> bool:
    return metadata.get_meta(generation, 'schema_version') == str(INDEX_SCHEMA_VERSION)


def workspace_ids(conn) -> set[str]:
    return held_workspaces(conn, 'ledger_workspaces') | held_workspaces(conn, 'ledger_files')


def served_workspaces(serving) -> set[str]:
    """The workspaces a generation holds passages or file records of, in any layout: one can hold only files left
    out or waiting for a read, and the work it owes."""
    if serving is None:
        return set()
    served = {str(row[0]) for row in serving.execute('SELECT DISTINCT workspace_id FROM chunks WHERE memory_id IS NULL')}
    return served | workspace_ids(serving) if holds_ledger(serving) else served


def recorded_membership(serving, workspace_id: str) -> file_ledger.RecordedMembership:
    """Prior membership from the generation the build protects. Passage owners survive layouts without a ledger."""
    current = holds_ledger(serving)
    served = file_ledger.read_files(serving, workspace_id) if current else {}
    # A current ledger supplies every field. Also protect passage keys that an incomplete ledger omitted.
    missing_row = ('AND NOT EXISTS (SELECT 1 FROM ledger_files f WHERE f.workspace_id = c.workspace_id '
                   'AND f.source_path = c.source_path)' if current else '')
    other = {}
    for path, source, lane, count in serving.execute(
            'SELECT source_path, source, origin, COUNT(*) FROM chunks c WHERE memory_id IS NULL '
            f'AND workspace_id = ? {missing_row} GROUP BY source_path, source, origin ORDER BY source_path, source',
            (workspace_id,)):
        declared = lane == 'declared'
        if declared and path in served and served[path].lane == 'declared':
            other.setdefault(path, set()).add(source)
        if path not in served or (declared and served[path].lane == 'discovered'):
            served[str(path)] = file_ledger.LedgerFile(workspace_id, str(path), 'declared' if declared else 'discovered',
                                                       source if declared else None, passage_count=count)
    workspace = file_ledger.read_workspace(serving, workspace_id) if current else None
    return file_ledger.RecordedMembership(served, workspace, other)


def ledger_digests(conn) -> dict[str, tuple[str, str | None]]:
    """What a copy holds of each workspace's file ledger before the build writes to it: a digest of its file rows,
    and its record as JSON."""
    return {workspace_id: (file_ledger.file_rows_sha256(conn, workspace_id), record_json(conn, workspace_id))
            for workspace_id in workspace_ids(conn)}


def record_json(conn, workspace_id: str) -> str | None:
    record = file_ledger.read_workspace(conn, workspace_id)
    return None if record is None else canonical_json(asdict(record))


def served_state(generation, *, copied=None) -> dict:
    """The predecessor's search revision and complete ledger evidence, bounded to one digest and two
    ordinary-sweep fields per workspace."""
    if generation is None:
        return {'ledger': None, 'search_revision': None}
    if copied is None and holds_ledger(generation):
        copied = ledger_digests(generation)
    ledger = None if copied is None else {key: _workspace_fork(rows, record) for key, (rows, record) in copied.items()}
    return {'ledger': ledger,
            'search_revision': metadata.get_meta(generation, 'search_revision')}


def _workspace_fork(rows_sha256: str, record_json: str | None) -> dict:
    record = json.loads(record_json) if record_json is not None else None
    last_sweep = None if record is None else [record.pop('last_sweep_at'), record.pop('membership_epoch')]
    return {'contents': sha256_text(canonical_json([rows_sha256, record])), 'last_sweep': last_sweep}


def same_ledger(fork: dict, present: dict, *, rechecked: set[str]) -> bool:
    """Carried workspaces must still match in full. A workspace checked again by this build may have had
    an ordinary sweep that found nothing while the build was stopped."""
    old, new = fork['ledger'], present['ledger']
    if not isinstance(old, dict) or not isinstance(new, dict):
        return old == new  # No ledger, or a candidate made with the earlier digest.
    if old.keys() != new.keys():
        return False
    return all(before == new[key] or (key in rechecked and before['contents'] == new[key]['contents'])
               for key, before in old.items())
