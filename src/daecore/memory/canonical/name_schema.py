"""Canonical, machine-local name observations; transfer never carries them."""
from itertools import combinations
from typing import get_args

from daecore.evidence_identity import EvidenceKind, sql_reference_check
from daecore.named_references import NameKind

_RECORD_CHECK = sql_reference_check('record_id', (EvidenceKind.MEMORY, EvidenceKind.IMPORTED))
_KINDS = sorted(get_args(NameKind))
# A spelling can occur in several roles in one memory. Persist the same
# nonempty set the extractor and matcher use, in its canonical sorted form.
_KIND_SETS = ','.join(repr(','.join(group)) for size in range(1, len(_KINDS) + 1)
                      for group in combinations(_KINDS, size))


def _digest(column):
    return f"length({column})=64 AND {column} NOT GLOB '*[^0-9a-f]*'"


def _time(column, *, nullable=False):
    valid = f"typeof({column}) IN ('integer','real') AND {column} BETWEEN -62135596800 AND 253402300800"
    return f"{column} REAL {' ' if nullable else 'NOT NULL '}CHECK ({column} IS NULL OR ({valid}))"


NAME_HISTORY_TABLES = {
    'name_coverage': f"""CREATE TABLE IF NOT EXISTS name_coverage (
        coverage_hash TEXT PRIMARY KEY CHECK ({_digest('coverage_hash')}),
        description TEXT NOT NULL CHECK (json_valid(description))
    ) WITHOUT ROWID""",
    'name_targets': f"""CREATE TABLE IF NOT EXISTS name_targets (
        record_id TEXT NOT NULL CHECK ({_RECORD_CHECK}),
        incarnation_id TEXT NOT NULL CHECK (length(incarnation_id)>0),
        assertion_id TEXT NOT NULL CHECK ({_digest('assertion_id')}),
        {_time('asserted_at')},
        content_digest TEXT NOT NULL CHECK ({_digest('content_digest')}),
        name_key TEXT NOT NULL CHECK ({_digest('name_key')}),
        value TEXT NOT NULL CHECK (length(value)>0),
        kinds TEXT NOT NULL CHECK (kinds IN ({_KIND_SETS})),
        PRIMARY KEY (record_id, assertion_id, name_key)
    ) WITHOUT ROWID""",
    'name_observations': f"""CREATE TABLE IF NOT EXISTS name_observations (
        record_id TEXT NOT NULL CHECK ({_RECORD_CHECK}),
        assertion_id TEXT NOT NULL CHECK ({_digest('assertion_id')}),
        name_key TEXT NOT NULL CHECK ({_digest('name_key')}),
        workspace_id TEXT NOT NULL,
        state TEXT NOT NULL CHECK (state IN ('present','absent','unknown')),
        coverage_hash TEXT CHECK (coverage_hash IS NULL OR ({_digest('coverage_hash')})),
        {_time('first_seen', nullable=True)}, {_time('last_seen', nullable=True)}, {_time('missing_since', nullable=True)},
        {_time('checked_start')}, {_time('checked_finish')},
        scan_id TEXT NOT NULL, boot_id TEXT NOT NULL,
        witness_path TEXT, git_witness TEXT CHECK (git_witness IS NULL OR json_valid(git_witness)),
        moved_to TEXT,
        first_seen_basis TEXT CHECK (first_seen_basis IN ('scan','git')),
        missing_basis TEXT CHECK (missing_basis IN ('scan','git')),
        checked_basis TEXT NOT NULL CHECK (checked_basis IN ('scan','git')),
        checked_coverage_hash TEXT CHECK (checked_coverage_hash IS NULL OR ({_digest('checked_coverage_hash')})),
        CHECK (checked_finish >= checked_start),
        CHECK ((first_seen IS NULL) = (last_seen IS NULL)),
        CHECK ((first_seen IS NULL) = (first_seen_basis IS NULL)),
        CHECK ((missing_since IS NULL) = (missing_basis IS NULL)),
        CHECK (first_seen IS NULL OR first_seen <= last_seen),
        CHECK (state <> 'present' OR (first_seen IS NOT NULL AND missing_since IS NULL)),
        CHECK (state <> 'unknown' OR (missing_since IS NULL AND moved_to IS NULL)),
        CHECK (missing_since IS NULL OR (state='absent' AND missing_since <= checked_finish
                                        AND (last_seen IS NULL OR missing_since >= last_seen))),
        PRIMARY KEY (record_id, assertion_id, name_key, workspace_id)
    ) WITHOUT ROWID""",
    'name_file_matches': f"""CREATE TABLE IF NOT EXISTS name_file_matches (
        record_id TEXT NOT NULL CHECK ({_RECORD_CHECK}),
        assertion_id TEXT NOT NULL CHECK ({_digest('assertion_id')}),
        name_key TEXT NOT NULL CHECK ({_digest('name_key')}),
        workspace_id TEXT NOT NULL,
        path TEXT NOT NULL CHECK (length(path)>0 AND (substr(path,1,1)='/' OR substr(path,2,2)=':/')),
        PRIMARY KEY (record_id, assertion_id, name_key, workspace_id, path)
    ) WITHOUT ROWID""",
    # A reader's acknowledgment that a memory stays valid although one written
    # name disappeared. It covers that disappearance only: the name's latest
    # sighting before it went missing, under this exact assertion.
    'name_reviews': f"""CREATE TABLE IF NOT EXISTS name_reviews (
        record_id TEXT NOT NULL CHECK ({_RECORD_CHECK}),
        assertion_id TEXT NOT NULL CHECK ({_digest('assertion_id')}),
        name_key TEXT NOT NULL CHECK ({_digest('name_key')}),
        {_time('last_seen')},
        reason TEXT NOT NULL CHECK (length(reason) BETWEEN 1 AND 512),
        {_time('reviewed_at')},
        client TEXT CHECK (client IS NULL OR length(client) BETWEEN 1 AND 256),
        model TEXT CHECK (model IS NULL OR length(model) BETWEEN 1 AND 256),
        PRIMARY KEY (record_id, assertion_id, name_key)
    ) WITHOUT ROWID""",
}

NAME_HISTORY_INDEXES = (
    'CREATE INDEX IF NOT EXISTS idx_name_files_path ON name_file_matches(workspace_id,path)',
)

__all__ = ['NAME_HISTORY_TABLES', 'NAME_HISTORY_INDEXES']
