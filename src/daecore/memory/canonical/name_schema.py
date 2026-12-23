"""Canonical, machine-local code reference check results kept as published rounds; transfer never carries them.

A check (a round) writes a complete result under its own id while readers keep
the published one; one short transaction then moves the published pointer
(``runtime_state`` key ``name_published_round``). Only the published round
and the one being staged are kept: a replaced or abandoned round is retired
at once and its rows deleted in short batches. Targets, file match sets and alias maps are
immutable and shared between rounds; acknowledgments are live.
"""
from itertools import combinations

from daecore.evidence_identity import EvidenceKind, sql_reference_check
from daecore.memory.code_references.check_record import UncheckedReason
from daecore.memory.code_references.results import RESULT_STATES
from daecore.memory.code_references.rows import CARRIED, FRESH_OUTCOMES, RETAINED

_RECORD_CHECK = sql_reference_check('record_id', EvidenceKind.MEMORY)
# Every kind store layout 41 has held. Since 2026-12-22 only file names and paths are written; a round checked
# before that can still hold the others until the next one replaces it.
_KINDS = ('filename', 'flag', 'identifier', 'path')
FILE_KIND_SETS = "'filename','filename,path','path'"
_KIND_SETS = ','.join(repr(','.join(group)) for size in range(1, len(_KINDS) + 1)
                      for group in combinations(_KINDS, size))
# As layout 41 spells them. 'word_rules_changed' was last written on 2026-12-22, when checks stopped reading code.
_HIDING = ','.join(map(repr, ('root_changed', 'discovery_off', 'declarations_unproved', 'word_rules_changed',
                              'entry_excluded', 'entry_hidden', 'scope_unknown')))
_UNCHECKED = ','.join(repr(str(reason)) for reason in UncheckedReason)
ROW_OUTCOMES = (*sorted(FRESH_OUTCOMES), CARRIED, RETAINED)
# As layout 41 spells them; no release writes a 'baseline' round.
ROUND_STATES = ('baseline', 'staging', 'sealed', 'published', 'retired')
_MAX_UNSTABLE_RUN = 24


def _digest(column):
    return f"length({column})=64 AND {column} NOT GLOB '*[^0-9a-f]*'"


def _time(column, *, nullable=False):
    valid = f"typeof({column}) IN ('integer','real') AND {column} BETWEEN -62135596800 AND 253402300800"
    return f"{column} REAL {' ' if nullable else 'NOT NULL '}CHECK ({column} IS NULL OR ({valid}))"


def _among(values):
    return ','.join(repr(value) for value in values)


NAME_HISTORY_TABLES = {
    'name_coverage': f"""CREATE TABLE IF NOT EXISTS name_coverage (
        coverage_hash TEXT PRIMARY KEY CHECK ({_digest('coverage_hash')}),
        description TEXT NOT NULL CHECK (json_valid(description))
    ) WITHOUT ROWID""",
    # Ids come from a counter that never goes back, so a retired id is never reused.
    'name_rounds': f"""CREATE TABLE IF NOT EXISTS name_rounds (
        round_id INTEGER PRIMARY KEY CHECK (round_id > 0),
        predecessor INTEGER CHECK (predecessor IS NULL OR predecessor < round_id),
        state TEXT NOT NULL CHECK (state IN ({_among(ROUND_STATES)})),
        {_time('started_at')}, {_time('published_at', nullable=True)},
        authorities TEXT NOT NULL CHECK (json_valid(authorities)),
        CHECK ((state = 'published') = (published_at IS NOT NULL) OR state = 'retired'),
        CHECK (state <> 'baseline' OR predecessor IS NULL)
    )""",
    # Every project enabled when the round began: the scan it checked, or why it could not check it, with the file
    # listing of the check behind its result. A check that listed no files still has one, empty.
    'name_round_projects': f"""CREATE TABLE IF NOT EXISTS name_round_projects (
        round_id INTEGER NOT NULL,
        workspace_id TEXT NOT NULL CHECK (length(workspace_id)>0),
        scan_id TEXT, boot_id TEXT,
        {_time('scan_started', nullable=True)}, {_time('scan_finished', nullable=True)},
        coverage_hash TEXT CHECK (coverage_hash IS NULL OR ({_digest('coverage_hash')})),
        unchecked TEXT CHECK (unchecked IS NULL OR unchecked IN ({_UNCHECKED})),
        {_time('carried_since', nullable=True)},
        {_time('latest_finish', nullable=True)},
        alias_map TEXT CHECK (alias_map IS NULL OR ({_digest('alias_map')})),
        root TEXT CHECK (root IS NULL OR length(root)>0),
        CHECK ((alias_map IS NULL) = (root IS NULL)),
        CHECK ((unchecked IS NULL) = (scan_id IS NOT NULL AND boot_id IS NOT NULL AND scan_started IS NOT NULL
                                      AND scan_finished IS NOT NULL AND coverage_hash IS NOT NULL)),
        CHECK (scan_finished IS NULL OR scan_finished >= scan_started),
        PRIMARY KEY (round_id, workspace_id)
    ) WITHOUT ROWID""",
    'name_targets': f"""CREATE TABLE IF NOT EXISTS name_targets (
        target_id INTEGER PRIMARY KEY CHECK (target_id > 0),
        record_id TEXT NOT NULL CHECK ({_RECORD_CHECK}),
        incarnation_id TEXT NOT NULL CHECK (length(incarnation_id)>0),
        assertion_id TEXT NOT NULL CHECK ({_digest('assertion_id')}),
        {_time('asserted_at')},
        content_digest TEXT NOT NULL CHECK ({_digest('content_digest')}),
        name_key TEXT NOT NULL CHECK ({_digest('name_key')}),
        value TEXT NOT NULL CHECK (length(value)>0),
        kinds TEXT NOT NULL CHECK (kinds IN ({_KIND_SETS})),
        UNIQUE (record_id, assertion_id, name_key)
    )""",
    # Each assertion a round captured whole, one with no names included.
    'name_round_assertions': f"""CREATE TABLE IF NOT EXISTS name_round_assertions (
        round_id INTEGER NOT NULL,
        record_id TEXT NOT NULL CHECK ({_RECORD_CHECK}),
        assertion_id TEXT NOT NULL CHECK ({_digest('assertion_id')}),
        PRIMARY KEY (round_id, record_id, assertion_id)
    ) WITHOUT ROWID""",
    'name_rows': f"""CREATE TABLE IF NOT EXISTS name_rows (
        round_id INTEGER NOT NULL,
        target_id INTEGER NOT NULL,
        workspace_id TEXT NOT NULL CHECK (length(workspace_id)>0),
        state TEXT NOT NULL CHECK (state IN ('present','absent','out_of_view','unknown')),
        out_of_view_reason TEXT CHECK (out_of_view_reason IS NULL OR out_of_view_reason IN ({_HIDING})),
        coverage_hash TEXT CHECK (coverage_hash IS NULL OR ({_digest('coverage_hash')})),
        {_time('first_seen', nullable=True)}, {_time('last_seen', nullable=True)},
        {_time('missing_since', nullable=True)},
        {_time('checked_start')}, {_time('checked_finish')},
        scan_id TEXT NOT NULL, boot_id TEXT NOT NULL,
        witness_path TEXT, git_witness TEXT CHECK (git_witness IS NULL OR json_valid(git_witness)),
        moved_to TEXT,
        checked_coverage_hash TEXT CHECK (checked_coverage_hash IS NULL OR ({_digest('checked_coverage_hash')})),
        sighting_round INTEGER CHECK (sighting_round IS NULL OR sighting_round > 0),
        outcome TEXT NOT NULL CHECK (outcome IN ({_among(ROW_OUTCOMES)})),
        unstable_run INTEGER NOT NULL DEFAULT 0 CHECK (unstable_run BETWEEN 0 AND {_MAX_UNSTABLE_RUN}),
        evidence_release TEXT CHECK (evidence_release IS NULL OR length(evidence_release)>0),
        match_set TEXT CHECK (match_set IS NULL OR ({_digest('match_set')})),
        CHECK (checked_finish >= checked_start),
        CHECK ((first_seen IS NULL) = (last_seen IS NULL)),
        CHECK (first_seen IS NULL OR first_seen <= last_seen),
        CHECK (state <> 'present' OR (first_seen IS NOT NULL AND missing_since IS NULL)),
        CHECK (state NOT IN ('unknown','out_of_view') OR (missing_since IS NULL AND moved_to IS NULL)),
        CHECK ((state = 'out_of_view') = (out_of_view_reason IS NOT NULL)),
        CHECK (state <> 'out_of_view' OR last_seen IS NOT NULL),
        CHECK (missing_since IS NULL OR (state='absent' AND missing_since <= checked_finish
                                        AND (last_seen IS NULL OR missing_since >= last_seen))),
        CHECK (match_set IS NULL OR state = 'present'),
        PRIMARY KEY (round_id, target_id, workspace_id)
    ) WITHOUT ROWID""",
    # An assertion the round set out to check and wrote nothing for, because the memory was saved again, or its
    # text or instance changed, while the round ran, so its seal can account for its names.
    'name_round_dropped': f"""CREATE TABLE IF NOT EXISTS name_round_dropped (
        round_id INTEGER NOT NULL,
        record_id TEXT NOT NULL CHECK ({_RECORD_CHECK}),
        assertion_id TEXT NOT NULL CHECK ({_digest('assertion_id')}),
        PRIMARY KEY (round_id, record_id, assertion_id)
    ) WITHOUT ROWID""",
    # A missing name's `since` is when its disappearance began, set once by the first round to confirm it;
    # its `disappearance` identifies the latest published sighting before the loss.
    'name_results': f"""CREATE TABLE IF NOT EXISTS name_results (
        round_id INTEGER NOT NULL,
        target_id INTEGER NOT NULL,
        state TEXT NOT NULL CHECK (state IN ({_among(RESULT_STATES)})),
        {_time('since', nullable=True)},
        disappearance TEXT CHECK (disappearance IS NULL OR length(disappearance) BETWEEN 1 AND 64),
        evidence_release TEXT CHECK (evidence_release IS NULL OR length(evidence_release)>0),
        CHECK (state NOT IN ('gone','recently_missing') OR (since IS NOT NULL AND disappearance IS NOT NULL)),
        CHECK (state <> 'present' OR (since IS NULL AND disappearance IS NULL)),
        PRIMARY KEY (round_id, target_id)
    ) WITHOUT ROWID""",
    'name_match_sets': f"""CREATE TABLE IF NOT EXISTS name_match_sets (
        match_set TEXT NOT NULL CHECK ({_digest('match_set')}),
        path TEXT NOT NULL CHECK (length(path)>0 AND (substr(path,1,1)='/' OR substr(path,2,2)=':/')),
        PRIMARY KEY (match_set, path)
    ) WITHOUT ROWID""",
    'name_alias_maps': f"""CREATE TABLE IF NOT EXISTS name_alias_maps (
        alias_map TEXT NOT NULL CHECK ({_digest('alias_map')}),
        logical TEXT NOT NULL CHECK (length(logical)>0),
        physical TEXT NOT NULL CHECK (length(physical)>0),
        PRIMARY KEY (alias_map, logical)
    ) WITHOUT ROWID""",
    # A reader's acknowledgment that a memory stays valid although one written name disappeared. It covers that
    # disappearance only, named by its identity, under this exact assertion; it is live, never part of a round.
    'name_reviews': f"""CREATE TABLE IF NOT EXISTS name_reviews (
        record_id TEXT NOT NULL CHECK ({_RECORD_CHECK}),
        assertion_id TEXT NOT NULL CHECK ({_digest('assertion_id')}),
        name_key TEXT NOT NULL CHECK ({_digest('name_key')}),
        disappearance TEXT NOT NULL CHECK (length(disappearance) BETWEEN 1 AND 64),
        reason TEXT NOT NULL CHECK (length(reason) BETWEEN 1 AND 512),
        {_time('reviewed_at')},
        client TEXT CHECK (client IS NULL OR length(client) BETWEEN 1 AND 256),
        model TEXT CHECK (model IS NULL OR length(model) BETWEEN 1 AND 256),
        PRIMARY KEY (record_id, assertion_id, name_key)
    ) WITHOUT ROWID""",
}

NAME_HISTORY_INDEXES = (
    'CREATE INDEX IF NOT EXISTS idx_name_rows_target ON name_rows(target_id, round_id)',
    'CREATE INDEX IF NOT EXISTS idx_name_results_target ON name_results(target_id)',
    'CREATE INDEX IF NOT EXISTS idx_name_results_missing ON name_results(round_id, state, since) '
    "WHERE state IN ('gone','recently_missing')",
    'CREATE INDEX IF NOT EXISTS idx_name_targets_record ON name_targets(record_id, assertion_id)',
    'CREATE INDEX IF NOT EXISTS idx_name_match_sets_path ON name_match_sets(path)',
    # Pruning finds the sets, maps and scope descriptions no kept round refers to.
    'CREATE INDEX IF NOT EXISTS idx_name_rows_match_set ON name_rows(match_set) WHERE match_set IS NOT NULL',
    'CREATE INDEX IF NOT EXISTS idx_name_rows_coverage ON name_rows(coverage_hash) WHERE coverage_hash IS NOT NULL',
    'CREATE INDEX IF NOT EXISTS idx_name_round_projects_alias ON name_round_projects(alias_map) '
    'WHERE alias_map IS NOT NULL',
)

__all__ = ['FILE_KIND_SETS', 'NAME_HISTORY_TABLES', 'NAME_HISTORY_INDEXES', 'ROUND_STATES']
