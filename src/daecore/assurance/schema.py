"""Assurance table DDL shared by the meta-store schema and ledger replay.

Pure declarations: the meta-store creates these tables in ``meta.enc`` and the
ledger replays its projection into an in-memory copy of them.
"""
from __future__ import annotations

ASSURANCE_LEDGER_DDL = """
CREATE TABLE IF NOT EXISTS assurance_ledger (
    sequence        INTEGER PRIMARY KEY,
    event_id        TEXT NOT NULL UNIQUE,
    schema_version  INTEGER NOT NULL,
    event_type      TEXT NOT NULL,
    timestamp       TEXT NOT NULL,
    correlation_id  TEXT NOT NULL,
    scope_ref       TEXT NOT NULL,
    payload         TEXT NOT NULL,
    prev_hash       TEXT NOT NULL,
    event_hash      TEXT NOT NULL UNIQUE
)
"""

ASSURANCE_HEARTBEAT_JOURNAL_DDL = """
CREATE TABLE IF NOT EXISTS assurance_heartbeat_journal (
    sequence             INTEGER PRIMARY KEY,
    health_id            TEXT NOT NULL,
    scope_ref            TEXT NOT NULL,
    provider_id          TEXT NOT NULL,
    evaluated_at         TEXT NOT NULL,
    base_ledger_sequence INTEGER NOT NULL,
    payload              TEXT NOT NULL,
    prev_hash            TEXT NOT NULL,
    heartbeat_hash       TEXT NOT NULL UNIQUE
)
"""

ASSURANCE_MONITOR_STATE_DDL = """
CREATE TABLE IF NOT EXISTS assurance_monitor_state (
    health_id           TEXT NOT NULL,
    scope_ref           TEXT NOT NULL,
    provider_id         TEXT NOT NULL,
    verdict             TEXT NOT NULL,
    evidence_digest     TEXT NOT NULL,
    observed_at         TEXT NOT NULL,
    evaluated_at        TEXT NOT NULL,
    source_event_type   TEXT NOT NULL,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL,
    PRIMARY KEY (health_id, scope_ref)
)
"""

ASSURANCE_FINDINGS_DDL = """
CREATE TABLE IF NOT EXISTS assurance_findings (
    issue_key           TEXT NOT NULL,
    scope_ref           TEXT NOT NULL,
    occurrence_id       TEXT NOT NULL,
    health_id           TEXT NOT NULL,
    state               TEXT NOT NULL,
    opened_at           TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    resolved_at         TEXT,
    evidence_digest     TEXT,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL,
    PRIMARY KEY (issue_key, scope_ref, occurrence_id)
)
"""

ASSURANCE_SCHEDULE_STATE_DDL = """
CREATE TABLE IF NOT EXISTS assurance_schedule_state (
    health_id           TEXT NOT NULL,
    scope_ref           TEXT NOT NULL,
    provider_id         TEXT NOT NULL,
    state               TEXT NOT NULL,
    trigger_name        TEXT NOT NULL,
    triggered_at        TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL,
    PRIMARY KEY (health_id, scope_ref)
)
"""

ASSURANCE_REPAIRS_DDL = """
CREATE TABLE IF NOT EXISTS assurance_repairs (
    work_id             TEXT PRIMARY KEY,
    scope_ref           TEXT NOT NULL,
    recipe_id           TEXT NOT NULL,
    issue_key           TEXT NOT NULL,
    occurrence_id       TEXT NOT NULL,
    precondition_digest TEXT NOT NULL,
    state               TEXT NOT NULL,
    attempt             INTEGER NOT NULL,
    last_step           TEXT,
    updated_at          TEXT NOT NULL,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL
)
"""

ASSURANCE_BREACH_STATE_DDL = """
CREATE TABLE IF NOT EXISTS assurance_breach_state (
    scope_ref           TEXT PRIMARY KEY,
    issue_key           TEXT NOT NULL,
    state               TEXT NOT NULL,
    opened_at           TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL
)
"""

ASSURANCE_SCANS_DDL = """
CREATE TABLE IF NOT EXISTS assurance_scans (
    scan_id             TEXT PRIMARY KEY,
    scope_ref           TEXT NOT NULL,
    completeness        TEXT NOT NULL,
    started_at          TEXT NOT NULL,
    ended_at            TEXT,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL
)
"""

ASSURANCE_RECOVERY_STATE_DDL = """
CREATE TABLE IF NOT EXISTS assurance_recovery_state (
    checkpoint_id       TEXT PRIMARY KEY,
    scope_ref           TEXT NOT NULL,
    state               TEXT NOT NULL,
    created_at          TEXT NOT NULL,
    verified_at         TEXT,
    manifest_digest     TEXT,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL
)
"""

ASSURANCE_RECOVERY_POLICY_DDL = """
CREATE TABLE IF NOT EXISTS assurance_recovery_policy (
    singleton           INTEGER PRIMARY KEY CHECK (singleton = 1),
    state               TEXT NOT NULL,
    latched_at          TEXT NOT NULL,
    last_event_sequence INTEGER NOT NULL,
    payload             TEXT NOT NULL
)
"""

ASSURANCE_DDL = (
    ASSURANCE_LEDGER_DDL,
    ASSURANCE_HEARTBEAT_JOURNAL_DDL,
    ASSURANCE_MONITOR_STATE_DDL,
    ASSURANCE_SCHEDULE_STATE_DDL,
    ASSURANCE_FINDINGS_DDL,
    ASSURANCE_REPAIRS_DDL,
    ASSURANCE_BREACH_STATE_DDL,
    ASSURANCE_SCANS_DDL,
    ASSURANCE_RECOVERY_STATE_DDL,
    ASSURANCE_RECOVERY_POLICY_DDL,
)

__all__ = [
    'ASSURANCE_BREACH_STATE_DDL',
    'ASSURANCE_DDL',
    'ASSURANCE_FINDINGS_DDL',
    'ASSURANCE_HEARTBEAT_JOURNAL_DDL',
    'ASSURANCE_LEDGER_DDL',
    'ASSURANCE_MONITOR_STATE_DDL',
    'ASSURANCE_RECOVERY_POLICY_DDL',
    'ASSURANCE_RECOVERY_STATE_DDL',
    'ASSURANCE_REPAIRS_DDL',
    'ASSURANCE_SCANS_DDL',
    'ASSURANCE_SCHEDULE_STATE_DDL',
]
