"""The file ledger: one row per eligible file an index generation knows, and one row per workspace.

Builds and per-file updates write a file's row in the transaction that writes its passages. Nothing reads the
ledger to decide anything yet: tests check it against the inventory, manifest and report tables it will replace.
"""
from __future__ import annotations

import re
from dataclasses import astuple, dataclass, fields

from daecore.sqlite_identity import sql_contract_tokens


def _digest(column: str) -> str:
    return f"{column} IS NULL OR (length({column}) = 64 AND {column} NOT GLOB '*[^0-9a-f]*')"


LEDGER_FILES_DDL = f"""
CREATE TABLE IF NOT EXISTS ledger_files (
    workspace_id           TEXT NOT NULL CHECK (length(workspace_id) > 0),
    source_path            TEXT NOT NULL CHECK (length(source_path) > 0),
    lane                   TEXT NOT NULL CHECK (lane IN ('discovered', 'declared')),
    source_name            TEXT,
    stored_fingerprint     TEXT CHECK ({_digest('stored_fingerprint')}),
    stored_reader          TEXT,
    stored_lane            TEXT CHECK (stored_lane IS NULL OR stored_lane IN ('discovered', 'declared')),
    stored_source_name     TEXT,
    stored_parser_options  TEXT,
    passage_count          INTEGER CHECK (passage_count IS NULL OR passage_count > 0),
    notes                  TEXT,
    verdict                TEXT CHECK (verdict IS NULL OR verdict IN ('indexed', 'left_out')),
    reason                 TEXT,
    detail                 TEXT,
    verdict_fingerprint    TEXT CHECK ({_digest('verdict_fingerprint')}),
    verdict_reader         TEXT,
    attempt_cause          TEXT,
    attempt_fingerprint    TEXT CHECK ({_digest('attempt_fingerprint')}),
    attempt_reader         TEXT,
    attempt_count          INTEGER CHECK (attempt_count IS NULL OR attempt_count > 0),
    attempted_at           TEXT,
    PRIMARY KEY (workspace_id, source_path),
    CHECK ((lane IS 'declared') = (source_name IS NOT NULL)),
    CHECK ((stored_lane IS 'declared') = (stored_source_name IS NOT NULL)),
    CHECK ((passage_count IS NULL) = (stored_fingerprint IS NULL)
           AND (passage_count IS NULL) = (stored_reader IS NULL)
           AND (passage_count IS NULL) = (stored_lane IS NULL)
           AND (passage_count IS NOT NULL OR (stored_parser_options IS NULL AND notes IS NULL))),
    CHECK ((verdict IS NULL) = (reason IS NULL) AND (verdict IS NULL) = (verdict_reader IS NULL)),
    CHECK (verdict IS NOT NULL OR passage_count IS NULL),
    CHECK (verdict IS NOT 'indexed' OR (passage_count IS NOT NULL AND verdict_fingerprint IS stored_fingerprint)),
    CHECK (verdict IS NOT 'left_out' OR passage_count IS NULL),
    CHECK ((attempt_cause IS NULL) = (attempt_count IS NULL) AND (attempt_cause IS NULL) = (attempted_at IS NULL)
           AND (attempt_cause IS NOT NULL OR (attempt_fingerprint IS NULL AND attempt_reader IS NULL)))
) WITHOUT ROWID
"""

LEDGER_WORKSPACES_DDL = f"""
CREATE TABLE IF NOT EXISTS ledger_workspaces (
    workspace_id     TEXT PRIMARY KEY CHECK (length(workspace_id) > 0),
    policy_sha256    TEXT CHECK ({_digest('policy_sha256')}),
    ignore_files     TEXT NOT NULL,
    walk_complete    INTEGER NOT NULL CHECK (walk_complete IN (0, 1)),
    walk_error       TEXT
) WITHOUT ROWID
"""

FILE_LEDGER_DDL = (LEDGER_FILES_DDL, LEDGER_WORKSPACES_DDL)


@dataclass(frozen=True)
class LedgerFile:
    """One eligible file's row. The stored-passages fields are empty unless passages are stored for it."""

    workspace_id: str
    source_path: str
    lane: str
    source_name: str | None = None
    stored_fingerprint: str | None = None
    stored_reader: str | None = None
    stored_lane: str | None = None
    stored_source_name: str | None = None
    stored_parser_options: str | None = None
    passage_count: int | None = None
    notes: str | None = None
    verdict: str | None = None
    reason: str | None = None
    detail: str | None = None
    verdict_fingerprint: str | None = None
    verdict_reader: str | None = None
    attempt_cause: str | None = None
    attempt_fingerprint: str | None = None
    attempt_reader: str | None = None
    attempt_count: int | None = None
    attempted_at: str | None = None


@dataclass(frozen=True)
class LedgerWorkspace:
    """What a workspace's last walk was made under: its composed policy and the ignore files it read."""

    workspace_id: str
    policy_sha256: str | None
    ignore_files: str
    walk_complete: bool
    walk_error: str | None = None


_FILE_COLUMNS = tuple(field.name for field in fields(LedgerFile))
_WORKSPACE_COLUMNS = tuple(field.name for field in fields(LedgerWorkspace))


def init_file_ledger(conn) -> None:
    for statement in FILE_LEDGER_DDL:
        conn.execute(statement)


def file_ledger_faults(conn) -> list[str]:
    """The ledger tables whose stored layout differs from this runtime's."""
    faults = []
    for statement in FILE_LEDGER_DDL:
        name = re.search(r'EXISTS (\w+)', statement).group(1)
        row = conn.execute('SELECT sql FROM sqlite_master WHERE name=?', (name,)).fetchone()
        expected = statement.replace(' IF NOT EXISTS', '')
        if row is None or sql_contract_tokens(row[0]) != sql_contract_tokens(expected):
            faults.append(name)
    return faults


def write_files(conn, rows) -> None:
    """Replace each file's row, inside the caller's transaction."""
    placeholders = ', '.join('?' for _ in _FILE_COLUMNS)
    conn.executemany(
        f"INSERT OR REPLACE INTO ledger_files ({', '.join(_FILE_COLUMNS)}) VALUES ({placeholders})",
        [astuple(row) for row in rows],
    )


def delete_file(conn, workspace_id: str, source_path: str) -> None:
    conn.execute('DELETE FROM ledger_files WHERE workspace_id = ? AND source_path = ?', (workspace_id, source_path))


def write_workspace(conn, row: LedgerWorkspace) -> None:
    placeholders = ', '.join('?' for _ in _WORKSPACE_COLUMNS)
    conn.execute(
        f"INSERT OR REPLACE INTO ledger_workspaces ({', '.join(_WORKSPACE_COLUMNS)}) VALUES ({placeholders})",
        astuple(row),
    )


def clear_workspace(conn, workspace_id: str) -> None:
    """Remove a workspace's rows and its record, inside the caller's transaction."""
    conn.execute('DELETE FROM ledger_files WHERE workspace_id = ?', (workspace_id,))
    conn.execute('DELETE FROM ledger_workspaces WHERE workspace_id = ?', (workspace_id,))


def clear_all(conn) -> None:
    """Remove every row, inside the caller's transaction: a whole build writes them again."""
    conn.execute('DELETE FROM ledger_files')
    conn.execute('DELETE FROM ledger_workspaces')


def read_files(conn, workspace_id: str) -> dict[str, LedgerFile]:
    """A workspace's rows by path, for the checks that compare the ledger with the tables it will replace."""
    rows = conn.execute(
        f"SELECT {', '.join(_FILE_COLUMNS)} FROM ledger_files WHERE workspace_id = ? ORDER BY source_path",
        (workspace_id,),
    ).fetchall()
    return {row[1]: LedgerFile(*tuple(row)) for row in rows}


def read_workspace(conn, workspace_id: str) -> LedgerWorkspace | None:
    row = conn.execute(
        f"SELECT {', '.join(_WORKSPACE_COLUMNS)} FROM ledger_workspaces WHERE workspace_id = ?", (workspace_id,),
    ).fetchone()
    if row is None:
        return None
    values = tuple(row)
    return LedgerWorkspace(*values[:3], bool(values[3]), values[4])


__all__ = [
    'FILE_LEDGER_DDL',
    'LedgerFile',
    'LedgerWorkspace',
    'clear_all',
    'clear_workspace',
    'delete_file',
    'file_ledger_faults',
    'init_file_ledger',
    'read_files',
    'read_workspace',
    'write_files',
    'write_workspace',
]
