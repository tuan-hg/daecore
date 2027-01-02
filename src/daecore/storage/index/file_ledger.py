"""The file ledger: one row per eligible file an index generation knows, and one row per workspace.

Builds and per-file updates write a file's row in the transaction that writes its passages. Nothing reads the
ledger to decide anything yet: tests check it against the inventory, manifest and report tables it will replace.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import namedtuple
from collections.abc import Iterator
from dataclasses import astuple, dataclass, field, fields
from functools import cached_property
from pathlib import Path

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
    verdict_size           INTEGER CHECK (verdict_size IS NULL OR verdict_size >= 0),
    verdict_mtime_ns       INTEGER,
    verdict_identity       TEXT,
    verdict_at             TEXT,
    recheck                INTEGER NOT NULL DEFAULT 0 CHECK (recheck IN (0, 1)),
    attempt_cause          TEXT,
    attempt_fingerprint    TEXT CHECK ({_digest('attempt_fingerprint')}),
    attempt_reader         TEXT,
    attempt_count          INTEGER CHECK (attempt_count IS NULL OR attempt_count > 0),
    attempted_at           TEXT,
    attempt_crashes        INTEGER CHECK (attempt_crashes IS NULL OR attempt_crashes > 0),
    next_attempt_at        TEXT,
    observed_size          INTEGER CHECK (observed_size IS NULL OR observed_size >= 0),
    observed_mtime_ns      INTEGER,
    observed_identity      TEXT,
    observed_locality      TEXT CHECK (observed_locality IS NULL OR observed_locality IN ('local', 'nonlocal', 'unknown')),
    observed_at            TEXT,
    queued_at              TEXT,
    selected_as            TEXT,
    selectors              TEXT NOT NULL DEFAULT '[]' CHECK (json_type(selectors) = 'array'),
    pending                TEXT CHECK (pending IS NULL OR pending IN ('read', 'confirm', 'withdraw', 'held')),
    mark_count             INTEGER NOT NULL DEFAULT 0 CHECK (mark_count >= 0),
    PRIMARY KEY (workspace_id, source_path),
    CHECK ((lane IS 'declared') = (source_name IS NOT NULL)),
    CHECK (lane IS 'declared' OR selected_as IS NULL),
    CHECK ((pending IS NULL) = (queued_at IS NULL)),
    CHECK ((stored_lane IS 'declared') = (stored_source_name IS NOT NULL)),
    CHECK ((passage_count IS NULL) = (stored_fingerprint IS NULL)
           AND (passage_count IS NULL) = (stored_reader IS NULL)
           AND (passage_count IS NULL) = (stored_lane IS NULL)
           AND (passage_count IS NOT NULL OR (stored_parser_options IS NULL AND notes IS NULL))),
    CHECK ((verdict IS NULL) = (reason IS NULL) AND (verdict IS NULL) = (verdict_reader IS NULL)),
    CHECK (verdict IS NOT NULL OR passage_count IS NULL),
    CHECK (verdict IS NOT 'indexed' OR (passage_count IS NOT NULL AND verdict_fingerprint IS stored_fingerprint)),
    CHECK (verdict IS NOT 'left_out' OR passage_count IS NULL),
    CHECK ((verdict_at IS NULL) = (verdict_size IS NULL) AND (verdict_at IS NULL) = (verdict_mtime_ns IS NULL)
           AND (verdict IS NOT NULL OR verdict_at IS NULL) AND (recheck = 0 OR verdict_at IS NOT NULL)),
    CHECK ((attempt_cause IS NULL) = (attempt_count IS NULL) AND (attempt_cause IS NULL) = (attempted_at IS NULL)
           AND (attempt_cause IS NOT NULL OR (attempt_fingerprint IS NULL AND attempt_reader IS NULL
                                              AND attempt_crashes IS NULL AND next_attempt_at IS NULL))),
    CHECK ((observed_at IS NULL) = (observed_size IS NULL) AND (observed_at IS NULL) = (observed_mtime_ns IS NULL)
           AND (observed_at IS NULL) = (observed_locality IS NULL))
) WITHOUT ROWID
"""

@dataclass(frozen=True)
class ListingHistory:
    """Stored folder failure times, inaccessible subtrees, undecided paths and their prior selection spellings."""

    since: dict[str, str]
    inaccessible: frozenset[str]
    unresolved: frozenset[str]
    # A held row's old selection spelling when its declaration has since moved or been removed.
    selected_paths: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, raw: str) -> ListingHistory:
        value = json.loads(raw)
        return cls(value['since'], frozenset(value['inaccessible']), frozenset(value['unresolved']),
                   value['selected_paths'])

    def dump(self) -> str:
        return json.dumps(dict(since=self.since, inaccessible=sorted(self.inaccessible),
                               unresolved=sorted(self.unresolved), selected_paths=self.selected_paths),
                          separators=(',', ':'), sort_keys=True)


_EMPTY_LISTING = ListingHistory({}, frozenset(), frozenset()).dump()


LEDGER_WORKSPACES_DDL = f"""
CREATE TABLE IF NOT EXISTS ledger_workspaces (
    workspace_id        TEXT PRIMARY KEY CHECK (length(workspace_id) > 0),
    policy_sha256       TEXT CHECK ({_digest('policy_sha256')}),
    ignore_files        TEXT NOT NULL,
    walk_complete       INTEGER NOT NULL CHECK (walk_complete IN (0, 1)),
    walk_error          TEXT,
    pruned_folders      TEXT NOT NULL DEFAULT '[]',
    unlisted_folders    TEXT NOT NULL DEFAULT '{_EMPTY_LISTING}',
    last_sweep_at       TEXT,
    last_full_check_at  TEXT,
    sweep_requested     INTEGER NOT NULL DEFAULT 0,
    sweep_covered       INTEGER NOT NULL DEFAULT 0,
    sweep_owed_since    TEXT,
    sweep_owed_reason   TEXT,
    policy_owed         TEXT CHECK ({_digest('policy_owed')}),
    membership_epoch    INTEGER NOT NULL DEFAULT 0 CHECK (membership_epoch >= 0),
    declared_anchors    TEXT NOT NULL DEFAULT '{{}}' CHECK (json_type(declared_anchors) = 'object'),
    CHECK (sweep_covered >= 0 AND sweep_covered <= sweep_requested),
    CHECK ((sweep_owed_since IS NULL) = (sweep_owed_reason IS NULL)
           AND (sweep_owed_since IS NULL) = (sweep_covered = sweep_requested))
) WITHOUT ROWID
"""

# The files waiting for something, in path order, found without reading the others.
LEDGER_PENDING_DDL = """
CREATE INDEX IF NOT EXISTS ledger_files_pending ON ledger_files (workspace_id, source_path)
WHERE pending IS NOT NULL
"""

FILE_LEDGER_DDL = (LEDGER_FILES_DDL, LEDGER_WORKSPACES_DDL, LEDGER_PENDING_DDL)


@dataclass(frozen=True)
class LedgerFile:
    """One eligible file's row. The stored-passages fields are empty unless passages are stored for it.

    The verdict stamp is the file's size, modified time and identity when the verdict was reached, and when:
    for an indexed file, the read its stored passages came from. The observed fields are the latest look at the
    file, which a sweep compares with that stamp.
    """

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
    verdict_size: int | None = None
    verdict_mtime_ns: int | None = None
    verdict_identity: str | None = None
    verdict_at: str | None = None
    # Read so close to the file's own modified time that a same-size edit could hide: fingerprint it once more.
    recheck: bool = False
    attempt_cause: str | None = None
    attempt_fingerprint: str | None = None
    attempt_reader: str | None = None
    attempt_count: int | None = None
    attempted_at: str | None = None
    attempt_crashes: int | None = None
    next_attempt_at: str | None = None
    observed_size: int | None = None
    observed_mtime_ns: int | None = None
    observed_identity: str | None = None
    observed_locality: str | None = None
    observed_at: str | None = None
    # When the file was first seen waiting to be read; kept across restarts and retries.
    queued_at: str | None = None
    # A declared file's path below its owner's folder as the owner's last walk reached it, links included; empty when
    # the declaration names the file itself, and unknown until a walk records it.
    selected_as: str | None = None
    selectors: str = '[]'
    # What the file is owed while it waits: ``read``, its turn with the ingestion step; ``withdraw``, a loss a
    # complete look proved; ``confirm``, a loss that needs such a look before it is applied; ``held``, a loss a
    # data-loss guard holds until sync.
    pending: str | None = None
    # How many times the file was marked, so a read can tell a mark made while it ran from the one it answered.
    mark_count: int = 0

    @property
    def latest_fingerprint(self) -> str | None:
        """The last complete read, including one whose parser failed after capture."""
        return self.attempt_fingerprint or self.verdict_fingerprint


@dataclass(frozen=True)
class LedgerWorkspace:
    """What a workspace's last walk was made under, and the work it still owes.

    ``pruned_folders`` is a JSON list of the folders its rules pruned; ``unlisted_folders`` stores ListingHistory.
    Each request for a sweep, from lost events or
    a publication, advances ``sweep_requested``; ``sweep_covered`` is the latest request a complete sweep answered,
    and while any request is unanswered the workspace keeps the cause and time that began the wait. A policy whose
    change could not be applied stays owed. ``membership_epoch`` advances with each sweep or policy pass that writes,
    so one that another overtook while it walked writes nothing.
    """

    workspace_id: str
    policy_sha256: str | None
    ignore_files: str
    walk_complete: bool
    walk_error: str | None = None
    pruned_folders: str = '[]'
    unlisted_folders: str = _EMPTY_LISTING
    last_sweep_at: str | None = None
    last_full_check_at: str | None = None
    sweep_requested: int = 0
    sweep_covered: int = 0
    sweep_owed_since: str | None = None
    sweep_owed_reason: str | None = None
    policy_owed: str | None = None
    membership_epoch: int = 0
    declared_anchors: str = '{}'

    @cached_property
    def listing(self) -> ListingHistory:
        return ListingHistory.load(self.unlisted_folders)

    def has_applied(self, policy_sha256: str) -> bool:
        """Whether the workspace holds what this policy asks for, with no policy pass still owed."""
        return self.policy_sha256 == policy_sha256 and self.policy_owed is None

    @cached_property
    def anchors(self) -> dict:
        return json.loads(self.declared_anchors)

    def selection_path(self, row: LedgerFile) -> str | None:
        """Where the last decided owner actually saw this row, even if its declaration has since moved."""
        if row.source_path in self.listing.selected_paths:
            return self.listing.selected_paths[row.source_path]
        if row.selected_as is not None and row.source_name in self.anchors:
            return (Path(self.anchors[row.source_name][0]) / row.selected_as).as_posix()
        return None


@dataclass(frozen=True)
class RecordedMembership:
    """Prior file states and selection evidence for one workspace. Older passages can name several declarations."""

    rows: dict[str, LedgerFile]
    workspace: LedgerWorkspace | None
    other_declarations: dict[str, set[str]] = field(default_factory=dict)

    def selected_path(self, key: str) -> str | None:
        row = self.rows.get(key)
        return self.workspace.selection_path(row) if self.workspace and row else None

    def selected_by(self, key: str, name: str) -> bool:
        row = self.rows.get(key)
        return bool(row and row.lane == 'declared' and row.source_name == name) or name in self.other_declarations.get(key, ())


_FILE_COLUMNS = tuple(field.name for field in fields(LedgerFile))
# The survey walks every row. A tuple view gives it named fields without constructing a
# frozen record for every unchanged file. Only rows retained by callers become LedgerFiles.
_ScanRow = namedtuple('_ScanRow', _FILE_COLUMNS)
_RECHECK = _FILE_COLUMNS.index('recheck')
_WORKSPACE_COLUMNS = tuple(field.name for field in fields(LedgerWorkspace))
# What a row can be owed for a loss: proven, waiting for a look that can prove it, or held by a guard.
LOSS_PENDING = frozenset({'withdraw', 'confirm', 'held'})

# An early publication has the approved roster, with the unread files still queued.
# Listing the workspace during recovery does not finish those reads.
INITIAL_INDEXING = 'initial workspace indexing'
_INITIAL_READ = """f.pending = 'read' AND f.queued_at = w.sweep_owed_since
                   AND f.verdict IS NULL AND f.attempt_cause IS NULL"""
# Nobody can say when such a file can be read, so it does not keep the first indexing open.
_IN_UNLISTED_FOLDER = """EXISTS (SELECT 1 FROM json_each(w.unlisted_folders, '$.inaccessible') d
                                    WHERE substr(f.source_path, 1, length(d.value) + 1) = d.value || '/')"""


def initial_indexing(conn, workspace_ids, *, only_initial_reads: bool = False) -> bool:
    """Does this selection still have unread files from the first publication, in folders that can be listed?

    The initial roster and its sweep request share one timestamp. A mark
    preserves that first queue time, so later additions cannot revive it.
    A retry can keep publishing one file at a time only when the workspace
    has no other pending work, including changes to already searchable files.
    """
    if not workspace_ids:
        return False
    other_work = f"""
          AND NOT EXISTS (SELECT 1 FROM ledger_files f INDEXED BY ledger_files_pending
                          WHERE f.workspace_id = w.workspace_id AND f.pending IS NOT NULL
                            AND NOT ({_INITIAL_READ}))""" if only_initial_reads else ''
    return conn.execute(f"""
        SELECT 1 FROM ledger_workspaces w
        WHERE w.workspace_id IN (SELECT value FROM json_each(?)) AND w.sweep_owed_reason = ?
          AND EXISTS (SELECT 1 FROM ledger_files f INDEXED BY ledger_files_pending
                      WHERE f.workspace_id = w.workspace_id AND f.pending IS NOT NULL
                        AND {_INITIAL_READ} AND NOT {_IN_UNLISTED_FOLDER})
          {other_work}
        LIMIT 1
    """, (json.dumps(list(workspace_ids)), INITIAL_INDEXING)).fetchone() is not None


def init_file_ledger(conn) -> None:
    for statement in FILE_LEDGER_DDL:
        conn.execute(statement)


def file_ledger_faults(conn) -> list[str]:
    """The ledger tables or index whose stored layout differs from this runtime's."""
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


def declared_neighbors(conn, workspace_id: str, folder: str, *, limit: int) -> list[tuple[str, str, str | None]]:
    """The path, declaration and spelling of each declared file among the first ``limit`` below ``folder``.

    A file owed a loss is left out: its declaration may no longer take it."""
    bounds = (f'{folder}/', f'{folder}0') if folder else ('', '\U0010ffff')
    return [(path, name, spelling) for path, name, spelling, pending in conn.execute(
        'SELECT source_path, source_name, selected_as, pending FROM ledger_files WHERE workspace_id = ? '
        'AND source_path > ? AND source_path < ? ORDER BY source_path LIMIT ?', (workspace_id, *bounds, limit),
    ) if name is not None and pending not in LOSS_PENDING]


def delete_file(conn, workspace_id: str, source_path: str) -> None:
    conn.execute('DELETE FROM ledger_files WHERE workspace_id = ? AND source_path = ?', (workspace_id, source_path))


def add_files(conn, rows) -> None:
    """Add rows for files the ledger does not hold yet, inside the caller's transaction; a row already there stays."""
    placeholders = ', '.join('?' for _ in _FILE_COLUMNS)
    conn.executemany(
        f"INSERT OR IGNORE INTO ledger_files ({', '.join(_FILE_COLUMNS)}) VALUES ({placeholders})",
        [astuple(row) for row in rows],
    )


def mark(conn, workspace_id: str, marks, queued_at: str) -> None:
    """Record what each file is owed, inside the caller's transaction, touching nothing else. ``marks`` maps each
    path to what it is owed, or to None when it is owed nothing; a waiting file keeps its first-seen time."""
    conn.executemany(
        'UPDATE ledger_files SET pending = ?, queued_at = CASE WHEN ? IS NULL THEN NULL '
        'ELSE COALESCE(queued_at, ?) END, mark_count = mark_count + (? IS NOT NULL) '
        'WHERE workspace_id = ? AND source_path = ?',
        [(pending, pending, queued_at, pending, workspace_id, path) for path, pending in marks.items()],
    )


def wake(conn, workspace_id: str, source_paths, at: str) -> None:
    """Make failed reads whose files changed due at ``at``, inside the caller's transaction."""
    conn.executemany(
        'UPDATE ledger_files SET next_attempt_at = ? WHERE workspace_id = ? AND source_path = ?',
        [(at, workspace_id, path) for path in source_paths],
    )


def move_files(conn, workspace_id: str, owners) -> None:
    """Give files their lane, owner and the path the owner's walk reached them by, inside the caller's transaction;
    what their stored passages were built under stays, so they keep serving until the ingestion step reads them
    again. Each path also keeps every declaration selecting it in stanza order."""
    conn.executemany(
        'UPDATE ledger_files SET lane = ?, source_name = ?, selected_as = ?, selectors = ? '
        'WHERE workspace_id = ? AND source_path = ?',
        [(*selection, workspace_id, path) for path, selection in owners.items()],
    )


def settle_recheck(conn, workspace_id: str, source_path: str, fingerprint: str | None) -> None:
    """Clear a file's recheck mark while its verdict still rests on ``fingerprint``, inside the caller's
    transaction."""
    conn.execute(
        'UPDATE ledger_files SET recheck = 0 '
        'WHERE workspace_id = ? AND source_path = ? AND verdict_fingerprint IS ?',
        (workspace_id, source_path, fingerprint),
    )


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


def file_record(row) -> LedgerFile:
    values = list(row)
    values[_RECHECK] = bool(values[_RECHECK])
    return LedgerFile(*values)


def iter_files(conn, workspace_id: str) -> Iterator[_ScanRow]:
    """Stream one snapshot of the workspace's ledger in path order."""
    cursor = conn.execute(
        f"SELECT {', '.join(_FILE_COLUMNS)} FROM ledger_files WHERE workspace_id = ? ORDER BY source_path",
        (workspace_id,),
    )
    try:
        yield from map(_ScanRow._make, cursor)
    finally:
        cursor.close()


def read_files(conn, workspace_id: str) -> dict[str, LedgerFile]:
    """A workspace's rows by path, for callers that need random access to a whole snapshot."""
    return {row.source_path: file_record(row) for row in iter_files(conn, workspace_id)}


def count_files(conn, workspace_id: str, source_name: str | None = None) -> int:
    """How many files the ledger holds of the workspace, or of the declaration ``source_name`` in it."""
    declared = " AND lane = 'declared' AND source_name = ?" if source_name is not None else ''
    return int(conn.execute(f'SELECT count(*) FROM ledger_files WHERE workspace_id = ?{declared}',
                            (workspace_id, *(() if source_name is None else (source_name,)))).fetchone()[0])


def unmarked_files(conn, workspace_id: str, source_name: str | None = None, *, limit: int) -> list[str]:
    """Up to ``limit`` files of the workspace, or of the declaration ``source_name`` in it, that are owed nothing."""
    declared = " AND lane = 'declared' AND source_name = ?" if source_name is not None else ''
    return [str(row[0]) for row in conn.execute(
        f'SELECT source_path FROM ledger_files WHERE workspace_id = ? AND pending IS NULL{declared} LIMIT ?',
        (workspace_id, *(() if source_name is None else (source_name,)), limit))]


_DUE = ("(pending = 'withdraw' OR (pending = 'read' AND "
        "(next_attempt_at IS NULL OR julianday(next_attempt_at) <= julianday(?))))")
_PAGE_SIZE = 32


def first_queued_read(conn, workspace_id: str, now: str) -> str | None:
    """A runnable read already in the ledger before a scheduled listing begins."""
    row = conn.execute(
        f"SELECT source_path FROM ledger_files WHERE workspace_id=? AND pending='read' AND {_DUE} "
        "ORDER BY source_path LIMIT 1", (workspace_id, now)).fetchone()
    return row[0] if row else None


def pending_work(conn, workspace_id: str, now: str) -> str | None:
    """``due`` when a file's turn can run at ``now``, ``waiting`` when every pending file must wait, else None."""
    pending, due = conn.execute(
        f'SELECT COUNT(*), COALESCE(MAX({_DUE}), 0) FROM ledger_files INDEXED BY ledger_files_pending '
        'WHERE workspace_id = ? AND pending IS NOT NULL', (now, workspace_id)).fetchone()
    return 'due' if due else 'waiting' if pending else None


def due_files(conn, workspace_id: str, now: str) -> Iterator[list[str]]:
    """Yield the runnable keys from each page of pending files, in path order.

    A page of held or retry-delayed files yields no keys. Each query seeks past the last path examined,
    even if it kept its mark. Finish the query before giving a caller the page so file commits can run.
    """
    after = ''
    while (page := due_page(conn, workspace_id, now, after=after)) is not None:
        keys, after = page
        yield keys
        if after is None:
            return


def _pending_page(conn, workspace_id: str, now: str, after: str):
    rows = conn.execute(
        f"SELECT source_path, pending, {_DUE} FROM ledger_files INDEXED BY ledger_files_pending "
        "WHERE workspace_id = ? AND source_path > ? AND pending IS NOT NULL ORDER BY source_path LIMIT ?",
        (now, workspace_id, after, _PAGE_SIZE),
    ).fetchall()
    return rows, rows[-1][0] if len(rows) == _PAGE_SIZE else None


def due_page(conn, workspace_id: str, now: str, *, after: str) -> tuple[list[str], str | None] | None:
    """Read one page without retaining the connection. The cursor is the last examined path on a full page."""
    rows, following = _pending_page(conn, workspace_id, now, after)
    if not rows:
        return None
    return [key for key, _, runnable in rows if runnable], following


class TurnPages:
    """Read new passages before withdrawing the last copy of text that can lend them a vector.

    Both passes seek in key order. Each page can use a fresh writer lease.
    """

    def __init__(self):
        self.after: str | None = ''
        self._first_loss: str | None = None
        self._withdrawing = False

    def next_page(self, conn, workspace_id: str, now: str) -> list[str] | None:
        rows, following = _pending_page(conn, workspace_id, now, self.after)
        keys = []
        for key, pending, runnable in rows:
            if not runnable:
                continue
            if (pending == 'withdraw') == self._withdrawing:
                keys.append(key)
            elif not self._withdrawing and self._first_loss is None:
                self._first_loss = self.after
        self.after = following
        if self.after is None and self._first_loss is not None:
            self._withdrawing = True
            self.after, self._first_loss = self._first_loss, None
        return keys if rows else None


def read_file(conn, workspace_id: str, source_path: str, *, due_at: str | None = None) -> LedgerFile | None:
    """One file's row, read by its key, optionally only if its turn is due."""
    due = '' if due_at is None else f' AND {_DUE}'
    row = conn.execute(
        f"SELECT {', '.join(_FILE_COLUMNS)} FROM ledger_files WHERE workspace_id = ? AND source_path = ?{due}",
        (workspace_id, source_path) if due_at is None else (workspace_id, source_path, due_at),
    ).fetchone()
    return None if row is None else file_record(row)


def passage_faults(conn):
    """Compare searchable passages with each file's stored owner and count in the same database snapshot."""
    rows = conn.execute("""
        WITH actual AS (
            SELECT c.workspace_id, c.source_path, COUNT(*) AS n,
                   MAX(c.origin IS NOT f.stored_lane
                       OR c.source IS NOT COALESCE(f.stored_source_name, 'discovered')
                       OR (c.origin = 'discovered' AND c.origin_subtype IS NOT 'convention')) AS wrong_owner
            FROM chunks c LEFT JOIN ledger_files f USING (workspace_id, source_path)
            WHERE c.memory_id IS NULL GROUP BY c.workspace_id, c.source_path
        )
        SELECT workspace_id, source_path, COALESCE(n, 0), COALESCE(passage_count, 0), wrong_owner
        FROM actual FULL JOIN ledger_files USING (workspace_id, source_path)
        WHERE COALESCE(n, 0) != COALESCE(passage_count, 0) OR wrong_owner
    """)
    for workspace_id, key, count, recorded, wrong_owner in rows:
        if count != recorded:
            yield f'{workspace_id}: {key} has {count} passages, its row records {recorded}'
        elif wrong_owner:
            yield f'{workspace_id}: {key} has passages built under another owner than its row records'


_FILE_STATE = """CASE WHEN verdict IS NULL THEN 'not_indexed_yet'
                      WHEN verdict = 'indexed' AND attempt_cause IS NOT NULL THEN 'out_of_date'
                      ELSE verdict END"""
_LISTED_FILE = "needs_attention OR state != 'indexed' OR pending = 'held' OR partial OR recovered"
_EMPTY_FILE = "verdict IS 'left_out' AND reason IS 'empty'"
_SINCE = 'COALESCE(queued_at, attempted_at, verdict_at, observed_at)'
_FIXABLE = "state = 'left_out' AND reason IN (SELECT value FROM json_each(?))"
_OVERDUE = ("(state IN ('out_of_date', 'not_indexed_yet') OR (state = 'indexed' AND pending = 'read')) "
            "AND julianday(since) < julianday(?)")


def _overdue(paused_suffixes):
    if not paused_suffixes:
        return _OVERDUE
    # A queued native read without a file failure is covered by the installation finding. A suffix
    # needs a basename before it: e.g. the dotfile 'folder/.pdf' has no PDF suffix.
    return _OVERDUE + """ AND NOT (pending IS 'read' AND attempt_cause IS NULL AND EXISTS (
        SELECT 1 FROM json_each(?) WHERE substr(lower(source_path), -length(value)) = value
        AND substr(rtrim(substr('/' || source_path, 1, length(source_path) + 1 - length(value)), '.'), -1) != '/'))"""


def empty_file_count(conn, workspace_id: str) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM ledger_files WHERE workspace_id=? AND {_EMPTY_FILE}",
                        (workspace_id,)).fetchone()[0]


def folder_decisions(conn, workspace_ids, *, overdue_before: str) -> list[dict]:
    query = """SELECT j.key, j.value, julianday(j.value) < julianday(?)
               FROM ledger_workspaces w, json_each(w.unlisted_folders, '$.since') j
               WHERE w.workspace_id IN (SELECT value FROM json_each(?))"""
    params = [overdue_before, json.dumps(workspace_ids)]
    return [dict(kind='folder', source_path=path, since=since, needs_attention=bool(overdue))
            for path, since, overdue in conn.execute(query, params)]


def file_warning_counts(conn, workspace_ids, *, fixable_reasons, overdue_before: str, paused_suffixes=()) -> dict[str, int]:
    """Count every actionable file in the served ledger, independent of the display limit."""
    fixable, overdue = conn.execute(f"""
        WITH decisions AS (SELECT {_FILE_STATE} AS state, source_path, pending, attempt_cause, reason, {_SINCE} AS since FROM ledger_files
                           WHERE workspace_id IN (SELECT value FROM json_each(?)))
        SELECT COUNT(*) FILTER (WHERE {_FIXABLE}), COUNT(*) FILTER (WHERE {_overdue(paused_suffixes)}) FROM decisions
    """, [json.dumps(workspace_ids), json.dumps(fixable_reasons), overdue_before] +
         ([json.dumps(paused_suffixes)] if paused_suffixes else [])).fetchone()
    return dict(fixable_files=fixable, overdue_files=overdue)


def file_state_counts(conn, workspace_ids) -> dict[str, dict | None]:
    """Count states for the requested workspaces, including those with no searchable passages."""
    query = f"""SELECT w.workspace_id, {_FILE_STATE} AS state, COUNT(f.source_path)
                FROM ledger_workspaces w LEFT JOIN ledger_files f USING(workspace_id)
                WHERE w.workspace_id IN (SELECT value FROM json_each(?))
                GROUP BY w.workspace_id, state"""
    counts = dict.fromkeys(workspace_ids)
    for scope, state, files in conn.execute(query, (json.dumps(list(counts)),)):
        if counts[scope] is None:
            counts[scope] = dict(indexed=0, out_of_date=0, not_indexed_yet=0, left_out=0)
        counts[scope][state] = files
    return counts


def file_decisions(conn, workspace_id: str, *, source_path: str | None, attention_limit: int | None,
                   fixable_reasons: tuple[str, ...], overdue_before: str, paused_suffixes=()) -> list[dict]:
    """Read stored states. Bounded rows carry the size of the full selection and put warnings first."""
    query = f"""WITH decisions AS (
        SELECT source_path, lane, source_name, verdict, reason, detail, notes, pending, attempt_cause,
               passage_count, queued_at, {_SINCE} AS since,
               {_FILE_STATE} AS state,
               (json_array_length(notes, '$.omissions') > 0
                OR notes ->> '$.skipped_records' > 0 OR notes ->> '$.malformed_records' > 0
                OR notes ->> '$.partial' NOT IN (0, '')) AS partial,
               (notes ->> '$.recovered' NOT IN (0, '')) AS recovered
        FROM ledger_files WHERE workspace_id=?"""
    params = [workspace_id]
    if source_path is not None:
        query += ' AND source_path=?'
        params.append(source_path)
    counting = 'COUNT(*) OVER () AS listing_size,' if attention_limit is not None else ''
    query += f""")
        SELECT decisions.*, {counting}
               (({_FIXABLE}) OR ({_overdue(paused_suffixes)})) AS needs_attention
        FROM decisions"""
    params.extend((json.dumps(fixable_reasons), overdue_before))
    if paused_suffixes:
        params.append(json.dumps(paused_suffixes))
    if attention_limit is not None:
        # A capped list feeds the workspace warning too. Neutral rows must never hide its last warning.
        query += f" WHERE ({_LISTED_FILE}) AND NOT ({_EMPTY_FILE}) ORDER BY needs_attention DESC, source_path LIMIT ?"
        params.append(attention_limit)
    else:
        query += ' ORDER BY source_path'
    return [dict(row, needs_attention=bool(row['needs_attention'])) for row in conn.execute(query, params)]


def read_workspace(conn, workspace_id: str) -> LedgerWorkspace | None:
    row = conn.execute(
        f"SELECT {', '.join(_WORKSPACE_COLUMNS)} FROM ledger_workspaces WHERE workspace_id = ?", (workspace_id,),
    ).fetchone()
    if row is None:
        return None
    values = tuple(row)
    return LedgerWorkspace(*values[:3], bool(values[3]), *values[4:])


# What a file's row says the index holds and owes for it; attempts, observations, counters and times are left out.
_MEMBERSHIP_FILE = ('lane', 'source_name', 'selected_as', 'selectors', 'stored_fingerprint', 'stored_reader', 'stored_lane',
                    'stored_source_name', 'stored_parser_options', 'passage_count', 'verdict', 'reason',
                    'verdict_fingerprint', 'verdict_reader', 'pending')


def membership(conn, workspace_id: str | None = None) -> Iterator[str]:
    """The ledger's membership as a strictly increasing stream, of every workspace or of one: one item per file
    row, in workspace and path order, then one per workspace record.

    A file's item names its owner and spelling, its verdict, what its stored passages were built under and what it
    is owed; a workspace's item its policy, any policy it owes, its ignore files, and the folders its last walk
    could not list. Counters and times are left out.
    """
    where = ' WHERE workspace_id = ?' if workspace_id is not None else ''
    bound = (workspace_id,) if workspace_id is not None else ()
    for row in conn.execute(f"SELECT workspace_id, source_path, {', '.join(_MEMBERSHIP_FILE)} FROM ledger_files"
                            f'{where} ORDER BY workspace_id, source_path', bound):
        values = tuple(row)
        yield f'file:{values[0]}\x00{values[1]}\x00{json.dumps(values[2:], ensure_ascii=False, separators=(",", ":"))}'
    for row in conn.execute('SELECT workspace_id, policy_sha256, policy_owed, ignore_files, walk_complete, '
                            f'unlisted_folders, declared_anchors FROM ledger_workspaces{where} ORDER BY workspace_id', bound):
        values = tuple(row)
        listing = ListingHistory.load(values[5])
        payload = [*values[1:4], bool(values[4]), sorted(listing.since), json.loads(values[6]),
                   sorted(listing.inaccessible), sorted(listing.unresolved), listing.selected_paths]
        yield f'workspace:{values[0]}\x00{json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))}'


def file_rows_sha256(conn, workspace_id: str) -> str:
    """Bind every field of the workspace's file rows, including unfinished work."""
    digest = hashlib.sha256()
    rows = conn.execute('SELECT * FROM ledger_files WHERE workspace_id = ? ORDER BY source_path', (workspace_id,))
    _hash_rows(digest, 'ledger_files', rows)
    return digest.hexdigest()


def _hash_rows(digest, table, rows) -> None:
    for row in rows:
        digest.update(json.dumps([table, *tuple(row)], ensure_ascii=False, separators=(',', ':')).encode())
        digest.update(b'\n')


def contents_sha256(conn) -> str:
    """A digest of every field of every file row and workspace record, in key order: with the counters, times,
    attempts and deadlines that ``membership`` leaves out."""
    digest = hashlib.sha256()
    for table, order in (('ledger_files', 'workspace_id, source_path'), ('ledger_workspaces', 'workspace_id')):
        _hash_rows(digest, table, conn.execute(f'SELECT * FROM {table} ORDER BY {order}'))
    return digest.hexdigest()


__all__ = [
    'FILE_LEDGER_DDL',
    'INITIAL_INDEXING',
    'LOSS_PENDING',
    'LedgerFile',
    'LedgerWorkspace',
    'ListingHistory',
    'TurnPages',
    'add_files',
    'clear_workspace',
    'contents_sha256',
    'count_files',
    'delete_file',
    'due_files',
    'due_page',
    'file_record',
    'first_queued_read',
    'iter_files',
    'file_ledger_faults',
    'init_file_ledger',
    'initial_indexing',
    'mark',
    'file_decisions',
    'empty_file_count',
    'file_warning_counts',
    'folder_decisions',
    'file_state_counts',
    'file_rows_sha256',
    'membership',
    'passage_faults',
    'move_files',
    'read_file',
    'read_files',
    'read_workspace',
    'settle_recheck',
    'unmarked_files',
    'wake',
    'write_files',
    'write_workspace',
]
