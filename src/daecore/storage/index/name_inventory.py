"""Encrypted, rebuildable file-name observations, separate from search rows.

Short cache transactions may survive an interrupted scan. Only a completed
scan exposes an inventory to history consumers; cached partial work never
proves that a name disappeared.
"""
from __future__ import annotations

import json
import math
import re
import uuid
import zlib
from dataclasses import dataclass

from daecore.name_coverage import NameCoverage
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.sqlite_identity import sql_contract_tokens

_MAX_TOKEN_BYTES = 4 * 1024 * 1024
NAME_INVENTORY_DDL = (
    """CREATE TABLE IF NOT EXISTS name_scans (
        workspace_id TEXT PRIMARY KEY, scan_id TEXT NOT NULL, boot_id TEXT NOT NULL,
        policy_hash TEXT NOT NULL, root_identity TEXT NOT NULL,
        started_at REAL NOT NULL CHECK (started_at >= 0),
        finished_at REAL CHECK (finished_at >= started_at),
        complete INTEGER NOT NULL CHECK (complete IN (0, 1)),
        coverage_hash TEXT, coverage TEXT CHECK (coverage IS NULL OR json_valid(coverage)),
        error TEXT, files_seen INTEGER NOT NULL DEFAULT 0,
        files_read INTEGER NOT NULL DEFAULT 0,
        CHECK (complete = 0 OR (finished_at IS NOT NULL AND coverage_hash IS NOT NULL AND error IS NULL))
    )""",
    """CREATE TABLE IF NOT EXISTS name_files (
        workspace_id TEXT NOT NULL REFERENCES name_scans(workspace_id) ON DELETE CASCADE,
        path TEXT NOT NULL, scan_id TEXT NOT NULL, signature TEXT NOT NULL,
        code_state TEXT NOT NULL CHECK (code_state IN ('tokens', 'not_code', 'oversized', 'binary')),
        content_digest TEXT, tokens BLOB NOT NULL,
        PRIMARY KEY(workspace_id, path)
    ) WITHOUT ROWID""",
)


def init_name_inventory(conn) -> None:
    for statement in NAME_INVENTORY_DDL:
        conn.execute(statement)


def name_inventory_faults(conn) -> list[str]:
    faults = []
    for statement in NAME_INVENTORY_DDL:
        name = re.search(r'EXISTS (\w+)', statement).group(1)
        row = conn.execute('SELECT sql FROM sqlite_master WHERE name=?', (name,)).fetchone()
        expected = statement.replace(' IF NOT EXISTS', '')
        if row is None or sql_contract_tokens(row[0]) != sql_contract_tokens(expected):
            faults.append(name)
    return faults


def encode_tokens(tokens) -> bytes:
    data = json.dumps(sorted(set(tokens)), ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    if len(data) > _MAX_TOKEN_BYTES:
        raise ValueError('name inventory tokens exceed their byte limit')
    return zlib.compress(data)


EMPTY_TOKENS = encode_tokens(())


def _decompressed(data: bytes) -> bytes:
    decoder = zlib.decompressobj()
    raw = decoder.decompress(data, _MAX_TOKEN_BYTES + 1)
    whole = decoder.eof and not decoder.unused_data
    if not whole or len(raw) > _MAX_TOKEN_BYTES:
        raise ValueError('name inventory tokens are incomplete or oversized')
    return raw


def decode_tokens(data: bytes) -> tuple[str, ...]:
    tokens = json.loads(_decompressed(data))
    if not isinstance(tokens, list) or not all(isinstance(item, str) and item for item in tokens):
        raise ValueError('name inventory tokens are invalid')
    return tuple(tokens)


@dataclass(frozen=True, slots=True)
class InventoryFile:
    path: str
    signature: str
    code_state: str
    content_digest: str | None
    tokens: bytes


@dataclass(frozen=True, slots=True)
class NameScan:
    workspace_id: str
    scan_id: str
    boot_id: str
    policy_hash: str
    root_identity: str
    started_at: float
    finished_at: float | None
    complete: bool
    coverage_hash: str | None
    error: str | None
    files_seen: int
    files_read: int
    coverage: NameCoverage | None = None


def read_scan(conn, workspace_id: str) -> NameScan | None:
    row = conn.execute('SELECT workspace_id,scan_id,boot_id,policy_hash,root_identity,started_at,finished_at,'
                       'complete,coverage_hash,error,files_seen,files_read,coverage FROM name_scans WHERE workspace_id=?',
                       (workspace_id,)).fetchone()
    return None if row is None else NameScan(*row[:7], bool(row[7]), *row[8:12],
                                            None if row[12] is None else NameCoverage.decode(row[12], row[8]))


def remove_workspace_inventory(conn, workspace_id: str) -> None:
    """Withdraw one derived inventory in the caller's publication transaction."""
    require_operation_authority(Authority.INDEX_GENERATION, Effect.REPLACE)
    conn.execute('DELETE FROM name_scans WHERE workspace_id=?', (workspace_id,))


def _inventory_rows(conn, scan, columns):
    if not conn.in_transaction:
        raise ValueError('name inventory reads require one transaction snapshot')
    if not scan.complete or read_scan(conn, scan.workspace_id) != scan:
        raise ValueError('name inventory scan is incomplete or changed')
    return conn.execute(f'SELECT {columns} FROM name_files '
                        'WHERE workspace_id=? AND scan_id=? ORDER BY path', (scan.workspace_id, scan.scan_id))


def inventory_files(conn, scan: NameScan):
    """Read files from a completed scan in the caller's single read snapshot."""
    for row in _inventory_rows(conn, scan, 'path,signature,code_state,content_digest,tokens'):
        yield InventoryFile(*row)


def _path_page(conn, scan: NameScan, after: str | None, size: int) -> list:
    """The scan's paths after ``after`` with their signatures, read in a transaction of their own."""
    conn.execute('BEGIN')
    try:
        current = conn.execute('SELECT scan_id FROM name_scans WHERE workspace_id=? AND complete=1',
                               (scan.workspace_id,)).fetchone()
        if current is None or current[0] != scan.scan_id:
            raise ValueError('name inventory scan is incomplete or changed')
        beyond, resume = (' AND path>?', (after,)) if after is not None else ('', ())
        return conn.execute(f'SELECT path,signature FROM name_files WHERE workspace_id=? AND scan_id=?{beyond} '
                            'ORDER BY path LIMIT ?', (scan.workspace_id, scan.scan_id, *resume, size)).fetchall()
    finally:
        conn.rollback()


def inventory_path_pages(conn, scan: NameScan, size: int):
    """Revisit one completed scan without pinning its write log through publication."""
    if any((not scan.complete, size <= 0, conn.in_transaction)):
        raise ValueError('inventory pages require a completed scan and their own bounded reads')
    after = None
    while rows := _path_page(conn, scan, after, size):
        yield rows
        if len(rows) < size:
            return
        after = rows[-1][0]


def inventory_signature(conn, scan: NameScan, path: str) -> str | None:
    """Look up an exact logical path within the matching snapshot."""
    if not conn.in_transaction:
        raise ValueError('name inventory reads require one transaction snapshot')
    row = conn.execute('SELECT signature FROM name_files WHERE workspace_id=? AND scan_id=? AND path=?',
                       (scan.workspace_id, scan.scan_id, path)).fetchone()
    return None if row is None else row[0]


class ScannedFiles:
    """Which files completed scans saw, within one read snapshot.

    A path is sought as written. Only a path the scan does not hold under that
    spelling falls back to a comparison without case, and the first such miss,
    or the first search by name, reads that workspace's paths once for every
    later one. No code tokens are loaded, and a stopped read keeps no partial
    answer.
    """

    _BATCH = 1024

    def __init__(self, conn) -> None:
        self._conn = conn
        self._scans: dict[str, str | None] = {}
        self._seen: dict[tuple[str, str], bool] = {}
        # Each workspace's paths by their file name without case.
        self._names: dict[str, dict[str, list[str]]] = {}

    def present(self, workspace_id: str, path: str) -> bool | None:
        """Whether the workspace's completed scan saw ``path``; None while it has none."""
        from daecore.documents.resolution import fold_path

        if (seen := self.seen(workspace_id, path)) is not False:
            return seen
        return any(fold_path(found) == fold_path(path) for found in self.named(workspace_id, path))

    def seen(self, workspace_id: str, path: str) -> bool | None:
        """Whether the workspace's completed scan saw ``path`` spelled exactly so; None while it has none.

        The code-name watch matches a written name in its case, so this, not
        ``present``, says whether it will see a file a memory names.
        """
        scan_id = self._scan(workspace_id)
        if scan_id is None:
            return None
        key = workspace_id, path
        if key not in self._seen:
            self._seen[key] = self._conn.execute(
                'SELECT 1 FROM name_files WHERE workspace_id=? AND path=? AND scan_id=?', (workspace_id, path, scan_id),
            ).fetchone() is not None
        return self._seen[key]

    def named(self, workspace_id: str, path: str) -> list[str]:
        """The paths a completed scan saw that are ``path``, or end with it after a folder, whatever their case."""
        from daecore.documents.resolution import fold_path

        if (scan_id := self._scan(workspace_id)) is None:
            return []
        if workspace_id not in self._names:
            self._names[workspace_id] = self._paths_by_name(workspace_id, scan_id)
        ending = '/' + fold_path(path)
        return [found for found in self._names[workspace_id].get(ending.rpartition('/')[2], ())
                if f'/{fold_path(found)}'.endswith(ending)]

    def _scan(self, workspace_id: str) -> str | None:
        """The workspace's completed scan."""
        if workspace_id not in self._scans:
            row = self._conn.execute('SELECT scan_id FROM name_scans WHERE workspace_id=? AND complete=1',
                                     (workspace_id,)).fetchone()
            self._scans[workspace_id] = str(row[0]) if row is not None else None
        return self._scans[workspace_id]

    def _paths_by_name(self, workspace_id: str, scan_id: str) -> dict[str, list[str]]:
        from contextlib import closing

        from daecore.documents.resolution import fold_path
        from daecore.request_deadline import check_read_budget

        names: dict[str, list[str]] = {}
        with closing(self._conn.execute('SELECT path FROM name_files WHERE workspace_id=? AND scan_id=? ORDER BY path',
                                        (workspace_id, scan_id))) as rows:
            while batch := rows.fetchmany(self._BATCH):
                check_read_budget()
                for (path,) in batch:
                    names.setdefault(fold_path(str(path)).rpartition('/')[2], []).append(str(path))
        return names


class InventoryWriter:
    """One background scan; disk work happens between bounded cache commits."""

    def __init__(self, conn, workspace_id: str, *, started_at: float, boot_id: str,
                 policy_hash: str, root_identity: str):
        require_operation_authority(Authority.INDEX_GENERATION, Effect.REPLACE)
        if conn.in_transaction:
            raise ValueError('name scan writer requires its own connection')
        if not math.isfinite(started_at) or started_at < 0:
            raise ValueError('invalid name scan start time')
        self.conn, self.workspace_id = conn, workspace_id
        self.scan_id, self.started_at = uuid.uuid4().hex, started_at
        self._pending: dict[str, InventoryFile] = {}
        with conn:
            conn.execute('INSERT INTO name_scans(workspace_id,scan_id,boot_id,policy_hash,root_identity,started_at,complete) '
                         'VALUES(?,?,?,?,?,?,0) ON CONFLICT(workspace_id) DO UPDATE SET '
                         'scan_id=excluded.scan_id,boot_id=excluded.boot_id,policy_hash=excluded.policy_hash,'
                         'root_identity=excluded.root_identity,started_at=excluded.started_at,finished_at=NULL,'
                         'complete=0,coverage_hash=NULL,coverage=NULL,error=NULL,files_seen=0,files_read=0',
                         (workspace_id, self.scan_id, boot_id, policy_hash, root_identity, started_at))

    def cached(self, path: str) -> InventoryFile | None:
        pending = self._pending.get(path)
        if pending is not None:
            return pending
        row = self.conn.execute('SELECT path,signature,code_state,content_digest,tokens FROM name_files '
                                'WHERE workspace_id=? AND path=?', (self.workspace_id, path)).fetchone()
        return None if row is None else InventoryFile(*row)

    def put(self, item: InventoryFile) -> None:
        self._pending[item.path] = item
        if len(self._pending) >= 128:
            self.flush()

    def flush(self) -> None:
        if not self._pending:
            return
        require_operation_authority(Authority.INDEX_GENERATION, Effect.REPLACE)
        with self.conn:
            self.conn.execute('BEGIN IMMEDIATE')
            current = read_scan(self.conn, self.workspace_id)
            if current is None or current.scan_id != self.scan_id:
                raise ValueError('another name scan replaced this attempt')
            self.conn.executemany('INSERT INTO name_files VALUES(?,?,?,?,?,?,?) '
                                  'ON CONFLICT(workspace_id,path) DO UPDATE SET scan_id=excluded.scan_id,'
                                  'signature=excluded.signature,code_state=excluded.code_state,'
                                  'content_digest=excluded.content_digest,tokens=excluded.tokens',
                                  [(self.workspace_id, item.path, self.scan_id, item.signature,
                                    item.code_state, item.content_digest, item.tokens) for item in self._pending.values()])
        self._pending.clear()

    def finish(self, *, finished_at: float, coverage_hash: str | None, error: str | None,
               files_read: int, coverage: NameCoverage | None = None) -> NameScan:
        self.flush()
        if not math.isfinite(finished_at) or finished_at < self.started_at:
            error, coverage_hash, finished_at = 'clock moved backwards', None, self.started_at
            coverage = None
        complete = error is None and coverage_hash is not None
        if coverage is not None and coverage.digest != coverage_hash:
            raise ValueError('name scan coverage does not match its identity')
        require_operation_authority(Authority.INDEX_GENERATION, Effect.REPLACE)
        with self.conn:
            self.conn.execute('BEGIN IMMEDIATE')
            current = read_scan(self.conn, self.workspace_id)
            if current is None or current.scan_id != self.scan_id:
                raise ValueError('another name scan replaced this attempt')
            if complete:
                self.conn.execute('DELETE FROM name_files WHERE workspace_id=? AND scan_id<>?',
                                  (self.workspace_id, self.scan_id))
            count = self.conn.execute('SELECT count(*) FROM name_files WHERE workspace_id=? AND scan_id=?',
                                      (self.workspace_id, self.scan_id)).fetchone()[0]
            self.conn.execute('UPDATE name_scans SET finished_at=?,complete=?,coverage_hash=?,coverage=?,error=?,'
                              'files_seen=?,files_read=? WHERE workspace_id=?',
                              (finished_at, int(complete), coverage_hash, None if coverage is None else coverage.encode(),
                               error, count, files_read, self.workspace_id))
        return read_scan(self.conn, self.workspace_id)


__all__ = ['init_name_inventory', 'name_inventory_faults', 'encode_tokens', 'decode_tokens', 'EMPTY_TOKENS',
           'InventoryFile', 'NameScan', 'read_scan', 'inventory_files', 'InventoryWriter', 'remove_workspace_inventory',
           'ScannedFiles', 'inventory_path_pages', 'inventory_signature']
