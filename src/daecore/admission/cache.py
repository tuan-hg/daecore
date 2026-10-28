"""Bounded persistence for exact admission decisions and prototype vectors."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from daecore.disk_capacity import free_bytes, logical_file_bytes
from daecore.paths import home
from daecore.sqlite_space import database_family_paths, observe_pages, reclaim_pages

_SCHEMA = "daecore.admission-decision-cache.v2"
_TABLE = "decisions_v2"
# Enough for several complete passes of the qualified 85k-document corpus.
# These bound a recomputable cache, not retained memory or search history.
MAX_CACHE_ENTRIES = 500_000
MAX_CACHE_BYTES = 512 * 1024 * 1024
MAX_IDLE_SECONDS = 90 * 86400
_MAX_PAYLOAD_BYTES = 16 * 1024
_MAINTENANCE_SECONDS = 15.0
_COLLECTION_SECONDS = .25
_COLLECTION_ROWS = 512
_USAGE_INTERVAL_SECONDS = 3600
MAX_PROTOTYPE_FILES = 64
MAX_PROTOTYPE_BYTES = 256 * 1024 * 1024
_MAX_PROTOTYPE_FILE_BYTES = 32 * 1024 * 1024
_PROTOTYPE_NAME = re.compile(r'[0-9a-f]{24}\.json\Z')


@dataclass(frozen=True)
class AdmissionCachedDecision:
    """A reusable semantic decision; transient fail-open outcomes are excluded."""

    verdict: Literal["admit", "reject"]
    stage: Literal["stage2", "stage3"]
    reason: str
    confidence: float
    flagged: bool


def admission_policy_fingerprint(
    *,
    student_fingerprint: str,
    prototype_fingerprint: str,
    embedder_fingerprint: str,
    sample_geometry: str,
    stage3_scoring_mode: str,
    admit_hi: float,
    excl_lo: float,
    junk_support_min: float,
) -> str:
    """Hash every model and geometry identity that can change a decision."""

    payload = {
        "schema": _SCHEMA,
        "student_fingerprint": student_fingerprint,
        "prototype_fingerprint": prototype_fingerprint,
        "embedder_fingerprint": embedder_fingerprint,
        "sample_geometry": sample_geometry,
        "stage3_scoring_mode": stage3_scoring_mode,
        "admit_hi": admit_hi,
        "excl_lo": excl_lo,
        "junk_support_min": junk_support_min,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def admission_route_fingerprint(
    policy_fingerprint: str,
    stage1_reason: str,
) -> str:
    """Bind a cached model decision to the Stage-1 route that permitted it."""

    _validate_sha256(policy_fingerprint, "admission policy")
    if not isinstance(stage1_reason, str) or not stage1_reason:
        raise ValueError("Stage-1 admission route is missing")
    payload = {
        "schema": "daecore.admission-decision-route.v1",
        "policy_fingerprint": policy_fingerprint,
        "stage1_reason": stage1_reason,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


class AdmissionDecisionCache:
    """Small SQLite cache keyed by exact file bytes and admission policy."""

    def __init__(self, path: Path | None = None, *, clock: Callable[[], float] | None = None) -> None:
        self.path = path or (home() / "admission" / "decisions.sqlite3")
        self._clock = clock or time.time
        self._schema_token: tuple[int, int, int] | None = None

    def _prepare_schema(self, conn: sqlite3.Connection) -> None:
        """Validate and prepare a newly observed cache schema once."""
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        if tables - {_TABLE}:
            raise ValueError('unrecognized admission cache schema')
        now = float(self._clock())
        if not math.isfinite(now):
            raise ValueError('admission cache clock is invalid')
        if not tables:
            conn.execute('PRAGMA auto_vacuum=INCREMENTAL')
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS decisions_v2 (
                    cache_key TEXT PRIMARY KEY,
                    input_sha256 TEXT NOT NULL,
                    policy_fingerprint TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    last_used REAL NOT NULL DEFAULT {now!r}
                ) WITHOUT ROWID
            """)
        columns = {row[1] for row in conn.execute('PRAGMA table_info(decisions_v2)')}
        current = {'cache_key', 'input_sha256', 'policy_fingerprint', 'payload_json', 'payload_sha256', 'last_used'}
        if columns != current:
            raise ValueError('unrecognized admission cache columns')
        indexes = {row[1] for row in conn.execute('PRAGMA index_list(decisions_v2)')}
        if 'decisions_last_used' not in indexes:
            conn.execute('CREATE INDEX IF NOT EXISTS decisions_last_used ON decisions_v2(last_used, cache_key)')
        conn.commit()

    @contextmanager
    def _connect(self, *, create: bool = True, deadline: float | None = None) -> Iterator[sqlite3.Connection]:
        bounded = deadline is not None
        if deadline is None:
            deadline = time.monotonic() + _MAINTENANCE_SECONDS
        if time.monotonic() >= deadline:
            raise TimeoutError('admission cache connection budget exhausted')
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        parent = self.path.parent.lstat()
        if stat.S_ISLNK(parent.st_mode) or getattr(parent, 'st_file_attributes', 0) & 0x400:
            raise OSError('admission cache directory was replaced or linked')
        try:
            before = self.path.lstat()
        except FileNotFoundError:
            if not create:
                raise
            before = None
        else:
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or getattr(before, 'st_file_attributes', 0) & 0x400:
                raise OSError('admission cache file was replaced or linked')
        with ExitStack() as lifetime:
            if bounded and before is not None:
                anchor = sqlite3.connect(self.path.absolute().as_uri() + '?mode=ro', uri=True, timeout=0)
                lifetime.callback(anchor.close)
                anchor.execute('PRAGMA page_count').fetchone()
            timeout = 0 if bounded else 2.0
            conn = (sqlite3.connect(self.path, timeout=timeout) if create else
                    sqlite3.connect(self.path.absolute().as_uri() + '?mode=rw', uri=True, timeout=timeout))
            lifetime.callback(conn.close)
            current = self.path.lstat()
            if (not stat.S_ISREG(current.st_mode) or current.st_nlink != 1
                    or getattr(current, 'st_file_attributes', 0) & 0x400
                    or before is not None and (current.st_dev, current.st_ino) != (before.st_dev, before.st_ino)):
                raise OSError('admission cache changed while opening')
            conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 2000)
            conn.row_factory = sqlite3.Row
            conn.execute(f'PRAGMA busy_timeout={0 if bounded else 2000}')
            if bounded:
                conn.execute('PRAGMA wal_autocheckpoint=0')
            version = int(conn.execute('PRAGMA schema_version').fetchone()[0])
            token = (current.st_dev, current.st_ino, version)
            if token != self._schema_token:
                self._prepare_schema(conn)
                version = int(conn.execute('PRAGMA schema_version').fetchone()[0])
                self._schema_token = (current.st_dev, current.st_ino, version)
            page_size = int(conn.execute('PRAGMA page_size').fetchone()[0])
            conn.execute(f'PRAGMA max_page_count={max(16, MAX_CACHE_BYTES // page_size)}')
            with conn:
                yield conn

    @staticmethod
    def _trim(conn: sqlite3.Connection, now: float, *, limit: int | None = None) -> int:
        if not math.isfinite(now):
            raise ValueError('admission cache clock is invalid')
        before = conn.total_changes
        conn.execute('DELETE FROM decisions_v2 WHERE cache_key IN '
                     '(SELECT cache_key FROM decisions_v2 WHERE last_used < ? ORDER BY last_used, cache_key LIMIT ?)',
                     (now - MAX_IDLE_SECONDS, -1 if limit is None else limit))
        removed = conn.total_changes - before
        if limit is not None and removed >= limit:
            return removed
        count = int(conn.execute('SELECT COUNT(*) FROM decisions_v2').fetchone()[0])
        excess = max(0, count - MAX_CACHE_ENTRIES)
        if observe_pages(conn).live_bytes > MAX_CACHE_BYTES * 0.9:
            excess = max(excess, max(1, count // 5))
        if limit is not None:
            excess = min(excess, limit - removed)
        if excess:
            conn.execute('DELETE FROM decisions_v2 WHERE cache_key IN (SELECT cache_key FROM decisions_v2 ORDER BY last_used, cache_key LIMIT ?)', (excess,))
        return conn.total_changes - before

    def collect(self):
        """Reclaim expired/overflow cache rows without opening a model or store."""
        from daecore.operation_files import WorkResult

        if not self.path.exists():
            return WorkResult(self.path, 'absent', 'admission cache is absent')
        started = time.monotonic()
        deadline = started + _COLLECTION_SECONDS
        removed = 0
        try:
            family = database_family_paths(self.path)
            before = logical_file_bytes(family)
            try:
                available = free_bytes(self.path.parent)
            except OSError:
                available = None
            with self._connect(create=False, deadline=deadline) as conn:
                while time.monotonic() < deadline:
                    conn.execute('BEGIN IMMEDIATE')
                    pending_removals = self._trim(conn, self._clock(), limit=_COLLECTION_ROWS)
                    conn.commit()
                    removed += pending_removals
                    if pending_removals < _COLLECTION_ROWS:
                        break
                reclamation = reclaim_pages(conn, deadline=deadline, available_bytes=available, max_pages=1024)
            released = max(0, before - logical_file_bytes(family))
            pending = reclamation.status in {'pending', 'deferred'}
            return WorkResult(self.path, 'deferred' if pending else 'removed' if removed or released else 'retained',
                              f'{removed} unused admission decisions removed; {reclamation.reason}', released,
                              kind='cache_entries', entries_removed=removed)
        except (sqlite3.OperationalError, TimeoutError) as exc:
            code = (getattr(exc, 'sqlite_errorcode', 0) or 0) & 0xff
            if time.monotonic() >= deadline or code in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_INTERRUPT}:
                return WorkResult(self.path, 'deferred', 'admission cache is busy or its cleanup budget was reached',
                                  kind='cache_entries', entries_removed=removed)
            return WorkResult(self.path, 'failed', f'{removed} admission decisions removed; cleanup failed: {exc}',
                              kind='cache_entries', entries_removed=removed)
        except (OSError, sqlite3.Error, ValueError) as exc:
            return WorkResult(self.path, 'failed', f'{removed} admission decisions removed; cleanup failed: {exc}',
                              kind='cache_entries', entries_removed=removed)

    def lookup(
        self,
        input_sha256: str,
        policy_fingerprint: str,
    ) -> AdmissionCachedDecision | None:
        """Return a verified exact hit; corruption and I/O failures are misses."""

        return self.lookup_many((input_sha256,), policy_fingerprint).get(
            input_sha256
        )

    def lookup_many(
        self,
        input_sha256s: Sequence[str],
        policy_fingerprint: str,
    ) -> dict[str, AdmissionCachedDecision]:
        """Return verified hits using one connection and bounded SQL batches."""

        try:
            identities = {
                input_sha256: _cache_key(input_sha256, policy_fingerprint)
                for input_sha256 in input_sha256s
            }
            if not identities:
                return {}
            rows: list[sqlite3.Row] = []
            keys = tuple(identities.values())
            with self._connect(create=False) as conn:
                # A malformed or earlier oversized row must not allocate an
                # unbounded Python string before payload validation can reject it.
                conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _MAX_PAYLOAD_BYTES + 1024)
                for start in range(0, len(keys), 500):
                    batch = keys[start:start + 500]
                    placeholders = ",".join("?" for _ in batch)
                    rows.extend(
                        conn.execute(
                            f"SELECT * FROM {_TABLE} WHERE cache_key IN ({placeholders})",
                            batch,
                        ).fetchall()
                    )
                # Usage bookkeeping must not discard already verified cache
                # bytes or make a reader wait behind another writer.
                now = float(self._clock())
                touch_keys = tuple(
                    row['cache_key'] for row in rows
                    if isinstance(row['last_used'], int | float)
                    and row['last_used'] < now - _USAGE_INTERVAL_SECONDS
                )
                try:
                    if touch_keys:
                        conn.execute('PRAGMA busy_timeout=0')
                    for start in range(0, len(touch_keys), 500):
                        batch = touch_keys[start:start + 500]
                        placeholders = ','.join('?' for _ in batch)
                        conn.execute(
                            f'UPDATE {_TABLE} SET last_used = ? WHERE last_used < ? AND cache_key IN ({placeholders})',
                            (now, now - _USAGE_INTERVAL_SECONDS, *batch),
                        )
                    conn.commit()
                except sqlite3.Error:
                    conn.rollback()
        except (OSError, sqlite3.Error, ValueError):
            return {}

        hits: dict[str, AdmissionCachedDecision] = {}
        for row in rows:
            input_sha256 = str(row["input_sha256"])
            if (
                identities.get(input_sha256) != row["cache_key"]
                or row["policy_fingerprint"] != policy_fingerprint
            ):
                continue
            decision = _verified_decision(row)
            if decision is not None:
                hits[input_sha256] = decision
        return hits

    def store(
        self,
        input_sha256: str,
        policy_fingerprint: str,
        decision: AdmissionCachedDecision,
    ) -> bool:
        """Persist one decision. Cache unavailability never blocks admission."""

        return self.store_many(
            ((input_sha256, policy_fingerprint, decision),)
        ) == 1

    def store_many(
        self,
        rows: Sequence[tuple[str, str, AdmissionCachedDecision]],
    ) -> int:
        """Persist valid decisions in one transaction; return rows written."""

        validated: list[tuple[str, str, str, str]] = []
        for input_sha256, policy_fingerprint, decision in rows:
            _validate_decision(decision)
            payload_json = _canonical_json(asdict(decision))
            if len(payload_json.encode('utf-8')) > _MAX_PAYLOAD_BYTES:
                continue
            validated.append(
                (
                    input_sha256,
                    policy_fingerprint,
                    payload_json,
                    hashlib.sha256(payload_json.encode("utf-8")).hexdigest(),
                )
            )
        try:
            prepared: list[tuple[str, str, str, str, str]] = []
            for (
                input_sha256,
                policy_fingerprint,
                payload_json,
                payload_sha256,
            ) in validated:
                prepared.append(
                    (
                        _cache_key(input_sha256, policy_fingerprint),
                        input_sha256,
                        policy_fingerprint,
                        payload_json,
                        payload_sha256,
                    )
                )
            if not prepared:
                return 0
            with self._connect() as conn:
                now = float(self._clock())
                # Make room before a write only near the physical ceiling. The
                # normal path enforces retention once, after inserting the batch.
                if observe_pages(conn).live_bytes > MAX_CACHE_BYTES * 0.9:
                    self._trim(conn, now)
                conn.executemany(
                    """
                    INSERT INTO decisions_v2 (
                        cache_key, input_sha256, policy_fingerprint,
                        payload_json, payload_sha256, last_used
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        input_sha256 = excluded.input_sha256,
                        policy_fingerprint = excluded.policy_fingerprint,
                        payload_json = excluded.payload_json,
                        payload_sha256 = excluded.payload_sha256,
                        last_used = excluded.last_used
                    """,
                    [(*row, now) for row in prepared],
                )
                self._trim(conn, now)
            return len(prepared)
        except (OSError, sqlite3.Error, ValueError):
            return 0


class PrototypeCache:
    """Keep vector persistence independent of the model and NumPy imports.

    Only the default owned root participates in automatic retention and access
    tracking. Explicit evaluation cache roots keep their existing behavior.
    """

    def __init__(self, root: Path | None = None, *, owner_home: Path | None = None):
        if root is not None and owner_home is not None:
            raise ValueError('choose an explicit cache directory or a managed home')
        self.managed = root is None
        self.root = (Path(root) if root is not None else
                     (Path(owner_home) if owner_home is not None else home()) / 'admission' / 'prototype_cache')

    def path_for(self, fingerprint: str) -> Path:
        digest = hashlib.sha256(fingerprint.encode('utf-8')).hexdigest()[:24]
        return self.root / f'{digest}.json'

    def _checked_root(self, *, create: bool = False):
        if self.managed:
            if create:
                self.root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            parent = self.root.parent.lstat()
            if not stat.S_ISDIR(parent.st_mode) or getattr(parent, 'st_file_attributes', 0) & 0x400:
                raise OSError('admission cache parent was replaced or linked')
        if create:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.root.lstat()
        if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise OSError('prototype cache directory was replaced or linked')
        return info

    @contextmanager
    def _access(self, *, exclusive: bool, create: bool = False):
        from daecore._exclusive_lock import acquire_lease

        info = self._checked_root(create=create)
        lock_path = self.root / '.cache.lock'
        try:
            lock_info = lock_path.lstat()
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(lock_info.st_mode) or lock_info.st_nlink != 1 or getattr(lock_info, 'st_file_attributes', 0) & 0x400:
                raise OSError('prototype cache lock was replaced or linked')
        with acquire_lease(lock_path, exclusive=exclusive, create=exclusive):
            after = self._checked_root()
            if (after.st_dev, after.st_ino) != (info.st_dev, info.st_ino) or getattr(after, 'st_file_attributes', 0) & 0x400:
                raise OSError('prototype cache directory changed while locking')
            yield after

    def read(self, fingerprint: str) -> dict | None:
        from daecore._exclusive_lock import LockHeldError

        path = self.path_for(fingerprint)
        try:
            with ExitStack() as access:
                if self.managed:
                    try:
                        access.enter_context(self._access(exclusive=False))
                    except FileNotFoundError:
                        # A readable cache need not have writable coordination
                        # metadata. Publication replaces complete files, so an
                        # opened file remains a consistent copy during adoption.
                        self._checked_root()
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > _MAX_PROTOTYPE_FILE_BYTES or getattr(info, 'st_file_attributes', 0) & 0x400:
                    return None
                with path.open('rb') as stream:
                    opened = os.fstat(stream.fileno())
                    if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                        return None
                    encoded = stream.read(_MAX_PROTOTYPE_FILE_BYTES + 1)
                if len(encoded) > _MAX_PROTOTYPE_FILE_BYTES:
                    return None
                raw = json.loads(encoded)
                if not isinstance(raw, dict) or raw.get('fingerprint') != fingerprint:
                    return None
                if self.managed:
                    try:
                        os.utime(path, None)
                    except OSError:
                        pass  # A failed usage stamp does not invalidate vectors.
                return raw
        except (OSError, ValueError, RecursionError, LockHeldError):
            return None

    def write(self, fingerprint: str, payload: dict) -> bool:
        from daecore._atomic_file import atomic_write_bytes
        from daecore._exclusive_lock import LockHeldError

        try:
            if payload.get('fingerprint') != fingerprint:
                raise ValueError('prototype cache fingerprint differs from its payload')
            encoded = _canonical_json(payload).encode('utf-8')
            if len(encoded) > _MAX_PROTOTYPE_FILE_BYTES:
                return False
            path = self.path_for(fingerprint)
            if not self.managed:
                self.root.mkdir(parents=True, exist_ok=True)
                return atomic_write_bytes(path, encoded)
            with self._access(exclusive=True, create=True):
                return atomic_write_bytes(path, encoded)
        except (OSError, ValueError, LockHeldError):
            return False

    def collect(self, *, now: float | None = None):
        """Bound owned entries without loading their vector arrays or a model."""
        from daecore._exclusive_lock import LockHeldError
        from daecore.operation_files import WorkResult

        if not self.root.exists():
            return (WorkResult(self.root, 'absent', 'prototype cache is absent'),)
        if not self.managed:
            return (WorkResult(self.root, 'retained', 'the explicit cache root has its own owner'),)
        current = time.time() if now is None else now
        if not math.isfinite(current):
            return (WorkResult(self.root, 'failed', 'prototype cache clock is invalid'),)
        results = []
        deadline = time.monotonic() + _MAINTENANCE_SECONDS
        try:
            with self._access(exclusive=True) as root_info:
                entries = []
                with os.scandir(self.root) as children:
                    for child in children:
                        if len(entries) >= 4096 or time.monotonic() >= deadline:
                            results.append(WorkResult(self.root, 'deferred', 'prototype cache census budget exhausted'))
                            break
                        if not _PROTOTYPE_NAME.fullmatch(child.name):
                            continue
                        path = self.root / child.name
                        try:
                            info = path.lstat()
                        except FileNotFoundError:
                            results.append(WorkResult(path, 'absent', 'prototype cache entry was already removed'))
                            continue
                        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or getattr(info, 'st_file_attributes', 0) & 0x400:
                            results.append(WorkResult(path, 'retained', 'prototype cache entry was replaced or linked'))
                            continue
                        # The producer writes fingerprint first in canonical JSON.
                        # Decode only that bounded metadata value, never vectors.
                        try:
                            with path.open('rb') as stream:
                                head = stream.read(8192).decode('utf-8')
                            prefix = '{"fingerprint":'
                            if not head.startswith(prefix):
                                raise ValueError('unknown cache header')
                            fingerprint, _end = json.JSONDecoder().raw_decode(head, len(prefix))
                            if not isinstance(fingerprint, str) or self.path_for(fingerprint) != path:
                                raise ValueError('cache name does not match its fingerprint')
                        except FileNotFoundError:
                            results.append(WorkResult(path, 'absent', 'prototype cache entry was already removed'))
                            continue
                        except ValueError:
                            results.append(WorkResult(path, 'retained', 'prototype cache ownership is unrecognized'))
                            continue
                        except OSError as exc:
                            results.append(WorkResult(path, 'failed', f'prototype cache inspection: {exc}'))
                            continue
                        entries.append((path, info))
                entries.sort(key=lambda item: (item[1].st_mtime_ns, item[0].name), reverse=True)
                kept_bytes = 0
                kept_count = 0
                for path, original in entries:
                    keep = (
                        current - original.st_mtime < MAX_IDLE_SECONDS
                        and kept_count < MAX_PROTOTYPE_FILES
                        and kept_bytes + original.st_size <= MAX_PROTOTYPE_BYTES
                    )
                    if keep:
                        kept_count += 1
                        kept_bytes += original.st_size
                        results.append(WorkResult(path, 'retained', 'recent prototype vectors remain reusable'))
                        continue
                    if time.monotonic() >= deadline:
                        results.append(WorkResult(path, 'deferred', 'prototype cleanup budget exhausted'))
                        break
                    current_root = self._checked_root()
                    if (current_root.st_dev, current_root.st_ino) != (root_info.st_dev, root_info.st_ino):
                        results.append(WorkResult(self.root, 'changed', 'prototype cache directory changed during cleanup'))
                        break
                    try:
                        observed = path.lstat()
                    except FileNotFoundError:
                        results.append(WorkResult(path, 'absent', 'prototype cache entry was already removed'))
                        continue
                    if (observed.st_dev, observed.st_ino, observed.st_size, observed.st_mtime_ns) != (original.st_dev, original.st_ino, original.st_size, original.st_mtime_ns):
                        results.append(WorkResult(path, 'changed', 'prototype cache entry changed during cleanup'))
                        continue
                    try:
                        path.unlink()
                        results.append(WorkResult(path, 'removed', 'unused prototype vectors exceeded cache retention', original.st_size))
                    except OSError as exc:
                        results.append(WorkResult(path, 'failed', str(exc)))
        except LockHeldError:
            results.append(WorkResult(self.root, 'deferred', 'a prototype cache reader or writer is active'))
        except (OSError, ValueError) as exc:
            results.append(WorkResult(self.root, 'failed', f'prototype cache cleanup: {exc}'))
        return tuple(results)


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _cache_key(input_sha256: str, policy_fingerprint: str) -> str:
    _validate_sha256(input_sha256, "admission decision input")
    _validate_sha256(policy_fingerprint, "admission policy")
    return hashlib.sha256(
        f"{_SCHEMA}\n{input_sha256}\n{policy_fingerprint}".encode()
    ).hexdigest()


def _validate_sha256(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} SHA-256 is malformed")


def _validate_decision(decision: AdmissionCachedDecision) -> None:
    if decision.verdict not in {"admit", "reject"}:
        raise ValueError("cached admission verdict is invalid")
    if decision.stage not in {"stage2", "stage3"}:
        raise ValueError("only model-backed decisions are cacheable")
    if (
        not isinstance(decision.reason, str)
        or not decision.reason
        or not isinstance(decision.confidence, int | float)
        or isinstance(decision.confidence, bool)
        or not math.isfinite(decision.confidence)
        or not isinstance(decision.flagged, bool)
    ):
        raise ValueError("cached admission evidence is invalid")


def _decision_from_payload(payload: object) -> AdmissionCachedDecision:
    if not isinstance(payload, dict):
        raise ValueError("cached admission payload is not an object")
    if set(payload) != {"verdict", "stage", "reason", "confidence", "flagged"}:
        raise ValueError("cached admission payload fields are invalid")
    if (
        not isinstance(payload["verdict"], str)
        or not isinstance(payload["stage"], str)
        or not isinstance(payload["reason"], str)
        or not isinstance(payload["confidence"], int | float)
        or isinstance(payload["confidence"], bool)
        or not isinstance(payload["flagged"], bool)
    ):
        raise ValueError("cached admission payload types are invalid")
    decision = AdmissionCachedDecision(
        verdict=payload["verdict"],
        stage=payload["stage"],
        reason=payload["reason"],
        confidence=float(payload["confidence"]),
        flagged=payload["flagged"],
    )
    _validate_decision(decision)
    return decision


def _verified_decision(row: sqlite3.Row) -> AdmissionCachedDecision | None:
    payload_json = str(row["payload_json"])
    if (
        hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
        != row["payload_sha256"]
    ):
        return None
    try:
        return _decision_from_payload(json.loads(payload_json))
    except (TypeError, ValueError, RecursionError):
        return None


__all__ = [
    "AdmissionCachedDecision",
    "AdmissionDecisionCache",
    "PrototypeCache",
    "admission_policy_fingerprint",
    "admission_route_fingerprint",
]
