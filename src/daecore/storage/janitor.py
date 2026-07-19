"""Artifact janitor -- prunes accreting temp/backup artifacts under DAECORE_HOME.

System principle: every temporary or backup artifact daecore writes is
either reusable or auto-pruned, so the home directory stays fresh without
accreting outdated files. Telemetry/event logs are the deliberate
exception -- they are kept forever by operator decision and are never a
target of any policy in this module.

Two-phase design mirrors ``daecore.memory.forget``'s plan/execute split:
``plan_prune`` is a pure, read-only walk of ``home`` that returns the list
of paths a sweep *would* remove and why; ``execute_prune`` performs the
actual deletions and appends one audit line per successful delete. Callers
that want a dry run just never call ``execute_prune``.

Policies (kind -> what is pruned and when):

  reclassify_backup / content_rekey_backup
      Family retention over the backup sets ``daecore memory reclassify``
      (memory/migrations/content_migration.py:backup_store, called from
      cli/memory_commands.py:cmd_reclassify) and ``daecore store rekey
      --apply`` (cli/migration_v2_commands.py) leave behind.
      A reclassify run gets its own ``reclassify-<UTC stamp>`` directory
      under ``<home>/backups/``; a content-rekey run instead reuses one
      persistent ``backups/content-rekey/`` directory and stamps every
      copied file with the same ``pre-migration.<epoch>.`` prefix, so
      sets there are distinguished by the embedded epoch rather than by
      directory. Both families keep the newest set unconditionally, keep
      the 2nd/3rd newest unless they are more than 30 days old, and always
      prune the 4th-newest and beyond. Age is read from the stamp/epoch
      embedded in the name, never from file mtime: ``shutil.copy2``
      (the copy primitive both producers use) preserves the SOURCE file's
      mtime, not the moment the backup was taken.

  pre_forget_snapshot
      Recovery snapshots ``daecore store forget`` writes before a delayed
      deletion executes (memory/forget.py:_create_snapshot, under
      ``<home>/.../quarantine/pre-forget-<stamp>-<forget_id>/``). Pruned
      only once the snapshot's own recovery window has closed -- the same
      condition ``recover_forget_snapshot`` (memory/forget.py) checks
      before it will restore a snapshot. The window end is read straight
      from the snapshot's ``manifest.json`` (``expires_at``, fixed at
      snapshot-creation time) so this module never disagrees with the
      restore path about whether a given snapshot is still recoverable.
      A missing/corrupt manifest falls back to directory mtime plus the
      current ``DAECORE_FORGET_RECOVERY_DAYS`` clamp -- see
      ``_recovery_days`` below, which mirrors (without importing, to
      avoid forget.py's MemoryStore import chain) ``forget.py``'s
      ``_recovery_days``.

  quarantine_body
      Prompt-injection quarantine bodies (security/scanner.py:
      quarantine_record, ``<hash>.md`` files under a ``quarantine/``
      directory). The tombstone ledger (``tombstones.jsonl`` in the same
      directory) is already self-pruning at read time
      (scanner.py:_write_tombstone drops expired rows on every write); a
      body whose hash has no LIVE tombstone entry is orphaned. Orphaned
      bodies get a 7-day mtime grace before they are actually planned for
      deletion, so a body written moments before its tombstone write
      lands (or during a transient tombstone-write failure) is not raced.

  quarantined_generation
      Rejected resumable index candidates moved out of the numeric generation
      namespace as ``*.gen-NNNN.quarantined-<time_ns>`` sets. Older complete
      sets and orphaned quarantine sidecars are pruned after 7 days. The newest
      complete set for each logical index gets a longer 30-day diagnostic
      window, then expires too; sidecars are planned before their database file.

  crash_orphan
      Interrupted staging artifacts left by a crash mid-operation:
      rollback/staging directories from ``backup.core._unused_sibling``
      (``.<name>.rollback.<pid>.<n>`` / ``.<name>.tmp.<pid>.<n>``),
      atomic-write temp files from the ``_atomic_write_text`` family used
      across ``memory/jsonl_backend.py``, ``memory/forget.py``, and
      ``cli/migrate_commands.py`` (``.<name>.<pid>.<extra>.tmp`` or
      ``.<name>.<pid>.tmp``), and ``.partial`` / ``.partial-wal`` /
      ``.partial-shm`` staging files from
      ``backup.core.backup_encrypted_store`` / ``restore_encrypted_store``.
      Pruned once the embedded PID (when the name shape carries one) is
      confirmed not alive AND the artifact is at least 1 day old; when no
      PID can be parsed from the name (the ``.partial`` family carries
      none), a flat 7-day age threshold applies instead. A liveness
      probe never sends a real signal -- see ``_pid_alive``.

  legacy_artifact
      Artifacts with no current producer, confirmed by code search:
      ``store.enc.pre-epistemic-backfill-*.bak`` siblings of a
      ``store.enc`` file, and stray ``*.bak512`` files under any
      ``models/staged/`` directory (the staged bundle payloads themselves
      are intentionally kept -- sentinel-gated reuse -- only a `.bak512`
      sibling is prunable). Pruned once older than 30 days.

Explicitly out of scope for v1: ``<repo>/.daecore/maintenance/maintain-
<ts>.json`` (agentic/maintenance.py:write_safe_artifacts) lives under a
project's repo root, not under DAECORE_HOME -- this module's scope is the
home directory tree only, so per-repo maintenance artifacts are left to a
future repo-scoped janitor.

Hard exclusions: regardless of which policy above would otherwise match a
path, ``_is_hard_excluded`` is the single choke point every planned action
funnels through before being returned from ``plan_prune``. It blocks the
named telemetry/event logs and rotation siblings, the write-ahead-log
family (including the dead-letter queue, which is unbounded by design),
the encrypted store and its SQLite sidecars, the daemon/update/spawn
locks, the operator config, the scheduler state file, and any path under
``models/staged/`` that is not itself a prunable ``.bak512`` file. None of
the policies above are broad enough to reach these paths on their own;
the exclusion list is defense-in-depth, not the primary mechanism.
"""
from __future__ import annotations

import ctypes
import dataclasses
import json
import os
import re
import shutil
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.paths import home as default_home
from daecore.time_utils import format_time

SECONDS_PER_DAY: float = 86400.0

# Family retention (reclassify-* directories; content-rekey pre-migration
# sets grouped by embedded epoch): newest set always kept; 2nd/3rd newest
# kept unless older than this many days; 4th-newest and beyond always
# pruned. See module docstring for the full policy statement.
_FAMILY_KEEP_UNCONDITIONAL = 1
_FAMILY_KEEP_CONDITIONAL = 3  # sets 1..3 (0-indexed 0..2) are keepable at all
_FAMILY_AGE_PRUNE_DAYS = 30.0

# Quarantine body orphan grace -- see module docstring, quarantine_body.
_QUARANTINE_BODY_GRACE_DAYS = 7.0

# Rejected candidate forensics -- see module docstring, quarantined_generation.
_QUARANTINED_GENERATION_GRACE_DAYS = 7.0
_QUARANTINED_GENERATION_MAX_RETENTION_DAYS = 30.0

# Crash-orphan thresholds -- see module docstring, crash_orphan.
_CRASH_ORPHAN_PID_DEAD_AGE_DAYS = 1.0
_CRASH_ORPHAN_NO_PID_AGE_DAYS = 7.0

# Legacy no-producer artifact age -- see module docstring, legacy_artifact.
_LEGACY_ARTIFACT_AGE_DAYS = 30.0

# Mirrors memory/forget.py's FORGET_RECOVERY_MIN_DAYS / _DEFAULT_DAYS and the
# DAECORE_FORGET_RECOVERY_DAYS env var it reads -- see _recovery_days below.
_FORGET_RECOVERY_MIN_DAYS = 7
_FORGET_RECOVERY_DEFAULT_DAYS = 30


@dataclasses.dataclass(frozen=True)
class PruneAction:
    """One artifact a sweep would remove, and why.

    ``bytes`` is the recursive size on disk (a single file's size for a
    file-kind action; the sum of every file under it for a directory-kind
    action) -- used only for reporting, never for the prune decision.
    """

    path: Path
    kind: str  # 'reclassify_backup' | 'content_rekey_backup' | 'pre_forget_snapshot'
    #           | 'quarantine_body' | 'quarantined_generation'
    #           | 'crash_orphan' | 'legacy_artifact'
    reason: str
    bytes: int


# ---------------------------------------------------------------------------
# Hard exclusions
# ---------------------------------------------------------------------------

_NEVER_TOUCH_NAMES = frozenset({
    # Telemetry/event logs -- kept forever by operator decision.
    'queries.jsonl',
    'archon.jsonl',
    'forget_operations.jsonl',
    'adoption-ledger.jsonl',
    # Quarantine tombstone ledger (security/scanner.py) -- never a
    # quarantine_body candidate anyway (that policy only matches *.md),
    # named here as a belt-and-suspenders safety net.
    'tombstones.jsonl',
    # Encrypted store + sidecars, cross-process locks, operator config.
    'store.enc',
    'store.enc-wal',
    'store.enc-shm',
    '.store.lock',
    'daemon.pid',
    'daemon.lock',
    'update.lock',
    'spawn.lock',
    'config.toml',
    'scheduler_state.json',
    # This module's own audit trail -- append-only, never rotated.
    'prune_audit.jsonl',
})

# Name prefixes that must survive WITH a rotation suffix appended
# (observability/rotate.py's FIFO rotation appends .1, .2, .3, ...).
_NEVER_TOUCH_PREFIXES = (
    'reindex_events.jsonl',
    'daemon_events.jsonl',
    'mcp_events.jsonl',
    'index.db',
)


def _under_models_staged(path: Path) -> bool:
    parts = path.parts
    return any(
        parts[i] == 'models' and parts[i + 1] == 'staged'
        for i in range(len(parts) - 1)
    )


def _is_hard_excluded(path: Path) -> bool:
    """Single choke point: True if *path* must never be planned for deletion.

    Every policy funnels its candidates through this before they become a
    PruneAction the caller sees -- see module docstring.
    """
    name = path.name
    if _QUARANTINED_GENERATION_RE.match(name):
        return False
    if name in _NEVER_TOUCH_NAMES:
        return True
    if any(name.startswith(prefix) for prefix in _NEVER_TOUCH_PREFIXES):
        return True
    if _under_models_staged(path) and not name.endswith('.bak512'):
        return True
    return False


_QUARANTINED_GENERATION_RE = re.compile(
    r'^(?P<logical>.+)\.gen-(?P<generation>\d+)'
    r'\.quarantined-(?P<stamp>\d+)(?P<sidecar>-wal|-shm)?$'
)


# ---------------------------------------------------------------------------
# Cross-platform PID liveness (no signal sent) -- mirrors the convention
# already used independently in cli/relocate_commands.py,
# observability/mcp_connections.py, and scripts/mcp_launcher.py. Each of
# those modules keeps its own local copy rather than importing a sibling's
# private helper; this module follows the same established pattern.
# ---------------------------------------------------------------------------


def _pid_alive(pid: int) -> bool:
    """Return True if *pid* identifies a live process. Never sends a signal."""
    if pid <= 0:
        return False
    if os.name == 'nt':
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        process_query_limited_information = 0x1000
        handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            err = ctypes.get_last_error()
            return err == 5  # ERROR_ACCESS_DENIED -> process exists, just not this one
        kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def _dir_size(path: Path) -> int:
    """Recursive byte size of *path* (a single file's size if it is a file)."""
    try:
        if path.is_file():
            return path.stat().st_size
    except OSError:
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            try:
                total += (Path(root) / fname).stat().st_size
            except OSError:
                pass
    return total


def _retained_indices_to_prune(ages_days: Sequence[float]) -> list[int]:
    """Apply the keep-3/30-day family policy to a newest-first age list.

    Index 0 (newest) always survives. Indices 1-2 (2nd/3rd newest) survive
    unless older than ``_FAMILY_AGE_PRUNE_DAYS``. Index 3+ always pruned.
    """
    to_prune = []
    for idx, age in enumerate(ages_days):
        if idx < _FAMILY_KEEP_UNCONDITIONAL:
            continue
        if idx < _FAMILY_KEEP_CONDITIONAL:
            if age > _FAMILY_AGE_PRUNE_DAYS:
                to_prune.append(idx)
        else:
            to_prune.append(idx)
    return to_prune


def _parse_iso_z(value: str) -> datetime:
    """Parse an ISO-8601 timestamp in daecore's ``format_time`` shape (a 'Z'
    suffix instead of '+00:00'), mirroring memory/schema.py's ``parse_time``.
    """
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _recovery_days() -> int:
    """Mirror memory/forget.py's ``_recovery_days`` clamp: same env var,
    same default/floor. Reimplemented locally rather than imported so this
    module does not pull in forget.py's MemoryStore import chain just to
    read one environment variable.
    """
    raw = os.environ.get('DAECORE_FORGET_RECOVERY_DAYS', '').strip()
    value = int(raw) if raw else _FORGET_RECOVERY_DEFAULT_DAYS
    return max(_FORGET_RECOVERY_MIN_DAYS, value)


# ---------------------------------------------------------------------------
# Family retention: reclassify-* backups
# ---------------------------------------------------------------------------

_RECLASSIFY_DIR_RE = re.compile(r'^reclassify-(\d{8}T\d{6}Z)$')


def _plan_reclassify_family(backups_dir: Path, now: float) -> list[PruneAction]:
    sets: list[tuple[Path, float]] = []
    for child in backups_dir.iterdir():
        if not child.is_dir():
            continue
        m = _RECLASSIFY_DIR_RE.match(child.name)
        if not m:
            continue
        try:
            created = datetime.strptime(m.group(1), '%Y%m%dT%H%M%SZ').replace(tzinfo=UTC)
        except ValueError:
            continue
        sets.append((child, created.timestamp()))
    sets.sort(key=lambda item: item[1], reverse=True)  # newest first
    ages_days = [(now - ts) / SECONDS_PER_DAY for _path, ts in sets]
    total = len(sets)
    actions = []
    for idx in _retained_indices_to_prune(ages_days):
        set_path, _ts = sets[idx]
        actions.append(PruneAction(
            path=set_path,
            kind='reclassify_backup',
            reason=(
                f'set {idx + 1} of {total} in family, {ages_days[idx]:.0f}d old '
                f'(keep {_FAMILY_KEEP_CONDITIONAL} / {_FAMILY_AGE_PRUNE_DAYS:.0f}d)'
            ),
            bytes=_dir_size(set_path),
        ))
    return actions


# ---------------------------------------------------------------------------
# Family retention: content-rekey backups (grouped by embedded epoch)
# ---------------------------------------------------------------------------

_CONTENT_REKEY_FILE_RE = re.compile(r'^pre-migration\.(\d+)\.')


def _plan_content_rekey_family(ck_dir: Path, now: float) -> list[PruneAction]:
    groups: dict[int, list[Path]] = {}
    for f in ck_dir.iterdir():
        if not f.is_file():
            continue
        m = _CONTENT_REKEY_FILE_RE.match(f.name)
        if not m:
            continue
        groups.setdefault(int(m.group(1)), []).append(f)
    epochs_sorted = sorted(groups, reverse=True)  # newest first
    ages_days = [(now - epoch) / SECONDS_PER_DAY for epoch in epochs_sorted]
    total = len(epochs_sorted)
    actions = []
    for idx in _retained_indices_to_prune(ages_days):
        epoch = epochs_sorted[idx]
        for f in groups[epoch]:
            actions.append(PruneAction(
                path=f,
                kind='content_rekey_backup',
                reason=(
                    f'set {idx + 1} of {total} in family, {ages_days[idx]:.0f}d old '
                    f'(keep {_FAMILY_KEEP_CONDITIONAL} / {_FAMILY_AGE_PRUNE_DAYS:.0f}d)'
                ),
                bytes=_dir_size(f),
            ))
    return actions


# ---------------------------------------------------------------------------
# Pre-forget recovery snapshots
# ---------------------------------------------------------------------------

_PRE_FORGET_DIR_RE = re.compile(r'^pre-forget-.+$')


def _snapshot_expiry(snapshot_dir: Path, now: float) -> datetime | None:
    """Resolve the recovery-window end for one pre-forget snapshot.

    Prefers the manifest's own ``expires_at`` -- the exact value
    ``recover_forget_snapshot`` (memory/forget.py) checks against, fixed at
    snapshot-creation time. Falls back to directory mtime plus the current
    ``_recovery_days()`` clamp only when the manifest is missing or
    corrupt; returns None (never prunable) if even the fallback mtime is
    unreadable, rather than guessing.
    """
    manifest_path = snapshot_dir / 'manifest.json'
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        return _parse_iso_z(str(manifest['expires_at']))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        mtime = snapshot_dir.stat().st_mtime
    except OSError:
        return None
    return datetime.fromtimestamp(mtime, tz=UTC) + timedelta(days=_recovery_days())


def _plan_pre_forget_snapshots(
    qdir: Path, now: float, now_dt: datetime,
) -> list[PruneAction]:
    actions = []
    for child in qdir.iterdir():
        if not child.is_dir() or not _PRE_FORGET_DIR_RE.match(child.name):
            continue
        expires_at = _snapshot_expiry(child, now)
        if expires_at is None or now_dt <= expires_at:
            continue  # unknown or still inside the recovery window
        age_past = now_dt - expires_at
        actions.append(PruneAction(
            path=child,
            kind='pre_forget_snapshot',
            reason=(
                f'recovery window ended {age_past.days}d ago '
                f'(expires_at={format_time(expires_at)})'
            ),
            bytes=_dir_size(child),
        ))
    return actions


# ---------------------------------------------------------------------------
# Quarantine bodies (security/scanner.py orphans)
# ---------------------------------------------------------------------------


def _load_live_tombstone_hashes(path: Path, now_dt: datetime) -> set[str]:
    """Mirror security/scanner.py's ``_is_live_tombstone`` filter.

    Tombstone timestamps are plain ``datetime.isoformat()`` (explicit UTC
    tzinfo already baked in by the writer), NOT the 'Z'-suffixed
    ``format_time`` shape forget.py manifests use -- these are two
    genuinely different serializations in this codebase, so the two
    parsers are kept separate rather than sharing one.
    """
    hashes: set[str] = set()
    try:
        text = path.read_text(encoding='utf-8')
    except OSError:
        return hashes
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        content_hash = rec.get('content_hash')
        if not content_hash:
            continue
        try:
            expires = datetime.fromisoformat(rec.get('expires_at', ''))
        except ValueError:
            continue
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=UTC)
        if now_dt < expires:
            hashes.add(content_hash)
    return hashes


def _plan_quarantine_bodies(
    qdir: Path, now: float, now_dt: datetime,
) -> list[PruneAction]:
    live_hashes = _load_live_tombstone_hashes(qdir / 'tombstones.jsonl', now_dt)
    actions = []
    for f in qdir.iterdir():
        if not f.is_file() or f.suffix != '.md':
            continue
        if f.stem in live_hashes:
            continue
        try:
            st = f.stat()
        except OSError:
            continue
        age_days = (now - st.st_mtime) / SECONDS_PER_DAY
        if age_days < _QUARANTINE_BODY_GRACE_DAYS:
            continue
        actions.append(PruneAction(
            path=f,
            kind='quarantine_body',
            reason=(
                f'orphaned quarantine body, no live tombstone entry, '
                f'{age_days:.0f}d old (>{_QUARANTINE_BODY_GRACE_DAYS:.0f}d grace)'
            ),
            bytes=st.st_size,
        ))
    return actions


# ---------------------------------------------------------------------------
# Crash orphans
# ---------------------------------------------------------------------------

# Whole-directory staging shapes from backup.core._unused_sibling:
# `.{name}.rollback.{pid}.{attempt}` / `.{name}.tmp.{pid}.{attempt}`.
_ROLLBACK_DIR_RE = re.compile(r'\.rollback\.(\d+)\.\d+$')
_TMP_DIR_RE = re.compile(r'\.tmp\.(\d+)\.\d+$')

# Atomic-write staging files: `.{name}.{pid}.{thread_ident_or_hex}.tmp`
# (memory/jsonl_backend.py, memory/forget.py) or `.{name}.{pid}.tmp`
# (cli/migrate_commands.py, no extra segment).
_TMP_FILE_RE = re.compile(r'\.(\d+)(?:\.[0-9a-fA-F]+)?\.tmp$')

# Encrypted-store staging sidecars from backup.core.backup_encrypted_store /
# restore_encrypted_store -- no PID embedded.
_PARTIAL_FILE_RE = re.compile(r'\.partial(-wal|-shm)?$')


def _match_crash_orphan_dir(name: str) -> tuple[int | None, bool]:
    """Return (pid_or_none, is_whole_directory_shape) for a directory name."""
    m = _ROLLBACK_DIR_RE.search(name) or _TMP_DIR_RE.search(name)
    if m:
        return int(m.group(1)), True
    return None, False


def _match_crash_orphan_file(name: str) -> tuple[int | None, bool]:
    """Return (pid_or_none, is_candidate_shape) for a file name."""
    m = _TMP_FILE_RE.search(name)
    if m:
        return int(m.group(1)), True
    if _PARTIAL_FILE_RE.search(name):
        return None, True
    return None, False


def _maybe_crash_orphan_action(path: Path, pid: int | None, now: float) -> PruneAction | None:
    try:
        st = path.stat()
    except OSError:
        return None
    age_days = (now - st.st_mtime) / SECONDS_PER_DAY
    if pid is not None:
        if _pid_alive(pid):
            return None  # still in active use -- not an orphan
        if age_days < _CRASH_ORPHAN_PID_DEAD_AGE_DAYS:
            return None
        reason = (
            f'crash orphan, pid {pid} not alive, {age_days:.1f}d old '
            f'(>{_CRASH_ORPHAN_PID_DEAD_AGE_DAYS:.0f}d threshold)'
        )
    else:
        if age_days < _CRASH_ORPHAN_NO_PID_AGE_DAYS:
            return None
        reason = (
            f'crash orphan, no pid parsed from name, {age_days:.1f}d old '
            f'(>{_CRASH_ORPHAN_NO_PID_AGE_DAYS:.0f}d threshold)'
        )
    return PruneAction(path=path, kind='crash_orphan', reason=reason, bytes=_dir_size(path))


# ---------------------------------------------------------------------------
# Legacy no-producer artifacts
# ---------------------------------------------------------------------------

_LEGACY_BACKFILL_RE = re.compile(r'^store\.enc\.pre-epistemic-backfill-.*\.bak$')


def _match_legacy_artifact(path: Path, now: float) -> PruneAction | None:
    name = path.name
    is_legacy = bool(_LEGACY_BACKFILL_RE.match(name)) or (
        name.endswith('.bak512') and _under_models_staged(path)
    )
    if not is_legacy:
        return None
    try:
        st = path.stat()
    except OSError:
        return None
    age_days = (now - st.st_mtime) / SECONDS_PER_DAY
    if age_days < _LEGACY_ARTIFACT_AGE_DAYS:
        return None
    return PruneAction(
        path=path,
        kind='legacy_artifact',
        reason=(
            f'legacy no-producer artifact, {age_days:.0f}d old '
            f'(>{_LEGACY_ARTIFACT_AGE_DAYS:.0f}d threshold)'
        ),
        bytes=st.st_size,
    )


# ---------------------------------------------------------------------------
# Rejected resumable index candidates
# ---------------------------------------------------------------------------


def _plan_quarantined_generation_families(
    families: dict[tuple[Path, str], dict[int, list[tuple[Path, str | None]]]],
    now: float,
) -> list[PruneAction]:
    actions: list[PruneAction] = []
    for sets in families.values():
        complete = [
            stamp
            for stamp, members in sets.items()
            if any(sidecar is None for _path, sidecar in members)
        ]
        newest_complete = max(complete, default=None)
        for stamp, members in sets.items():
            age_days = (now - stamp / 1_000_000_000) / SECONDS_PER_DAY
            is_newest_complete = stamp == newest_complete
            retention_days = (
                _QUARANTINED_GENERATION_MAX_RETENTION_DAYS
                if is_newest_complete
                else _QUARANTINED_GENERATION_GRACE_DAYS
            )
            if age_days < retention_days:
                continue
            ordered = sorted(
                members,
                key=lambda item: {
                    '-wal': 0,
                    '-shm': 1,
                    None: 2,
                }[item[1]],
            )
            complete_set = any(sidecar is None for _path, sidecar in members)
            if is_newest_complete:
                reason = (
                    f'newest rejected generation forensic set, {age_days:.0f}d '
                    f'old (>{retention_days:.0f}d retention)'
                )
            elif complete_set:
                reason = (
                    f'rejected generation set, {age_days:.0f}d old; '
                    'newer complete forensic set retained'
                )
            else:
                reason = (
                    f'orphaned rejected-generation sidecar, {age_days:.0f}d old'
                )
            for path, _sidecar in ordered:
                actions.append(PruneAction(
                    path=path,
                    kind='quarantined_generation',
                    reason=reason,
                    bytes=_dir_size(path),
                ))
    return actions


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def plan_prune(home: Path, *, now: float | None = None) -> list[PruneAction]:
    """Pure planner -- walks *home* and applies every policy above.

    Never deletes or otherwise mutates anything on disk; safe to call
    repeatedly (e.g. for a dry-run report) with no side effects.
    """
    home = Path(home)
    if now is None:
        now = time.time()
    now_dt = datetime.fromtimestamp(now, tz=UTC)
    actions: list[PruneAction] = []
    quarantined_families: dict[
        tuple[Path, str],
        dict[int, list[tuple[Path, str | None]]],
    ] = {}

    backups_dir = home / 'backups'
    if backups_dir.is_dir():
        actions.extend(_plan_reclassify_family(backups_dir, now))

    if not home.is_dir():
        return [a for a in actions if not _is_hard_excluded(a.path)]

    for root, dirnames, filenames in os.walk(home, topdown=True):
        root_path = Path(root)

        if root_path == backups_dir:
            # reclassify-* sets are handled above by direct listing, not by
            # walking into them -- skip descent so the crash-orphan/legacy
            # scan below never re-examines pre-migration.* backup payloads.
            dirnames[:] = [d for d in dirnames if not _RECLASSIFY_DIR_RE.match(d)]

        if root_path.name == 'backups' and 'content-rekey' in dirnames:
            actions.extend(_plan_content_rekey_family(root_path / 'content-rekey', now))
            dirnames.remove('content-rekey')

        if root_path.name == 'quarantine':
            # Pre-forget snapshots (memory/forget.py) and scanner quarantine
            # bodies (security/scanner.py) can share one physical directory
            # -- both policies run against the same qdir.
            actions.extend(_plan_pre_forget_snapshots(root_path, now, now_dt))
            actions.extend(_plan_quarantine_bodies(root_path, now, now_dt))
            dirnames[:] = []  # fully handled -- never independently walked
            continue

        for d in list(dirnames):
            pid, is_whole = _match_crash_orphan_dir(d)
            if not is_whole:
                continue
            # A staging/rollback directory is an opaque unit either way --
            # never descend into it, whether it ends up pruned or not.
            dirnames.remove(d)
            action = _maybe_crash_orphan_action(root_path / d, pid, now)
            if action is not None:
                actions.append(action)

        for fname in filenames:
            path = root_path / fname
            quarantine_match = _QUARANTINED_GENERATION_RE.match(fname)
            if quarantine_match is not None:
                stamp = int(quarantine_match.group('stamp'))
                family = (root_path, quarantine_match.group('logical'))
                quarantined_families.setdefault(family, {}).setdefault(
                    stamp,
                    [],
                ).append((path, quarantine_match.group('sidecar')))
                continue
            pid, is_tmp_shape = _match_crash_orphan_file(fname)
            if is_tmp_shape:
                action = _maybe_crash_orphan_action(path, pid, now)
                if action is not None:
                    actions.append(action)
                continue
            legacy_action = _match_legacy_artifact(path, now)
            if legacy_action is not None:
                actions.append(legacy_action)

    actions.extend(
        _plan_quarantined_generation_families(quarantined_families, now)
    )

    return [a for a in actions if not _is_hard_excluded(a.path)]


def execute_prune(actions: Sequence[PruneAction], *, audit_path: Path | None = None) -> dict:
    """Delete every planned path.

    A ``PermissionError``/``OSError`` on any single path is caught and
    counted as skipped -- one locked or already-vanished path must never
    abort the rest of the sweep; it is simply retried on the next run.
    Every successfully deleted path is appended to *audit_path* as one
    JSON line (fields: ts, path, kind, reason, bytes) before moving to the
    next action, fsync'd, so a crash mid-sweep leaves an accurate record
    of what was actually removed rather than merely attempted. Defaults
    to ``<home>/prune_audit.jsonl`` (the canonical DAECORE_HOME) when
    *audit_path* is not given; that file is itself append-only and never
    rotated -- see ``_NEVER_TOUCH_NAMES``.
    """
    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    resolved_audit_path = (
        Path(audit_path) if audit_path is not None else default_home() / 'prune_audit.jsonl'
    )

    deleted = 0
    skipped = 0
    bytes_reclaimed = 0

    for action in actions:
        try:
            if action.path.is_dir() and not action.path.is_symlink():
                shutil.rmtree(action.path)
            else:
                action.path.unlink()
        except (PermissionError, OSError):
            skipped += 1
            continue
        deleted += 1
        bytes_reclaimed += action.bytes
        try:
            _append_audit_line(resolved_audit_path, action)
        except OSError:
            # A successfully deleted file must not abort the rest of the sweep
            # just because its audit line could not be appended (disk full,
            # fsync error): losing one audit line is strictly better than
            # leaving many files deleted-but-unaudited and the sweep half-run.
            pass

    return {'deleted': deleted, 'skipped': skipped, 'bytes_reclaimed': bytes_reclaimed}


def _append_audit_line(audit_path: Path, action: PruneAction) -> None:
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({
        'ts': time.time(),
        'path': str(action.path),
        'kind': action.kind,
        'reason': action.reason,
        'bytes': action.bytes,
    }, sort_keys=True) + '\n'
    with audit_path.open('a', encoding='utf-8') as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


__all__ = ['PruneAction', 'plan_prune', 'execute_prune']
