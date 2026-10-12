"""Owned recovery cleanup and the common work-area collector.

The planner lists exact producer roots: completed reclassification backups,
rejected generations beside a configured index, and explicitly released work.
It never searches the whole home for temporary-looking names. Unknown legacy
files, manual recovery trees, models, canonical state and history stay intact.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import stat
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from pathlib import Path

from daecore.file_hash import sha256_file
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.paths import home as default_home
from daecore.work import WorkArea, WorkError, WorkRemoval, WorkResult

SECONDS_PER_DAY: float = 86400.0
_AUDIT_SCHEMA_VERSION = 2
_CENSUS_SECONDS = 2.0
_MAX_FAMILY_SETS = 4096
_MAX_FAMILY_FILES = 128
_MAX_PRUNE_ACTIONS = 128
_REMOVAL_SECONDS = 2.0

# Family retention (reclassify-* directories): newest set always kept; 2nd/3rd newest
# kept unless older than this many days; 4th-newest and beyond always
# pruned. See module docstring for the full policy statement.
_FAMILY_KEEP_UNCONDITIONAL = 1
_FAMILY_KEEP_CONDITIONAL = 3  # sets 1..3 (0-indexed 0..2) are keepable at all
_FAMILY_AGE_PRUNE_DAYS = 30.0

# Rejected candidate forensics -- see module docstring, quarantined_generation.
_QUARANTINED_GENERATION_GRACE_DAYS = 7.0
_QUARANTINED_GENERATION_MAX_RETENTION_DAYS = 30.0



@dataclasses.dataclass(frozen=True)
class PruneAction:
    """One artifact a sweep would remove, and why.

    ``bytes`` is the logical file size (a single file's size for a
    file-kind action; the sum of every file under it for a directory-kind
    action), not physically freed disk blocks. Used only for reporting,
    never for the prune decision.

    ``preimage`` freezes what the planner saw. Execution re-reads it and skips
    any path that changed in between, so a preview a person reviewed can never
    delete something else by the time they approve it.
    """

    path: Path
    kind: str
    reason: str
    bytes: int
    preimage: tuple | None = None
    owner_home: Path | None = None
    index_base: Path | None = None
    work: WorkRemoval | None = None
    size_known: bool = True


class PrunePlan(list[PruneAction]):
    """Selected artifacts plus owners whose inspection could not finish."""

    def __init__(self, actions=(), *, outcomes=()):
        super().__init__(actions)
        self.outcomes: list[WorkResult] = list(outcomes)


def _path_preimage(path: Path) -> tuple | None:
    """An exact content and structure identity for one planned path.

    Returns None when the path cannot be stat'd, which execution treats as a
    changed candidate and skips.
    """
    try:
        stat = path.lstat()
        if path.is_symlink() or getattr(stat, 'st_file_attributes', 0) & 0x400:
            return None
        if not path.is_dir():
            digest = sha256_file(path)
            after = path.stat()
            if (
                (after.st_dev, after.st_ino) != (stat.st_dev, stat.st_ino)
                or after.st_size != stat.st_size
                or after.st_mtime_ns != stat.st_mtime_ns
            ):
                return None
            return (
                'file',
                stat.st_dev, stat.st_ino,
                stat.st_size,
                int(stat.st_mtime_ns),
                digest,
            )

        digest = hashlib.sha256()
        digest.update(b'directory\0')
        for root, directories, files in os.walk(path, topdown=True, followlinks=False):
            directories.sort()
            files.sort()
            root_path = Path(root)
            for name in tuple(directories) + tuple(files):
                child = root_path / name
                relative = child.relative_to(path).as_posix().encode(
                    'utf-8', errors='surrogateescape',
                )
                child_stat = child.lstat()
                digest.update(f'{child_stat.st_dev}:{child_stat.st_ino}:'.encode('ascii'))
                digest.update(len(relative).to_bytes(8, 'big'))
                digest.update(relative)
                digest.update(int(child_stat.st_mtime_ns).to_bytes(8, 'big', signed=True))
                if getattr(child_stat, 'st_file_attributes', 0) & 0x400:
                    return None
                if child.is_symlink():
                    target = os.readlink(child).encode(
                        'utf-8', errors='surrogateescape',
                    )
                    digest.update(b'link\0' + len(target).to_bytes(8, 'big') + target)
                    if name in directories:
                        directories.remove(name)
                    continue
                if child.is_dir():
                    digest.update(b'dir\0')
                    continue
                digest.update(b'file\0')
                digest.update(child_stat.st_size.to_bytes(8, 'big'))
                with child.open('rb') as handle:
                    while chunk := handle.read(1024 * 1024):
                        digest.update(chunk)
                after = child.stat()
                if (
                    (after.st_dev, after.st_ino) != (child_stat.st_dev, child_stat.st_ino)
                    or after.st_size != child_stat.st_size
                    or after.st_mtime_ns != child_stat.st_mtime_ns
                ):
                    return None
        after_root = path.stat()
        if ((after_root.st_dev, after_root.st_ino) != (stat.st_dev, stat.st_ino)
                or after_root.st_mtime_ns != stat.st_mtime_ns):
            return None
        return ('directory', stat.st_dev, stat.st_ino, int(stat.st_mtime_ns), digest.hexdigest())
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Hard exclusions
# ---------------------------------------------------------------------------

_NEVER_TOUCH_NAMES = frozenset({
    # Telemetry/event logs -- retention belongs to the owning subsystem.
    'queries.jsonl',
    'audit.jsonl',
    # Encrypted final-erasure authority. It owns pending requests, receipts,
    # and permanent markers as one database.
    'erasure.enc',
    'erasure.enc-wal',
    'erasure.enc-shm',
    # Encrypted store + sidecars, cross-process locks, operator config.
    'store.enc',
    'store.enc-wal',
    'store.enc-shm',
    '.store.lock',
    'daemon.pid',
    '.daemon.pid.publish.lock',
    'daemon.lock',
    'update.lock',
    'spawn.lock',
    'config.toml',
    'scheduler_state.json',
    'resource-usage.json',
    # This module's own audit trail -- append-only, never rotated.
    'prune_audit.jsonl',
})

# Name prefixes that must survive WITH a rotation suffix appended
# (observability/rotate.py's FIFO rotation appends .1, .2, .3, ...).
_NEVER_TOUCH_PREFIXES = (
    'reindex_events.jsonl',
    'daemon_events.jsonl',
    'mcp_events.jsonl',
    'tool-usage.sqlite3',
    'index.db',
)


def _under_managed_models(path: Path) -> bool:
    """True beneath a model bundle root the janitor must never plan against.

    ``models/managed`` is the current managed-bundle layout; ``models/staged``
    is the retired predecessor layout retained for offline recovery. The
    janitor stays out of both so model bytes and resumable download scratch
    are never mistaken for crash orphans."""
    parts = path.parts
    return any(
        parts[i] == 'models' and parts[i + 1] in ('managed', 'staged')
        for i in range(len(parts) - 1)
    )


def _is_hard_excluded(path: Path) -> bool:
    """Single choke point: True if *path* must never be planned for deletion.

    Every policy funnels its candidates through this before they become a
    PruneAction the caller sees -- see module docstring.
    """
    name = path.name
    if _under_managed_models(path):
        return True
    if _QUARANTINED_GENERATION_RE.match(name):
        return False
    if name in _NEVER_TOUCH_NAMES:
        return True
    if any(name.startswith(prefix) for prefix in _NEVER_TOUCH_PREFIXES):
        return True
    return False


_QUARANTINED_GENERATION_RE = re.compile(
    r'^(?P<logical>.+)\.gen-(?P<generation>\d+)'
    r'\.quarantined-(?P<stamp>\d+)(?P<sidecar>-wal|-shm)?$'
)

# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Family retention: reclassify-* backups
# ---------------------------------------------------------------------------

_RECLASSIFY_DIR_RE = re.compile(r'^reclassify-(\d{8}T\d{6}Z)$')
_RECLASSIFY_PAYLOAD_RE = re.compile(r'^pre-restamp\.\d+(?:-\d+)?\.store\.enc$')


def _plan_reclassify_family(backups_dir: Path, now: float) -> PrunePlan:
    sets: list[tuple[Path, float, list[tuple[Path, int]], bool]] = []
    actions = PrunePlan()
    deadline = time.monotonic() + _CENSUS_SECONDS
    if not backups_dir.exists():
        return actions
    if backups_dir.is_symlink() or getattr(backups_dir.lstat(), 'st_file_attributes', 0) & 0x400:
        raise WorkError('backup directory was replaced or linked')
    with os.scandir(backups_dir) as children:
        for item in children:
            child = backups_dir / item.name
            if time.monotonic() >= deadline or len(sets) + len(actions) >= _MAX_FAMILY_SETS:
                actions.outcomes.append(WorkResult(backups_dir, 'deferred', 'backup inspection budget reached; later sets remain pending'))
                break
            m = _RECLASSIFY_DIR_RE.fullmatch(child.name)
            if not m:
                continue
            try:
                created = datetime.strptime(m.group(1), '%Y%m%dT%H%M%SZ').replace(tzinfo=UTC)
            except ValueError:
                continue
            completed = []
            wholly_owned = True
            empty = True
            try:
                info = child.lstat()
                if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                    continue
                with os.scandir(child) as entries:
                    for item in entries:
                        entry = child / item.name
                        empty = False
                        if time.monotonic() >= deadline or len(completed) >= _MAX_FAMILY_FILES:
                            wholly_owned = False
                            actions.outcomes.append(WorkResult(child, 'deferred', 'backup member inspection budget reached'))
                            break
                        if not _RECLASSIFY_PAYLOAD_RE.fullmatch(entry.name):
                            wholly_owned = False
                            continue
                        try:
                            info = entry.lstat()
                        except FileNotFoundError:
                            wholly_owned = False
                            actions.outcomes.append(WorkResult(entry, 'absent', 'backup was already removed'))
                            continue
                        if (stat.S_ISREG(info.st_mode) and info.st_size > 0
                                and not getattr(info, 'st_file_attributes', 0) & 0x400):
                            completed.append((entry, info.st_size))
                        else:
                            wholly_owned = False
            except FileNotFoundError:
                actions.outcomes.append(WorkResult(child, 'absent', 'backup set was already removed'))
                continue
            except OSError as exc:
                actions.outcomes.append(WorkResult(child, 'failed', f'backup inspection: {exc}'))
                continue
            if empty:
                actions.append(PruneAction(child, 'empty_reclassify_backup', 'an interrupted backup created no files', 0))
                continue
            if not completed:
                continue
            sets.append((child, created.timestamp(), completed, wholly_owned))
    sets.sort(key=lambda item: item[1], reverse=True)  # newest first
    ages_days = [(now - item[1]) / SECONDS_PER_DAY for item in sets]
    total = len(sets)
    for idx in _retained_indices_to_prune(ages_days):
        set_path, _ts, completed, wholly_owned = sets[idx]
        reason = (
            f'set {idx + 1} of {total} in family, {ages_days[idx]:.0f}d old '
            f'(keep {_FAMILY_KEEP_CONDITIONAL} / {_FAMILY_AGE_PRUNE_DAYS:.0f}d)'
        )
        # Unknown members do not grant custody of the directory, and do not
        # exempt completed snapshots from their existing retention policy.
        for path, size in [(set_path, sum(size for _path, size in completed))] if wholly_owned else completed:
            actions.append(PruneAction(
                path=path,
                kind='reclassify_backup' if wholly_owned else 'reclassify_backup_file',
                reason=reason,
                bytes=size,
            ))
    return actions


# ---------------------------------------------------------------------------
def _plan_quarantined_generation_families(
    families: dict[tuple[Path, str], dict[int, list[tuple[Path, str | None]]]],
    now: float,
) -> PrunePlan:
    actions = PrunePlan()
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
                try:
                    size = path.stat().st_size
                except FileNotFoundError:
                    actions.outcomes.append(WorkResult(path, 'absent', 'index artifact was already removed'))
                    continue
                except OSError as exc:
                    actions.outcomes.append(WorkResult(path, 'failed', f'index artifact inspection: {exc}'))
                    continue
                actions.append(PruneAction(
                    path=path,
                    kind='quarantined_generation',
                    reason=reason,
                    bytes=size,
                ))
    return actions


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _plan_owned_artifacts(
    home: Path, *, now: float | None = None, index_paths: Sequence[Path] = (),
) -> PrunePlan:
    home = Path(home).absolute()
    now = time.time() if now is None else now
    actions = PrunePlan()
    backups = home / 'backups'
    try:
        planned = _plan_reclassify_family(backups, now)
        actions.extend(
            dataclasses.replace(action, owner_home=home)
            for action in planned
        )
        actions.outcomes.extend(planned.outcomes)
    except (OSError, WorkError) as exc:
        actions.outcomes.append(WorkResult(backups, 'failed', f'backup inspection: {exc}'))
    bases = tuple(Path(p).absolute() for p in index_paths) or (home / 'index.db',)
    for base in dict.fromkeys(bases):
        try:
            planned = _plan_index_family(base, now)
            actions.extend(dataclasses.replace(action, owner_home=home, index_base=base) for action in planned)
            actions.outcomes.extend(planned.outcomes)
        except (OSError, WorkError) as exc:
            actions.outcomes.append(WorkResult(base, 'failed', f'index artifact inspection: {exc}'))
    return PrunePlan((action for action in actions if not _is_hard_excluded(action.path)), outcomes=actions.outcomes)


def _plan_index_family(base: Path, now: float) -> PrunePlan:
    parent = base.parent
    plan = PrunePlan()
    if not parent.exists():
        return plan
    if parent.is_symlink() or getattr(parent.lstat(), 'st_file_attributes', 0) & 0x400:
        raise WorkError('index publication directory was replaced or linked')
    members = {}
    deadline = time.monotonic() + _CENSUS_SECONDS
    with os.scandir(parent) as children:
        for child in children:
            if time.monotonic() >= deadline or len(members) >= _MAX_FAMILY_SETS:
                plan.outcomes.append(WorkResult(base, 'deferred', 'index artifact inspection budget reached'))
                break
            match = _QUARANTINED_GENERATION_RE.fullmatch(child.name)
            if match is None or match['logical'] != base.name:
                continue
            candidate = parent / child.name
            try:
                info = child.stat(follow_symlinks=False)
            except FileNotFoundError:
                plan.outcomes.append(WorkResult(candidate, 'absent', 'index artifact was already removed'))
                continue
            if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                continue
            members[candidate] = (int(match['stamp']), match['sidecar'])
    # A truncated census must never mistake a sidecar for an orphan simply
    # because its primary file fell on the next page.
    for candidate, (stamp, sidecar) in tuple(members.items()):
        if sidecar is not None:
            primary = candidate.with_name(candidate.name[:-len(sidecar)])
            try:
                info = primary.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400:
                members[primary] = (stamp, None)
    families = {}
    for candidate, (stamp, sidecar) in members.items():
        families.setdefault((parent, base.name), {}).setdefault(stamp, []).append((candidate, sidecar))
    planned = _plan_quarantined_generation_families(families, now)
    plan.extend(planned)
    plan.outcomes.extend(planned.outcomes)
    return plan


def plan_prune(
    home: Path, *, now: float | None = None, index_paths: Sequence[Path] = (),
) -> PrunePlan:
    """Preview owned release decisions without writing or provisioning state."""
    home = Path(home).absolute()
    planned = _plan_owned_artifacts(home, now=now, index_paths=index_paths)
    actions = PrunePlan((
        dataclasses.replace(action, preimage=_path_preimage(action.path))
        for action in planned
    ), outcomes=planned.outcomes)
    primary = WorkArea(home)
    areas = [primary]
    try:
        areas.extend(primary.publication_areas())
    except (OSError, WorkError) as exc:
        actions.outcomes.append(WorkResult(primary.root, 'failed', f'publication inspection: {exc}'))
    for area in areas:
        try:
            actions.extend(PruneAction(candidate.path, 'work_group', candidate.reason, 0,
                                      owner_home=home, work=candidate, size_known=False)
                           for candidate in area.planned_removals())
        except TimeoutError as exc:
            actions.outcomes.append(WorkResult(area.root, 'deferred', f'work inspection: {exc}'))
        except (OSError, WorkError) as exc:
            actions.outcomes.append(WorkResult(area.root, 'failed', f'work inspection: {exc}'))
    return actions


def _owned_action(action: PruneAction) -> bool:
    if action.owner_home is None:
        return False
    home = action.owner_home.absolute()
    if action.kind in {'reclassify_backup', 'empty_reclassify_backup'}:
        return action.path.parent == home / 'backups' and bool(_RECLASSIFY_DIR_RE.fullmatch(action.path.name))
    if action.kind == 'reclassify_backup_file':
        return (
            action.path.parent.parent == home / 'backups'
            and bool(_RECLASSIFY_DIR_RE.fullmatch(action.path.parent.name))
            and bool(_RECLASSIFY_PAYLOAD_RE.fullmatch(action.path.name))
        )
    if action.kind == 'quarantined_generation' and action.index_base is not None:
        match = _QUARANTINED_GENERATION_RE.fullmatch(action.path.name)
        return bool(match and match['logical'] == action.index_base.name and action.path.parent == action.index_base.parent)
    return False


def _delete_owned_actions(
    actions: Sequence[PruneAction], backup_lease: Callable[..., AbstractContextManager] | None,
    *, previewed: bool = True,
) -> tuple[WorkResult, ...]:
    """Select once per owner lease; manual approvals retain exact byte checks."""
    from daecore._exclusive_lock import LockHeldError
    from daecore.storage.index.generations import GenerationLeaseHeldError, generation_lease

    groups = {}
    results = {}
    diagnostics = []
    for index, action in enumerate(actions):
        if not _owned_action(action) or _is_hard_excluded(action.path):
            results[index] = WorkResult(action.path, 'retained', 'the action has no matching producer ownership')
        elif action.index_base is None and backup_lease is None:
            results[index] = WorkResult(action.path, 'retained', 'the backup owner has not supplied its lease')
        else:
            groups.setdefault((action.owner_home, action.index_base), []).append((index, action))
    for (home, index_base), members in groups.items():
        lease = (generation_lease(index_base) if index_base is not None else
                 backup_lease(home, operation='backup retention', timeout_seconds=0))
        try:
            with lease:
                current_plan = (_plan_index_family(index_base, time.time()) if index_base else
                                _plan_reclassify_family(home / 'backups', time.time()))
                diagnostics.extend(current_plan.outcomes)
                current = {(candidate.path, candidate.kind) for candidate in current_plan}
                deadline = time.monotonic() + _REMOVAL_SECONDS
                for index, action in members:
                    try:
                        if time.monotonic() >= deadline:
                            result = WorkResult(action.path, 'deferred', 'artifact removal budget reached')
                        elif not action.path.exists():
                            result = WorkResult(action.path, 'absent', 'already removed')
                        elif (action.path, action.kind) not in current:
                            result = WorkResult(action.path, 'retained', 'the owner still needs this artifact')
                        elif previewed and (action.preimage is None or _path_preimage(action.path) != action.preimage):
                            result = WorkResult(action.path, 'changed', 'artifact changed since preview')
                        elif action.kind == 'reclassify_backup':
                            with WorkArea.for_publication(home, action.path).allocate(
                                'backup-prune', reason=action.reason,
                            ) as work:
                                os.replace(action.path, work.payload)
                            result = dataclasses.replace(work.cleanup, path=action.path)
                        else:
                            if action.kind == 'empty_reclassify_backup':
                                action.path.rmdir()  # Never descend if anything appeared.
                            else:
                                action.path.unlink()
                            result = WorkResult(action.path, 'removed', action.reason, action.bytes)
                    except (OSError, WorkError) as exc:
                        result = WorkResult(action.path, 'failed', str(exc))
                    results[index] = result
        except (LockHeldError, GenerationLeaseHeldError):
            results.update((index, WorkResult(action.path, 'deferred', 'the producer or a reader is active'))
                           for index, action in members if index not in results)
        except (OSError, WorkError) as exc:
            results.update((index, WorkResult(action.path, 'failed', str(exc)))
                           for index, action in members if index not in results)
    return (*[results[index] for index in range(len(actions))], *diagnostics)


def _summarize(results: Sequence[WorkResult]) -> dict:
    counts = {name: 0 for name in ('absent', 'retained', 'deferred', 'changed', 'removed', 'failed')}
    errors = []
    reclaimed = 0
    cache_entries_removed = 0
    files_removed = 0
    for result in results:
        counts[result.status] += 1
        reclaimed += result.bytes_removed
        if result.kind == 'cache_entries':
            cache_entries_removed += result.entries_removed
        files_removed += result.status == 'removed' and result.kind != 'cache_entries'
        if result.status == 'failed':
            errors.append(f'{result.path}: {result.reason}')
    return {
        **counts, 'deleted': files_removed, 'cache_entries_removed': cache_entries_removed,
        'skipped': sum(counts[name] for name in ('absent', 'retained', 'deferred', 'changed')),
        'bytes_reclaimed': reclaimed, 'errors': tuple(errors),
        'outcomes': tuple(results),
    }


def execute_prune(
    actions: Sequence[PruneAction], *, audit_path: Path | None = None,
    backup_lease: Callable[..., AbstractContextManager] | None = None,
    owner_collections: Sequence[tuple[Path, Callable[[], Iterable[WorkResult]]]] = (),
) -> dict:
    """Revalidate ownership, release policy and preimage under the owner's lease."""
    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    destination = Path(audit_path) if audit_path is not None else default_home() / 'prune_audit.jsonl'
    return _audited(destination, lambda: _execute_actions(actions, backup_lease, owner_collections))


def _execute_actions(actions, backup_lease, owner_collections):
    from daecore._exclusive_lock import LockHeldError

    results = list(actions.outcomes) if isinstance(actions, PrunePlan) else []
    results.extend(_delete_owned_actions([action for action in actions if action.work is None], backup_lease))
    for action in actions:
        if action.work is not None and action.owner_home is not None:
            try:
                primary = WorkArea(action.owner_home)
                area = primary if action.work.path.parent == primary.root else next(
                    (area for area in primary.publication_areas() if area.root == action.work.path.parent), None,
                )
                result = (area.remove(action.work) if area is not None else
                          WorkResult(action.path, 'changed', 'publication boundary is no longer registered'))
            except LockHeldError:
                result = WorkResult(action.path, 'deferred', 'the work owner or a reader is active')
            except (OSError, WorkError) as exc:
                result = WorkResult(action.path, 'failed', str(exc))
            results.append(result)
    results.extend(_collect_owners(owner_collections))
    return results, {action.path: action for action in actions}


def collect_released_work(home: Path, *, index_paths: Sequence[Path] = ()) -> dict:
    """A short scheduler pass; canonical stores are never opened here."""
    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    from daecore.storage.index.shared_generations import collect_shared_storage

    def collect():
        results = list(released_work(home))
        results.extend(_collect_owners((path, lambda path=path: collect_shared_storage(path)) for path in index_paths))
        return results, {}

    return _audited(Path(home) / 'prune_audit.jsonl', collect)


def released_work(home: Path) -> tuple[WorkResult, ...]:
    """Collect released files for an admitted, audited maintenance caller."""
    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    from daecore._atomic_file import collect_publication_work

    area = WorkArea(home)
    return tuple(_collect_owners((
        (area.root, area.collect),
        (area.root, area.collect_publications),
        (area.root, collect_publication_work),
    )))


def _collect_owners(owner_collections):
    for owner_path, collect in owner_collections:
        try:
            yield from collect()
        except Exception as exc:  # noqa: BLE001 - one owner failing is reported for retry; the rest still run
            yield WorkResult(owner_path, 'failed', f'cleanup owner: {exc}')


def collect_disposable(
    home: Path, *, index_paths: Sequence[Path] = (),
    backup_lease: Callable[..., AbstractContextManager] | None = None,
    owner_collections: Sequence[tuple[Path, Callable[[], Iterable[WorkResult]]]] = (),
) -> dict:
    """Run independent cleanup owners and report failures for bounded retry."""
    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    home = Path(home).absolute()
    return _audited(home / 'prune_audit.jsonl', lambda: _collect_disposable(home, index_paths, backup_lease, owner_collections))


def _collect_disposable(home, index_paths, backup_lease, owner_collections):
    results = []
    actions = []
    try:
        planned = _plan_owned_artifacts(home, index_paths=index_paths)
        results.extend(planned.outcomes)
        actions = planned[:_MAX_PRUNE_ACTIONS]
        results.extend(_delete_owned_actions(actions, backup_lease, previewed=False))
    except Exception as exc:  # noqa: BLE001 - one owner failing is reported for retry; the rest still run
        results.append(WorkResult(home, 'failed', f'artifact owner: {exc}'))
    results.extend(_collect_owners(owner_collections))
    try:
        results.extend(released_work(home))
    except Exception as exc:  # noqa: BLE001 - one owner failing is reported for retry; the rest still run
        results.append(WorkResult(home / 'work', 'failed', f'work owner: {exc}'))
    return results, {action.path: action for action in actions}


_MAX_AUDIT_BYTES = 1024 * 1024


def _audit_event(receipt_id, path, kind, reason, size):
    return {'receipt_id': receipt_id, 'ts': time.time(), 'path': str(path),
            'kind': kind, 'reason': reason, 'bytes': size}


def _pending_audit_path(audit_path):
    root = audit_path.parent / 'work'
    try:
        info = root.lstat()
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise WorkError('cleanup audit work root was replaced or linked')
    name = hashlib.sha256(os.path.normcase(audit_path.name).encode('utf-8')).hexdigest()[:16]
    return root / f'.prune-audit-{name}.json'


def _save_audit_job(path, audit_path, phase, run_id, events):
    info = audit_path.stat()
    _persist_audit_job(path, {
        'schema': _AUDIT_SCHEMA_VERSION, 'audit_file': audit_path.name,
        'phase': phase, 'run_id': run_id, 'events': events,
        'delivery': {'file': [info.st_dev, info.st_ino], 'offset': info.st_size, 'seen': []},
    })


def _persist_audit_job(path, job):
    from daecore._atomic_file import publish_bytes

    job = _validate_audit_job(job)
    payload = json.dumps(job, sort_keys=True).encode('utf-8')
    if len(payload) > _MAX_AUDIT_BYTES or not publish_bytes(path, payload, owner_home=path.parent.parent):
        raise WorkError('cleanup audit work could not be persisted')


def _read_audit_job(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > _MAX_AUDIT_BYTES:
        raise WorkError('cleanup audit work was replaced or is oversized')
    try:
        job = json.loads(path.read_bytes())
    except (ValueError, UnicodeError) as exc:
        raise WorkError('cleanup audit work is unreadable') from exc
    return _validate_audit_job(job)


def _validate_audit_job(job):
    """One format for persisted results and their bounded replay."""
    if (
        not isinstance(job, dict) or type(job.get('schema')) is not int
        or job['schema'] not in {1, _AUDIT_SCHEMA_VERSION}
        or set(job) != {'schema', 'audit_file', 'phase', 'run_id', 'events'} | (
            {'delivery'} if job['schema'] == _AUDIT_SCHEMA_VERSION else set())
        or not isinstance(job['phase'], str) or job['phase'] not in {'prepared', 'completed'}
        or not isinstance(job['audit_file'], str) or not job['audit_file'] or Path(job['audit_file']).name != job['audit_file']
        or not isinstance(job['run_id'], str) or re.fullmatch(r'[0-9a-f]{32}', job['run_id']) is None
        or not isinstance(job['events'], list)
    ):
        raise WorkError('cleanup audit work has an invalid format')
    for index, event in enumerate(job['events']):
        if (
            not isinstance(event, dict) or set(event) != {'receipt_id', 'ts', 'path', 'kind', 'reason', 'bytes'}
            or event['receipt_id'] != f'{job["run_id"]}:{index}'
            or type(event['ts']) not in (int, float) or not math.isfinite(event['ts'])
            or any(not isinstance(event[name], str) for name in ('path', 'kind', 'reason'))
            or type(event['bytes']) is not int or event['bytes'] < 0
        ):
            raise WorkError('cleanup audit work contains an invalid event')
    if job['phase'] == 'prepared' and (len(job['events']) != 1
            or job['events'][0]['kind'] != 'cleanup_interrupted' or job['events'][0]['bytes'] != 0):
        raise WorkError('unfinished cleanup cannot claim a completed removal')
    if job['schema'] == 1:
        # The sole supported earlier consumer is a pending pre-offset receipt.
        # Locate its existing rows in bounded, persisted pages, then retire it.
        job = {**job, 'schema': _AUDIT_SCHEMA_VERSION,
               'delivery': {'file': None, 'offset': 0, 'seen': []}}
    delivery = job['delivery']
    if (not isinstance(delivery, dict) or set(delivery) != {'file', 'offset', 'seen'}
            or type(delivery['offset']) is not int or delivery['offset'] < 0
            or delivery['file'] is not None and (
                not isinstance(delivery['file'], list) or len(delivery['file']) != 2
                or any(type(value) is not int or value < 0 for value in delivery['file']))
            or not isinstance(delivery['seen'], list)
            or delivery['file'] is None and (delivery['offset'] != 0 or delivery['seen'])
            or any(type(value) is not int or not 0 <= value < len(job['events']) for value in delivery['seen'])
            or len(set(delivery['seen'])) != len(delivery['seen'])):
        raise WorkError('cleanup audit delivery position is invalid')
    return job


def _append_audit_events(audit_path, job, pending):
    """Resume at a durable position even after another owner appended to the log."""
    encoded = {event['receipt_id']: (index, (json.dumps(event, sort_keys=True) + '\n').encode('utf-8'))
               for index, event in enumerate(job['events'])}
    if not encoded:
        return
    delivery = job['delivery']
    seen = set(delivery['seen'])
    deadline = time.monotonic() + _CENSUS_SECONDS
    with audit_path.open('a+b') as handle:
        info = os.fstat(handle.fileno())
        identity = [info.st_dev, info.st_ino]
        if (delivery['file'] is not None and delivery['file'] != identity
                or delivery['offset'] > info.st_size):
            # A home copy or log replacement invalidates only the saved
            # position. Re-find this run's exact receipts in the new stream;
            # progress is persisted in bounded pages just as for older jobs.
            delivery = {'file': None, 'offset': 0, 'seen': []}
            seen.clear()
        handle.seek(delivery['offset'])
        while len(seen) < len(encoded):
            if handle.tell() > delivery['offset'] and time.monotonic() >= deadline:
                handle.flush()
                os.fsync(handle.fileno())
                job['delivery'] = {'file': identity, 'offset': handle.tell(), 'seen': sorted(seen)}
                _persist_audit_job(pending, job)
                raise TimeoutError('cleanup audit inspection is incomplete; retry resumes at its saved position')
            offset = handle.tell()
            line = handle.readline(_MAX_AUDIT_BYTES + 1)
            if not line:
                break
            if len(line) > _MAX_AUDIT_BYTES:
                raise WorkError('prune audit contains an oversized record')
            if not line.endswith(b'\n'):
                if not any(body.startswith(line) for index, body in encoded.values() if index not in seen):
                    raise WorkError('prune audit has an unrelated incomplete final record')
                handle.seek(offset)
                handle.truncate()  # Only this receipt's exact incomplete prefix.
                break
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                continue  # Never rewrite unrelated historical records.
            receipt_id = event.get('receipt_id') if isinstance(event, dict) else None
            if isinstance(receipt_id, str) and receipt_id in encoded:
                index, expected = encoded[receipt_id]
                if line != expected:
                    raise WorkError('a delivered cleanup receipt changed')
                seen.add(index)
        # Cursor evidence is durable only after the rows it certifies are.
        handle.flush()
        os.fsync(handle.fileno())
        if len(seen) == len(encoded):
            return
        handle.seek(0, os.SEEK_END)
        job['delivery'] = {'file': identity, 'offset': handle.tell(), 'seen': sorted(seen)}
        _persist_audit_job(pending, job)
        payload = b''.join(body for index, body in encoded.values() if index not in seen)
        if handle.write(payload) != len(payload):
            raise OSError('cleanup audit append was incomplete')
        handle.flush()
        os.fsync(handle.fileno())


def _audited(audit_path, run):
    from daecore._exclusive_lock import LockHeldError
    from daecore.path_lock import serialized_path

    audit_path = Path(audit_path).absolute()
    results = []
    try:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with serialized_path(audit_path, timeout_seconds=2.0):
            if os.path.lexists(audit_path):
                info = audit_path.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or getattr(info, 'st_file_attributes', 0) & 0x400:
                    raise WorkError('prune audit was replaced or linked')
            with audit_path.open('ab') as handle:
                handle.flush()
                os.fsync(handle.fileno())
            from daecore.work import sync_parent
            sync_parent(audit_path)
            # One serialized sink has at most one pending receipt. Its fixed
            # record is outside the operation quota, so a full work area can
            # still record and perform the cleanup that frees its capacity.
            pending = _pending_audit_path(audit_path)
            pending.parent.mkdir(mode=0o700, exist_ok=True)
            try:
                job = _read_audit_job(pending)
            except FileNotFoundError:
                pass
            except (OSError, WorkError) as exc:
                raise WorkError(f'preserved cleanup receipt requires review at {pending}: {exc}') from exc
            else:
                if Path(job['audit_file']) != Path(audit_path.name):
                    raise WorkError('pending cleanup receipt belongs to another audit file')
                _append_audit_events(audit_path, job, pending)
                pending.unlink()
            run_id = uuid.uuid4().hex
            interrupted = _audit_event(f'{run_id}:0', audit_path.parent,
                                       'cleanup_interrupted', 'cleanup was interrupted before its results were recorded; removal totals are unknown', 0)
            _save_audit_job(pending, audit_path, 'prepared', run_id, [interrupted])
            outcomes, actions = run()
            results = list(outcomes)
            events = []
            for result in results:
                if result.status == 'removed' or result.bytes_removed or result.entries_removed:
                    action = actions.get(result.path)
                    events.append(_audit_event(
                        f'{run_id}:{len(events)}', result.path,
                        action.kind if action else result.kind,
                        action.reason if action else result.reason, result.bytes_removed,
                    ))
            _save_audit_job(pending, audit_path, 'completed', run_id, events)
            _append_audit_events(audit_path, _read_audit_job(pending), pending)
            pending.unlink()
    except (TimeoutError, LockHeldError) as exc:
        results.append(WorkResult(audit_path, 'deferred', str(exc) or 'another cleanup owns the audit delivery'))
    except Exception as exc:  # noqa: BLE001 - audit delivery stays pending and is reported
        results.append(WorkResult(audit_path, 'failed', f'cleanup audit remains pending: {exc}'))
    return _summarize(results)


__all__ = ['PruneAction', 'PrunePlan', 'plan_prune', 'execute_prune', 'collect_disposable', 'collect_released_work', 'released_work']
