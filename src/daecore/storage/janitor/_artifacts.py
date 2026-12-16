"""Producer-owned diagnostic plans, exact previews and guarded removal."""
from __future__ import annotations

import dataclasses
import hashlib
import os
import re
import time
from collections.abc import Sequence
from pathlib import Path

from daecore import file_probe
from daecore.file_hash import sha256_file
from daecore.operation_files import WorkError, WorkRemoval, WorkResult

_CENSUS_SECONDS = 2.0
_MAX_FAMILY_SETS = 4096
_MAX_PRUNE_FAMILIES = 128
_REMOVAL_SECONDS = 2.0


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


def _file_stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class _DirectoryPreimage:
    """Hash one stable tree in sorted order without following its links."""

    def __init__(self, path):
        self.path = path
        self.digest = hashlib.sha256(b'directory\0')

    def _identify(self, child, info):
        relative = child.relative_to(self.path).as_posix().encode('utf-8', errors='surrogateescape')
        self.digest.update(f'{info.st_dev}:{info.st_ino}:'.encode('ascii'))
        self.digest.update(len(relative).to_bytes(8, 'big'))
        self.digest.update(relative)
        self.digest.update(int(info.st_mtime_ns).to_bytes(8, 'big', signed=True))

    def _file(self, child, info):
        self.digest.update(b'file\0')
        self.digest.update(info.st_size.to_bytes(8, 'big'))
        with child.open('rb') as handle:
            while chunk := handle.read(1024 * 1024):
                self.digest.update(chunk)
        return _file_stamp(child.stat()) == _file_stamp(info)

    def _child(self, child, directories):
        info = child.lstat()
        self._identify(child, info)
        if getattr(info, 'st_file_attributes', 0) & 0x400:
            return False
        if file_probe.path_is_symlink(child):
            target = os.readlink(child).encode('utf-8', errors='surrogateescape')
            self.digest.update(b'link\0' + len(target).to_bytes(8, 'big') + target)
            if child.name in directories:
                directories.remove(child.name)
            return True
        if file_probe.path_is_dir(child):
            self.digest.update(b'dir\0')
            return True
        return self._file(child, info)

    def read(self):
        for root, directories, files in file_probe.path_walk(self.path):
            directories.sort()
            files.sort()
            for name in tuple(directories) + tuple(files):
                if not self._child(Path(root) / name, directories):
                    return None
        return self.digest.hexdigest()


def preimage(path: Path) -> tuple | None:
    """An exact content and structure identity; unavailable or changed is None."""
    try:
        info = path.lstat()
        if file_probe.path_is_symlink(path) or getattr(info, 'st_file_attributes', 0) & 0x400:
            return None
        if not file_probe.path_is_dir(path):
            digest = sha256_file(path)
            if _file_stamp(path.stat()) != _file_stamp(info):
                return None
            return ('file', info.st_dev, info.st_ino, info.st_size, int(info.st_mtime_ns), digest)
        digest = _DirectoryPreimage(path).read()
        if digest is None:
            return None
        after = path.stat()
        if (after.st_dev, after.st_ino, after.st_mtime_ns) != (info.st_dev, info.st_ino, info.st_mtime_ns):
            return None
        return ('directory', info.st_dev, info.st_ino, int(info.st_mtime_ns), digest)
    except OSError:
        return None


_NEVER_TOUCH_NAMES = frozenset({
    # Telemetry/event logs -- retention belongs to the owning subsystem.
    'queries.jsonl',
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
    '.store.stopped.json',
    'daemon.pid',
    '.daemon.pid.publish.lock',
    'daemon.lock',
    'update.lock',
    'spawn.lock',
    'workspaces.toml',
    'config.toml',  # Preserve a retired registry until its rename is resolved.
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
    """True beneath the managed model bundle root the janitor never plans against.

    The janitor stays out of ``models/managed`` so model bytes and resumable
    download scratch are never mistaken for crash orphans."""
    parts = path.parts
    return any(
        parts[i] == 'models' and parts[i + 1] == 'managed'
        for i in range(len(parts) - 1)
    )


def protected(path: Path) -> bool:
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
    r'\.quarantined-(?P<identity>[0-9a-f]+)(?P<sidecar>-wal|-shm)?$'
)


def _diagnostic_primary(path: Path) -> Path:
    match = _QUARANTINED_GENERATION_RE.fullmatch(path.name)
    if match is None:
        raise WorkError('artifact is not a diagnostic family member')
    return path.with_name(path.name.removesuffix(match['sidecar'] or ''))

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def plan_owned(
    home: Path, *, now: float | None = None, index_paths: Sequence[Path] = (),
) -> PrunePlan:
    home = Path(home).absolute()
    actions = PrunePlan()
    bases = tuple(Path(p).absolute() for p in index_paths) or (home / 'index.db',)
    for base in dict.fromkeys(bases):
        try:
            planned = _plan_index_family(base, now)
            actions.extend(dataclasses.replace(action, owner_home=home, index_base=base) for action in planned)
            actions.outcomes.extend(planned.outcomes)
        except (OSError, WorkError) as exc:
            actions.outcomes.append(WorkResult(base, 'failed', f'index artifact inspection: {exc}'))
    return PrunePlan((action for action in actions if not protected(action.path)), outcomes=actions.outcomes)


def _plan_index_family(base: Path, now: float | None, *, observed_records=None) -> PrunePlan:
    from daecore.storage.index.diagnostics import (
        Diagnostic,
        eligible_members,
        records,
    )

    parent = base.parent
    plan = PrunePlan()
    if not file_probe.path_exists(parent):
        return plan
    if file_probe.path_is_symlink(parent) or getattr(parent.lstat(), 'st_file_attributes', 0) & 0x400:
        raise WorkError('index publication directory was replaced or linked')
    known = set()
    for observed in records(base) if observed_records is None else observed_records:
        if not isinstance(observed, Diagnostic):
            plan.outcomes.append(observed)
            continue
        if observed.value['state'] == 'removed':
            continue
        known.update(path for path, _identity in observed.members)
        try:
            members, blocker = eligible_members(observed, now=now)
            if blocker is not None:
                plan.outcomes.append(WorkResult(observed.primary, 'retained', blocker))
                continue
            for path, size in members:
                plan.append(PruneAction(path, 'quarantined_generation',
                    'seven calendar days after a verified replacement; compact failure evidence retained', size))
        except (OSError, WorkError) as exc:
            plan.outcomes.append(WorkResult(observed.primary, 'retained', f'index diagnostic ownership: {exc}'))
    # Filename-only artifacts have no replacement proof or deletion authority.
    # Keep them visible for the one-time local review; never infer an old format.
    incomplete_inventory = any(outcome.status == 'deferred' for outcome in plan.outcomes)
    deadline = time.monotonic() + _CENSUS_SECONDS
    with os.scandir(parent) as children:
        for count, child in enumerate(children):
            if count >= _MAX_FAMILY_SETS or time.monotonic() >= deadline:
                plan.outcomes.append(WorkResult(base, 'deferred', 'index artifact inspection budget reached'))
                break
            match = _QUARANTINED_GENERATION_RE.fullmatch(child.name)
            if match is None or match['logical'] != base.name:
                continue
            path = parent / child.name
            if path not in known:
                plan.outcomes.append(WorkResult(path, 'deferred' if incomplete_inventory else 'retained',
                    'not inspected in this diagnostic page; retained for a later maintenance pass' if incomplete_inventory else
                    'no current diagnostic ownership and verified replacement evidence; local review is required'))
    return plan


def _owned_action(action: PruneAction) -> bool:
    if action.owner_home is None:
        return False
    if action.kind == 'quarantined_generation' and action.index_base is not None:
        match = _QUARANTINED_GENERATION_RE.fullmatch(action.path.name)
        return bool(match and match['logical'] == action.index_base.name and action.path.parent == action.index_base.parent)
    return False


def remove_owned(
    actions: Sequence[PruneAction],
    *, previewed: bool = True,
) -> tuple[WorkResult, ...]:
    """Select once per owner lease; manual approvals retain exact byte checks."""
    from daecore._exclusive_lock import LockHeldError
    from daecore.private_files import control_directory
    from daecore.storage.index.generations import GenerationLeaseHeldError, generation_lease

    groups = {}
    results = {}
    diagnostics = []
    for index, action in enumerate(actions):
        if not _owned_action(action) or protected(action.path):
            results[index] = WorkResult(action.path, 'retained', 'the action has no matching producer ownership')
        else:
            groups.setdefault((action.owner_home, action.index_base), []).append((index, action))
    for (_home, index_base), members in groups.items():
        lease = generation_lease(index_base)
        try:
            with control_directory(index_base.parent, trusted=True), lease:
                deadline = time.monotonic() + _REMOVAL_SECONDS
                families = {}
                for index, action in members:
                    primary = _diagnostic_primary(action.path)
                    families.setdefault(primary, []).append((index, action))
                for primary, family in families.items():
                    outcomes, extra = _FamilyRemoval(
                        index_base, primary, family, previewed=previewed, deadline=deadline,
                    ).execute()
                    results.update(outcomes)
                    diagnostics.extend(extra)
        except (LockHeldError, GenerationLeaseHeldError):
            results.update((index, WorkResult(action.path, 'deferred', 'the producer or a reader is active'))
                           for index, action in members if index not in results)
        except (OSError, WorkError) as exc:
            results.update((index, WorkResult(action.path, 'failed', str(exc)))
                           for index, action in members if index not in results)
    return (*[results[index] for index in range(len(actions))], *diagnostics)


class _FamilyRemoval:
    """Keep whole-family authority and partial removal outcomes together."""

    def __init__(self, base, primary, family, *, previewed, deadline):
        self.base, self.primary, self.family = base, primary, family
        self.previewed, self.deadline = previewed, deadline
        self.selected = {action.path: action for _index, action in family}
        self.completed = {}
        self.extra = []
        self.status, self.reason = 'retained', 'the owner still needs this diagnostic family'

    def _refuse(self, status, reason):
        self.status, self.reason = status, reason
        return False

    def _preview_changed(self):
        return any(
            file_probe.path_exists(action.path) and (action.preimage is None or preimage(action.path) != action.preimage)
            for action in self.selected.values()
        )

    def authorized(self):
        from daecore.storage.index.diagnostics import eligible_members, record_for_primary

        if time.monotonic() >= self.deadline:
            return self._refuse('deferred', 'artifact removal budget reached')
        if self.previewed and self._preview_changed():
            return self._refuse('changed', 'artifact changed since preview; preserve its whole family')
        members, blocker = eligible_members(record_for_primary(self.base, self.primary))
        if blocker is not None:
            return self._refuse('retained', blocker)
        if any(path not in self.selected for path, _size in members):
            return self._refuse('retained', 'the complete diagnostic family must be selected together')
        return True

    def _remove(self):
        from daecore.storage.index.diagnostics import finish_removal, record_for_primary
        from daecore.storage.index.generations import remove_generation_family

        for result in remove_generation_family(self.base, self.primary, authorize=self.authorized, deadline=self.deadline):
            if result.status == 'removed':
                action = self.selected[result.path]
                self.completed[result.path] = dataclasses.replace(result, kind=action.kind, reason=action.reason)
            elif result.status != 'retained':
                self.status, self.reason = result.status, result.reason
        # Payload removal and receipt publication are separately retryable.
        # A failed receipt write cannot conceal files already removed.
        finish_removal(record_for_primary(self.base, self.primary))

    def _outcomes(self):
        results = {}
        for index, action in self.family:
            result = self.completed.get(action.path)
            if result is None:
                result = (WorkResult(action.path, 'absent', 'already removed') if not file_probe.path_exists(action.path)
                          else WorkResult(action.path, self.status, self.reason))
            results[index] = result
        return results, self.extra

    def execute(self):
        from daecore.storage.index.diagnostics import advance_inventory, record_for_primary

        try:
            if time.monotonic() < self.deadline:
                advance_inventory(self.base, record_for_primary(self.base, self.primary).path)
            if self.authorized():
                self._remove()
        except (OSError, WorkError) as exc:
            self._refuse('retained', f'diagnostic family remains protected: {exc}')
            if self.completed:
                self.extra.append(WorkResult(self.primary, 'retained', f'compact diagnostic completion will retry: {exc}'))
        return self._outcomes()


def plan_maintained(home, index_paths):
    """Advance and inspect the same bounded page, before exact execution checks."""
    from daecore.private_files import control_directory
    from daecore.storage.index.diagnostics import maintenance_page
    from daecore.storage.index.generations import GenerationLeaseHeldError, generation_lease

    plan = PrunePlan()
    bases = tuple(Path(path).absolute() for path in index_paths) or (home / 'index.db',)
    for base in dict.fromkeys(bases):
        try:
            if not file_probe.path_exists(base.parent):
                continue
            with control_directory(base.parent, trusted=True), generation_lease(base):
                page = tuple(maintenance_page(base, limit=_MAX_PRUNE_FAMILIES))
                selected = _plan_index_family(base, None, observed_records=page)
                plan.extend(dataclasses.replace(action, owner_home=home, index_base=base) for action in selected
                            if not protected(action.path))
                plan.outcomes.extend(selected.outcomes)
        except GenerationLeaseHeldError:
            plan.outcomes.append(WorkResult(base, 'deferred', 'the index producer is active'))
        except (OSError, WorkError) as exc:
            plan.outcomes.append(WorkResult(base, 'failed', f'index artifact inspection: {exc}'))
    return plan
