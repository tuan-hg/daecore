"""Bounded, informational artifact evidence shared by domain owners and views.

An observation describes what was checked. It never grants restoration or
deletion authority; owners must revalidate at their actual operation boundary.
"""
from __future__ import annotations

import json
import os
import stat
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path

from daecore.file_read import read_bounded_regular
from daecore.sqlite_space import PageUsage

MAX_ARTIFACT_OBSERVATIONS = 256
REFRESH_SECONDS = 3600.0
MAX_OBSERVATION_TEXT = 4096
COMPATIBILITY_STATES = frozenset({'supported', 'incompatible', 'unsupported', 'unknown'})
VERIFICATION_STATES = frozenset({'not_checked', 'metadata', 'verified'})
CLEANUP_STATES = frozenset({'protected', 'retained', 'deferred', 'eligible', 'unknown'})
ARTIFACT_TIMES = (('observed_at',), ('items', '[]', 'created_at'), ('items', '[]', 'eligible_after'),
                  ('items', '[]', 'verification', 'at'))


def _text(value: object, *, optional: bool = False, limit: int = MAX_OBSERVATION_TEXT) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError('artifact observation text is missing or exceeds its bound')


def _instant(value: object) -> None:
    if value is None:
        return
    _text(value)
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError('artifact observation time needs an offset')


@dataclass(frozen=True, slots=True)
class ArtifactSize:
    """Bytes under this path; allocation is not a promise of reclamation."""

    logical: int | None = None
    unique: int | None = None
    allocated: int | None = None
    shared: int | None = None
    reclaimable: int | None = None
    complete: bool = False

    def __post_init__(self) -> None:
        for name in ('logical', 'unique', 'allocated', 'shared', 'reclaimable'):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or not 0 <= value <= 2**63 - 1):
                raise ValueError('artifact byte evidence must be nonnegative or unknown')
        if type(self.complete) is not bool:
            raise ValueError('artifact size completeness must be boolean')
        if self.logical is not None and self.unique is not None and self.unique > self.logical:
            raise ValueError('unique artifact bytes exceed logical bytes')
        for value in (self.shared, self.reclaimable):
            if value is not None and (self.allocated is None or value > self.allocated):
                raise ValueError('shared or reclaimable bytes exceed known allocation')
        if self.complete and any(value is None for value in (self.logical, self.unique, self.allocated, self.shared)):
            raise ValueError('complete artifact size requires measured byte evidence')


@dataclass(frozen=True, slots=True)
class ArtifactVerification:
    state: str = 'not_checked'
    scope: str = 'Content and recovery eligibility have not been verified.'
    at: str | None = None

    def __post_init__(self) -> None:
        if self.state not in VERIFICATION_STATES:
            raise ValueError('unknown artifact verification state')
        _text(self.scope)
        _instant(self.at)
        if self.state != 'not_checked' and self.at is None:
            raise ValueError('artifact verification requires its observation time')

    @classmethod
    def metadata(cls, scope: str) -> ArtifactVerification:
        """Stamp metadata evidence without importing presentation-time policy."""
        return cls('metadata', scope, datetime.now(UTC).isoformat())


def _from_fields(kind, value, name):
    if not isinstance(value, dict) or set(value) != {item.name for item in fields(kind)}:
        raise ValueError(f'invalid artifact {name} fields')
    return kind(**value)


@dataclass(frozen=True, slots=True)
class DatabaseObservation:
    """Internal reusable pages and independently measured database file sizes."""

    usage: PageUsage | None
    reclamation: str
    detail: str
    main: ArtifactSize = field(default_factory=ArtifactSize)
    wal: ArtifactSize = field(default_factory=ArtifactSize)
    shm: ArtifactSize = field(default_factory=ArtifactSize)

    def __post_init__(self):
        if self.usage is not None and not isinstance(self.usage, PageUsage):
            raise ValueError('invalid database page evidence')
        if (self.reclamation not in {'incremental', 'reuse-only', 'unknown'}
                or self.usage is None and self.reclamation != 'unknown'
                or self.reclamation == 'incremental' and self.usage.auto_vacuum != 2):
            raise ValueError('invalid database reclamation evidence')
        _text(self.detail)
        if any(not isinstance(value, ArtifactSize) for value in (self.main, self.wal, self.shm)):
            raise ValueError('invalid database file-size evidence')

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != {item.name for item in fields(cls)}:
            raise ValueError('invalid database observation fields')
        value = dict(value)
        if value['usage'] is not None:
            value['usage'] = _from_fields(PageUsage, value['usage'], 'database pages')
        for key in ('main', 'wal', 'shm'):
            value[key] = _from_fields(ArtifactSize, value[key], key)
        return cls(**value)


@dataclass(frozen=True, slots=True)
class ArtifactObservation:
    path: str
    owner: str
    purpose: str
    role: str
    identity: str
    compatibility_reason: str
    retention_reason: str
    next_action: str
    version: str | None = None
    compatibility: str = 'unknown'
    verification: ArtifactVerification = field(default_factory=ArtifactVerification)
    cleanup: str = 'unknown'
    blockers: tuple[str, ...] = ()
    created_at: str | None = None
    eligible_after: str | None = None
    members: tuple[str, ...] = ()
    size: ArtifactSize = field(default_factory=ArtifactSize)
    database: DatabaseObservation | None = None

    def __post_init__(self) -> None:
        _text(self.path, limit=32768)
        if not Path(self.path).is_absolute():
            raise ValueError('artifact paths must be absolute')
        for name in ('owner', 'purpose', 'role', 'identity', 'compatibility_reason',
                     'retention_reason', 'next_action'):
            _text(getattr(self, name))
        _text(self.version, optional=True)
        if self.compatibility not in COMPATIBILITY_STATES or self.cleanup not in CLEANUP_STATES:
            raise ValueError('unknown artifact compatibility or cleanup state')
        if not isinstance(self.verification, ArtifactVerification) or not isinstance(self.size, ArtifactSize):
            raise ValueError('artifact evidence has an invalid shape')
        if self.database is not None and not isinstance(self.database, DatabaseObservation):
            raise ValueError('artifact database evidence has an invalid shape')
        if not isinstance(self.blockers, tuple) or len(self.blockers) > 16:
            raise ValueError('artifact blocker evidence exceeds its bound')
        for blocker in self.blockers:
            _text(blocker)
        if not isinstance(self.members, tuple) or len(self.members) > 32:
            raise ValueError('artifact file family exceeds its bound')
        for member in self.members:
            _text(member, limit=32768)
            if not Path(member).is_absolute():
                raise ValueError('artifact family paths must be absolute')
        _instant(self.created_at)
        _instant(self.eligible_after)
        if self.size.reclaimable is not None and self.cleanup != 'eligible':
            raise ValueError('reclaimable bytes require owner-established eligibility')

    def as_dict(self) -> dict:
        value = asdict(self)
        value['blockers'] = list(self.blockers)
        value['members'] = list(self.members)
        return value

    @classmethod
    def from_dict(cls, value: dict) -> ArtifactObservation:
        if not isinstance(value, dict) or set(value) != {item.name for item in fields(cls)}:
            raise ValueError('invalid artifact observation fields')
        value = dict(value)
        for key, kind in (('verification', ArtifactVerification), ('size', ArtifactSize)):
            value[key] = _from_fields(kind, value[key], key)
        if value['database'] is not None:
            value['database'] = DatabaseObservation.from_dict(value['database'])
        for key in ('blockers', 'members'):
            if not isinstance(value[key], list):
                raise ValueError(f'artifact {key} must be a list')
            value[key] = tuple(value[key])
        return cls(**value)


class ObservationLimit(RuntimeError):
    """A bounded observation must preserve its partial result and stop."""


class ObservationBudget:
    """One metadata census budget, with bounded and explicit coverage gaps."""

    def __init__(self, *, seconds: float = 2.0, entries: int = 4096) -> None:
        self.deadline = time.monotonic() + seconds
        self.remaining = entries
        self.issues: list[str] = []
        # Whether the time limit, not the entry limit, ended the observation:
        # only that cut is worth retrying soon.
        self.timed_out = False

    def check(self) -> None:
        if time.monotonic() >= self.deadline:
            self.timed_out = True
        if self.timed_out or self.remaining <= 0:
            self.note('Artifact observation budget exhausted; coverage is partial.')
            raise ObservationLimit(self.issues[-1])

    def note(self, reason: str) -> None:
        reason = reason[:MAX_OBSERVATION_TEXT]
        if reason not in self.issues and len(self.issues) < 32:
            self.issues.append(reason)

    def read_json(self, path: Path, *, max_bytes: int = 1024 * 1024):
        return json.loads(self.read_bytes(path, max_bytes=max_bytes))

    def read_bytes(self, path: Path, *, max_bytes: int = 1024 * 1024) -> bytes:
        self.check()
        self.require_directory(path.parent)
        try:
            return read_bounded_regular(path, max_bytes=max_bytes)
        finally:
            self.remaining -= 1

    def require_directory(self, path: Path) -> None:
        """Reject linked ancestors before metadata can escape its named tree."""
        path = path.absolute()
        for ancestor in (*reversed(path.parents), path):
            self.check()
            info = ancestor.lstat()
            if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise OSError(f'directory is linked or not a directory: {ancestor}')

    def children(self, directory: Path) -> tuple[Path, ...]:
        """Observe regular directory entries, never traverse a linked root."""
        self.check()
        result = []
        try:
            self.require_directory(directory)
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        self.check()
                    except ObservationLimit:
                        break
                    self.remaining -= 1
                    result.append(Path(entry.path))
        except FileNotFoundError:
            pass
        except OSError as exc:
            self.note(f'{directory}: {exc}')
        return tuple(sorted(result))


def observed_ago(observed_at: str) -> str:
    """How long ago an hourly observation was taken; stale once two refreshes passed without one."""
    from daecore import term
    from daecore.time_utils import parse_time, utc_now

    age = max(0, int((utc_now() - parse_time(observed_at)).total_seconds()))
    return term.format_ago(age) + (' (stale)' if age > 2 * REFRESH_SECONDS else '')


__all__ = [
    'ArtifactObservation', 'ArtifactSize', 'ArtifactVerification', 'DatabaseObservation',
    'ARTIFACT_TIMES', 'MAX_ARTIFACT_OBSERVATIONS', 'REFRESH_SECONDS', 'ObservationBudget', 'ObservationLimit',
    'observed_ago',
]
