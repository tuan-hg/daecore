"""Provider-side contracts for the complete observations Doctor runs."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat as stat_module
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import ProviderResult
from daecore.digests import is_sha256
from daecore.file_hash import sha256_file

_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:._-]{0,127}$")


def digest_identity(value: object) -> str:
    """Hash a normalized, content-free identity structure."""
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def path_identity(
    path: Path | str,
    *,
    hash_content_at_most: int = 0,
) -> dict[str, object]:
    """Return stable file facts without retaining the private path."""
    target = Path(path)
    try:
        stat = target.stat()
    except FileNotFoundError:
        return {"state": "absent"}
    except OSError as exc:
        return {"state": "unreadable", "error": exception_text.type_name(exc)}
    if stat_module.S_ISREG(stat.st_mode):
        kind = "file"
    elif stat_module.S_ISDIR(stat.st_mode):
        kind = "directory"
    else:
        kind = "other"
    result: dict[str, object] = {
        "state": kind,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "file_id": [stat.st_dev, stat.st_ino],
    }
    if (
        kind == "file"
        and hash_content_at_most > 0
        and stat.st_size <= hash_content_at_most
    ):
        try:
            result["sha256"] = sha256_file(target)
        except OSError as exc:
            result["content_error"] = exception_text.type_name(exc)
    try:
        if file_probe.path_is_symlink(target):
            link = os.readlink(target)
            result["link_sha256"] = hashlib.sha256(os.fsencode(link)).hexdigest()
    except OSError as exc:
        result["link_error"] = exception_text.type_name(exc)
    return result


def sqlite_wal_identity(path: Path | str) -> dict[str, object]:
    """Normalize SQLite's absent and zero-byte WAL states as equivalent.

    SQLite and SQLCipher may create an empty ``-wal`` sidecar during a
    read-only open. It contains no committed frames, so treating its inode and
    timestamp as subject data makes a Doctor inspection invalidate itself. A
    non-empty, unreadable, linked, or unusual sidecar keeps the ordinary exact
    path identity.
    """
    target = Path(path)
    try:
        stat = target.lstat()
    except FileNotFoundError:
        return {"state": "empty"}
    except OSError as exc:
        return {"state": "unreadable", "error": exception_text.type_name(exc)}
    if (
        stat_module.S_ISREG(stat.st_mode)
        and stat.st_size == 0
        and stat.st_nlink == 1
        and not getattr(stat, 'st_file_attributes', 0) & 0x400
    ):
        return {"state": "empty"}
    return path_identity(target)


def sqlite_subject_identity(path: Path | str) -> dict[str, dict[str, object]]:
    """Observe database data and WAL frames, excluding transient shared memory.

    This is a file observation, not a database open or a content repair. The
    provider retains its own schema, generation tokens and work estimate.
    """
    target = Path(path)
    return {
        'main': path_identity(target),
        'wal': sqlite_wal_identity(target.with_name(target.name + '-wal')),
    }


@dataclass(frozen=True, slots=True)
class CampaignEstimate:
    """A provider's bounded preflight estimate and subject watermark."""

    identity_digest: str
    work_units: int
    work_unit: str
    scratch_bytes: int = 0

    def __post_init__(self) -> None:
        if not is_sha256(self.identity_digest):
            raise ValueError("Doctor estimate identity must be a lowercase SHA-256 digest")
        if isinstance(self.work_units, bool) or self.work_units <= 0:
            raise ValueError("Doctor provider work must be a positive integer")
        if not isinstance(self.work_unit, str) or _IDENTIFIER.fullmatch(self.work_unit) is None:
            raise ValueError("Doctor provider work unit must be an opaque identifier")
        if isinstance(self.scratch_bytes, bool) or self.scratch_bytes < 0:
            raise ValueError("Doctor provider scratch bytes cannot be negative")


@dataclass(frozen=True, slots=True)
class CampaignWorkPlan:
    provider_id: str
    provider_version: str
    work_units: int
    work_unit: str
    scratch_bytes: int
    identity_digest: str

    def __post_init__(self) -> None:
        for value, field in (
            (self.provider_id, "provider_id"),
            (self.provider_version, "provider_version"),
            (self.work_unit, "work_unit"),
        ):
            if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
                raise ValueError(f"{field} must be an opaque normalized identifier")
        CampaignEstimate(
            identity_digest=self.identity_digest,
            work_units=self.work_units,
            work_unit=self.work_unit,
            scratch_bytes=self.scratch_bytes,
        )


class CampaignProviderAdapter:
    """Bind a feature observer to its explicit Doctor estimate and progress."""

    def __init__(
        self,
        provider: Any,
        *,
        estimate: Callable[[HealthContract], CampaignEstimate],
        observe: Callable[[HealthContract, CampaignWorkPlan], ProviderResult] | None = None,
        on_caller: bool = False,
    ) -> None:
        self._provider = provider
        self._estimate = estimate
        self._observe = observe
        # Whether Doctor runs this check on its own thread rather than beside the others.
        self.on_caller = on_caller
        self.provider_id = provider.provider_id
        self.provider_version = provider.provider_version

    def plan(self, health: HealthContract) -> CampaignWorkPlan:
        self._require_health(health)
        estimate = self._estimate(health)
        return CampaignWorkPlan(
            provider_id=self.provider_id,
            provider_version=self.provider_version,
            work_units=estimate.work_units,
            work_unit=estimate.work_unit,
            scratch_bytes=estimate.scratch_bytes,
            identity_digest=estimate.identity_digest,
        )

    def identity_digest(self, health: HealthContract) -> str:
        self._require_health(health)
        return self._estimate(health).identity_digest

    def observe_campaign(
        self,
        health: HealthContract,
        plan: CampaignWorkPlan,
        advance: Callable[[int], None],
    ) -> ProviderResult:
        self._require_health(health)
        if plan.provider_id != self.provider_id:
            raise ValueError("Doctor plan belongs to a different provider")
        result = (
            self._observe(health, plan)
            if self._observe is not None
            else self._provider.observe(health)
        )
        if not isinstance(result, ProviderResult):
            raise TypeError("Doctor observer returned an unsupported result")
        advance(plan.work_units)
        return result

    def _require_health(self, health: HealthContract) -> None:
        if health.provider_id != self.provider_id:
            raise ValueError("Doctor provider received the wrong health contract")


class SubjectWatch:
    """Notice that the files a check last judged have changed since.

    A check calls :meth:`look` with its files when the background service
    observes it, and offers :meth:`evidence_changed_at` as its provider's
    hook: the service asks between passes and re-runs the check on the pass
    after a change, instead of waiting for its timer. Only file facts are
    compared, and nothing is reported before the first look in this process.
    A watch suits a check that reads the files itself: one that judges
    another process's report of them would re-run on a report made before
    the change.
    """

    def __init__(self, clock: Callable[[], datetime]) -> None:
        self._clock = clock
        self._paths: tuple[Path, ...] = ()
        self._seen: str | None = None
        self._looked: datetime | None = None

    def look(self, paths: Iterable[Path]) -> None:
        """Remember ``paths`` as the check is about to judge them."""
        self._paths = tuple(paths)
        self._seen, self._looked = self._identity(), self._clock()

    def evidence_changed_at(self, _counts: Any = None, _reason_code: str | None = None) -> datetime | None:
        """The last look when the files have changed since it, or None while they have not."""
        if self._seen is None or self._identity() == self._seen:
            return None
        # The change came after the last look, so that look is the earliest it can be. A time
        # read now would be later than the asker's own reading of the clock, which it refuses,
        # and a file's own time can be years old when the file was copied in.
        return self._looked

    def _identity(self) -> str:
        return digest_identity([path_identity(path) for path in self._paths])


__all__ = [
    "CampaignEstimate",
    "CampaignProviderAdapter",
    "CampaignWorkPlan",
    "SubjectWatch",
    "digest_identity",
    "path_identity",
    "sqlite_wal_identity",
    "sqlite_subject_identity",
]
