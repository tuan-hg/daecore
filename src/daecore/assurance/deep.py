"""Provider-side contracts for complete Deep assurance observations."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat as stat_module
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import ProviderResult

_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:._-]{0,127}$")
_PRIVATE_PATH = re.compile(
    r"(?:^|\s)(?:[A-Za-z]:[\\/]|\\\\|/(?:home|Users|var|tmp)(?:[\\/]|$)|~[\\/])"
)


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
        return {"state": "unreadable", "error": type(exc).__name__}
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
        digest = hashlib.sha256()
        try:
            with target.open("rb") as handle:
                for block in iter(lambda: handle.read(128 * 1024), b""):
                    digest.update(block)
        except OSError as exc:
            result["content_error"] = type(exc).__name__
        else:
            result["sha256"] = digest.hexdigest()
    if target.is_symlink():
        try:
            link = os.readlink(target)
        except OSError as exc:
            result["link_error"] = type(exc).__name__
        else:
            result["link_sha256"] = hashlib.sha256(os.fsencode(link)).hexdigest()
    return result


def sqlite_wal_identity(path: Path | str) -> dict[str, object]:
    """Normalize SQLite's absent and zero-byte WAL states as equivalent.

    SQLite and SQLCipher may create an empty ``-wal`` sidecar during a
    read-only open. It contains no committed frames, so treating its inode and
    timestamp as subject data makes a Deep inspection invalidate itself. A
    non-empty, unreadable, linked, or unusual sidecar keeps the ordinary exact
    path identity.
    """
    target = Path(path)
    try:
        stat = target.lstat()
    except FileNotFoundError:
        return {"state": "empty"}
    except OSError as exc:
        return {"state": "unreadable", "error": type(exc).__name__}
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
class DeepEstimate:
    """A provider's bounded preflight estimate and subject watermark."""

    identity_digest: str
    work_units: int
    work_unit: str
    scratch_bytes: int = 0

    def __post_init__(self) -> None:
        if _DIGEST.fullmatch(self.identity_digest) is None:
            raise ValueError("Deep estimate identity must be a lowercase SHA-256 digest")
        if isinstance(self.work_units, bool) or self.work_units <= 0:
            raise ValueError("Deep provider work must be a positive integer")
        if not isinstance(self.work_unit, str) or _IDENTIFIER.fullmatch(self.work_unit) is None:
            raise ValueError("Deep provider work unit must be an opaque identifier")
        if isinstance(self.scratch_bytes, bool) or self.scratch_bytes < 0:
            raise ValueError("Deep provider scratch bytes cannot be negative")


@dataclass(frozen=True, slots=True)
class DeepWorkPlan:
    provider_id: str
    provider_version: str
    work_units: int
    work_unit: str
    scratch_bytes: int
    identity_digest: str
    action: str

    def __post_init__(self) -> None:
        for value, field in (
            (self.provider_id, "provider_id"),
            (self.provider_version, "provider_version"),
            (self.work_unit, "work_unit"),
        ):
            if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
                raise ValueError(f"{field} must be an opaque normalized identifier")
        DeepEstimate(
            identity_digest=self.identity_digest,
            work_units=self.work_units,
            work_unit=self.work_unit,
            scratch_bytes=self.scratch_bytes,
        )
        if (
            not isinstance(self.action, str)
            or not self.action.strip()
            or self.action != self.action.strip()
            or "\n" in self.action
            or "…" in self.action
            or not self.action.endswith(" . . .")
        ):
            raise ValueError("Deep actions must be one line ending in spaced dots")
        if _PRIVATE_PATH.search(self.action):
            raise ValueError("Deep actions cannot expose private absolute paths")


class DeepEvidenceProvider(Protocol):
    provider_id: str
    provider_version: str

    def plan(self, health: HealthContract) -> DeepWorkPlan: ...

    def observe_deep(
        self,
        health: HealthContract,
        plan: DeepWorkPlan,
        advance: Callable[[int, str | None], None],
    ) -> ProviderResult: ...

    def identity_digest(self, health: HealthContract) -> str: ...


class DeepProviderAdapter:
    """Bind a feature observer to its explicit Deep estimate and progress."""

    def __init__(
        self,
        provider: Any,
        *,
        estimate: Callable[[HealthContract], DeepEstimate],
        action: str,
        observe: Callable[[HealthContract, DeepWorkPlan], ProviderResult] | None = None,
    ) -> None:
        self._provider = provider
        self._estimate = estimate
        self._action = action
        self._observe = observe
        self.provider_id = provider.provider_id
        self.provider_version = provider.provider_version

    def plan(self, health: HealthContract) -> DeepWorkPlan:
        self._require_health(health)
        estimate = self._estimate(health)
        return DeepWorkPlan(
            provider_id=self.provider_id,
            provider_version=self.provider_version,
            work_units=estimate.work_units,
            work_unit=estimate.work_unit,
            scratch_bytes=estimate.scratch_bytes,
            identity_digest=estimate.identity_digest,
            action=self._action,
        )

    def identity_digest(self, health: HealthContract) -> str:
        self._require_health(health)
        return self._estimate(health).identity_digest

    def observe_deep(
        self,
        health: HealthContract,
        plan: DeepWorkPlan,
        advance: Callable[[int, str | None], None],
    ) -> ProviderResult:
        self._require_health(health)
        if plan.provider_id != self.provider_id:
            raise ValueError("Deep plan belongs to a different provider")
        result = (
            self._observe(health, plan)
            if self._observe is not None
            else self._provider.observe(health)
        )
        if not isinstance(result, ProviderResult):
            raise TypeError("Deep observer returned an unsupported result")
        advance(plan.work_units)
        return result

    def _require_health(self, health: HealthContract) -> None:
        if health.provider_id != self.provider_id:
            raise ValueError("Deep provider received the wrong health contract")


__all__ = [
    "DeepEstimate",
    "DeepEvidenceProvider",
    "DeepProviderAdapter",
    "DeepWorkPlan",
    "digest_identity",
    "path_identity",
    "sqlite_wal_identity",
    "sqlite_subject_identity",
]
