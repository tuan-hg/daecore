"""Pure contracts and retention policy for canonical-state checkpoints."""
from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any

from daecore.digests import is_sha256

CHECKPOINT_KIND = "daecore_canonical_checkpoint"
CHECKPOINT_SCHEMA_VERSION = 2
MANIFEST_NAME = "manifest.json"
MANIFEST_DIGEST_NAME = "manifest.sha256"
MAX_MANIFEST_BYTES = 8 * 1024 * 1024
MAX_ENVELOPE_BYTES = 4 * 1024 * 1024
MANAGED_CHECKPOINT_DIRNAME = "checkpoints"
MAX_MANAGED_CHECKPOINTS = 3
# How long the newest capture this runtime cannot restore outlives a schema change.
UNRESTORABLE_COPY_AGE = timedelta(days=7)
# How long the capture made before the newest import stays, so that the import can still be undone.
IMPORT_UNDO_AGE = timedelta(days=7)
MANAGED_MIN_INTERVAL = timedelta(hours=6)
RECOVERY_PASS_AGE = timedelta(days=30)
RECOVERY_GRACE_AGE = timedelta(days=37)

_CHECKPOINT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class CheckpointError(RuntimeError):
    """A checkpoint could not be created or trusted."""


class CheckpointScratchUnavailable(CheckpointError):
    """Verification could not obtain its scratch space; nothing was learned about the checkpoint."""


class UnsupportedCheckpointFormat(CheckpointError):
    """Retain this artifact for explicit recovery with its matching format."""


class CheckpointTrigger(str, Enum):
    EXPLICIT = "explicit"
    MANAGED = "managed"
    PRE_MUTATION = "pre-mutation"
    PRE_IMPORT = "pre-import"


# Taken just before Daecore changes the saved memory as a whole.
PRE_CHANGE_TRIGGERS = frozenset({CheckpointTrigger.PRE_MUTATION, CheckpointTrigger.PRE_IMPORT})


@dataclass(frozen=True, slots=True)
class CheckpointResult:
    path: Path
    checkpoint_id: str
    created_at: str
    manifest_digest: str
    source_digest: str
    meta_included: bool
    project_count: int
    record_count: int
    key_envelope_count: int
    empty: bool


@dataclass(frozen=True, slots=True)
class CheckpointRestoreResult:
    path: Path
    checkpoint_id: str
    manifest_digest: str
    meta_restored: bool
    project_count: int
    record_count: int
    key_envelope_count: int
    replaced_existing: bool
    index_rebuilt: bool
    index_chunk_count: int
    # Records the permanent erasure authority removed after verification:
    # checkpoint history predating a completed erasure cannot republish it.
    erasure_refused_count: int = 0
    # Where the exact bytes of damaged replaced stores were kept, if any.
    kept_aside: Path | None = None


@dataclass(frozen=True, slots=True)
class DamagedLiveStore:
    """One live database a restore replaces although its content cannot be verified.

    Approval binds it by path, not bytes: damage can still let Daecore write to
    it until restore stops Daecore, and whatever it then holds is kept aside.
    """

    path: str  # relative to the Daecore home
    reason: str
    # Its erasure floor cannot be read, so memory erased since the checkpoint
    # stays erased only as far as the erasure ledger still records it.
    erasure_floor_unknown: bool = False


@dataclass(frozen=True, slots=True)
class RestorePlan:
    """The exact checkpoint and live preimage approved for one restore."""

    path: Path
    checkpoint_id: str
    created_at: str
    manifest_digest: str
    destination_home: Path
    destination_home_id: str | None
    live_preimage_digest: str
    erasure_generation: int
    erasure_marker_count: int
    meta_included: bool
    project_count: int
    record_count: int
    key_envelope_count: int
    custody_binding_required: bool
    master_key: bytes | None = field(repr=False)
    damaged_live_stores: tuple[DamagedLiveStore, ...] = ()


@dataclass(frozen=True, slots=True)
class CheckpointInventoryEntry:
    checkpoint_id: str
    path: Path | None
    created_at: datetime
    manifest_digest: str
    source_digest: str
    expires_at: datetime | None
    declared_compatible: bool
    pre_import: bool = False

    def __post_init__(self) -> None:
        validate_checkpoint_id(self.checkpoint_id)
        require_digest(self.manifest_digest, field="manifest_digest")
        require_digest(self.source_digest, field="source_digest")
        require_aware(self.created_at, field="created_at")
        if self.expires_at is not None:
            require_aware(self.expires_at, field="expires_at")
        if type(self.declared_compatible) is not bool:
            raise ValueError('checkpoint declaration compatibility must be boolean')


@dataclass(frozen=True, slots=True)
class ScratchVerification:
    checkpoint_id: str
    evidence_digest: str
    project_count: int
    record_count: int
    empty: bool
    index_rebuild_plannable: bool
    scratch_removed: bool


def require_aware(value: datetime, *, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    try:
        return value.astimezone(UTC)
    except OverflowError as exc:
        raise ValueError(f'{field} cannot be represented in UTC') from exc


def parse_timestamp(value: Any, *, field: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise CheckpointError(f"checkpoint {field} is missing")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise CheckpointError(f"checkpoint {field} is malformed") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise CheckpointError(f"checkpoint {field} must include a timezone")
    try:
        return require_aware(parsed, field=f'checkpoint {field}')
    except ValueError as exc:
        raise CheckpointError(str(exc)) from exc


def format_timestamp(value: datetime) -> str:
    return require_aware(value, field="timestamp").isoformat().replace("+00:00", "Z")


def validate_checkpoint_id(value: str) -> str:
    if not isinstance(value, str) or _CHECKPOINT_ID.fullmatch(value) is None:
        raise CheckpointError("checkpoint id is invalid")
    return value


def require_digest(value: Any, *, field: str) -> str:
    if not is_sha256(value):
        raise CheckpointError(f"checkpoint {field} is not a SHA-256 digest")
    return value


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        + "\n"
    ).encode("utf-8")


def digest_json(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def manifest_authentication(manifest: dict[str, Any], master_key: bytes | None) -> str:
    """Bind every declaration, including omissions and identity, to this key."""
    from daecore.security.key_material import derive_checkpoint_key

    if master_key is None or len(master_key) != 32:
        raise CheckpointError('initialized key custody is required to authenticate a checkpoint; run `daecore setup` first')
    body = canonical_json_bytes({key: value for key, value in manifest.items() if key != 'authentication'})
    return hmac.new(derive_checkpoint_key(master_key), body, hashlib.sha256).hexdigest()


def checkpoint_reference(checkpoint_id: str, manifest_digest: str) -> str:
    """The immutable recovery copy an operation depends on until its work is released."""
    return f'checkpoint:{validate_checkpoint_id(checkpoint_id)}:{require_digest(manifest_digest, field="manifest digest")}'


def _week_start(entry: CheckpointInventoryEntry) -> datetime:
    captured = require_aware(entry.created_at, field='checkpoint capture')
    day = captured.replace(hour=0, minute=0, second=0, microsecond=0)
    return day - timedelta(days=day.weekday())


def retained_checkpoint_ids(
    entries: tuple[CheckpointInventoryEntry, ...],
    *,
    now: datetime,
) -> set[str]:
    """Select three captures that reach back in widening steps, the way back
    from the newest import, and one across a storage schema change.

    The newest capture stays. So does the first capture of the latest UTC week,
    and the first one from the latest month before that week. A month is the
    weeks that start in it, so a capture cannot lead a month without leading
    its week. Both are chosen from the captures older than the newest, so a
    capture that opens a new week or month adds to the older ones instead of
    replacing them. Until older captures exist, the next most recent ones take
    the free places.

    Only durable captures this runtime can restore hold the week and month
    places, so an expiring or unrestorable copy never displaces them. Idle time
    alone never removes a copy. An unrestorable capture can be the newest or
    fill a free place. Beyond that, only the newest such capture stays, for a
    week, as the way back from a faulty conversion. The capture made before
    the newest import also stays for a week, whatever else is kept.

    Adding a capture never selects one that was excluded without it. Cleanup
    relies on this to remove copies while some directories cannot be read.
    """
    current = require_aware(now, field="retention now")
    eligible = sorted(
        (
            item
            for item in entries
            if item.expires_at is None or item.expires_at > current
        ),
        key=lambda item: (item.created_at, item.checkpoint_id),
        reverse=True,
    )
    if not eligible:
        return set()
    week_firsts: dict[datetime, CheckpointInventoryEntry] = {}
    for item in reversed(eligible):
        if item.expires_at is None and item.declared_compatible:
            week_firsts.setdefault(_week_start(item), item)
    newest = eligible[0]
    anchors = [week_firsts[week] for week in sorted(week_firsts, reverse=True) if week_firsts[week] is not newest]
    ring = [newest, *anchors[:1]]
    if earlier := anchors[1:]:
        month = _week_start(earlier[0]).replace(day=1)
        ring.append([item for item in earlier if _week_start(item).replace(day=1) == month][-1])
    ring += [item for item in eligible if item not in ring]
    kept = {item.checkpoint_id for item in ring[:MAX_MANAGED_CHECKPOINTS]}
    unrestorable = next((item for item in eligible if not item.declared_compatible), None)
    if unrestorable is not None and current - unrestorable.created_at < UNRESTORABLE_COPY_AGE:
        kept.add(unrestorable.checkpoint_id)
    before_import = next((item for item in eligible if item.pre_import and item.declared_compatible), None)
    if before_import is not None and current - before_import.created_at < IMPORT_UNDO_AGE:
        kept.add(before_import.checkpoint_id)
    return kept


__all__ = [
    "CHECKPOINT_KIND",
    "CHECKPOINT_SCHEMA_VERSION",
    "IMPORT_UNDO_AGE",
    "UNRESTORABLE_COPY_AGE",
    "MANAGED_CHECKPOINT_DIRNAME",
    "MANAGED_MIN_INTERVAL",
    "MANIFEST_DIGEST_NAME",
    "MANIFEST_NAME",
    "MAX_MANIFEST_BYTES",
    "MAX_ENVELOPE_BYTES",
    "MAX_MANAGED_CHECKPOINTS",
    "PRE_CHANGE_TRIGGERS",
    "RECOVERY_GRACE_AGE",
    "RECOVERY_PASS_AGE",
    "CheckpointError",
    "CheckpointScratchUnavailable",
    "UnsupportedCheckpointFormat",
    "CheckpointInventoryEntry",
    "CheckpointResult",
    "CheckpointRestoreResult",
    "DamagedLiveStore",
    "RestorePlan",
    "CheckpointTrigger",
    "ScratchVerification",
    "canonical_json_bytes",
    "checkpoint_reference",
    "digest_json",
    "manifest_authentication",
    "format_timestamp",
    "parse_timestamp",
    "require_digest",
    "retained_checkpoint_ids",
    "validate_checkpoint_id",
]
