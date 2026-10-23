"""Sealed filesystem state for safely restartable home relocation."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from daecore import file_probe
from daecore._atomic_file import atomic_write_bytes
from daecore.file_read import read_bounded_regular
from daecore.operations.rollback_snapshot import tree_snapshot_sha256
from daecore.private_files import control_directory, read_control_bytes
from daecore.relay_support.protocol import (
    canonical_json_bytes,
    is_lower_hex,
    is_unicode_scalar_text,
)
from daecore.time_utils import format_time, parse_time, utc_now
from daecore.tree_copy import copy_private_tree, remove_control_tree

RELOCATION_STATE_SCHEMA_VERSION: Final[int] = 1
RELOCATION_MARKER_NAME: Final[str] = "daecore.retired.json"
RELOCATION_RECEIPT_NAME: Final[str] = "relocation.json"
RELOCATION_METADATA_MAX_BYTES: Final[int] = 1024 * 1024
# Backup markers include exact profile preimages. This budget is checked by
# their producer before any move, and by recovery before reading JSON.
RELOCATION_BACKUP_METADATA_MAX_BYTES: Final[int] = 32 * 1024 * 1024
RELOCATION_CONTROL_PATHS: Final[frozenset[str]] = frozenset(
    {RELOCATION_MARKER_NAME, RELOCATION_RECEIPT_NAME}
)
_MARKER_KEYS = frozenset(
    {
        "schema_version",
        "retired",
        "reason",
        "source",
        "target",
        "journal_id",
        "state",
        "payload_sha256",
        "marker_hash",
    }
)
_RECEIPT_KEYS = frozenset(
    {
        "schema_version",
        "source",
        "target",
        "journal_id",
        "payload_sha256",
        "set_env",
        "timestamp",
        "instruction",
        "receipt_hash",
    }
)
_MARKER_STATES = frozenset({"copying", "verified", "residual"})
_MARKER_REASONS = frozenset({"relocate-staging", "relocate-residual"})


class RelocationStateError(RuntimeError):
    """Relocation control state is absent, ambiguous, or invalid."""


@dataclass(frozen=True)
class RelocationMarker:
    schema_version: int
    retired: bool
    reason: str
    source: str
    target: str
    journal_id: str
    state: str
    payload_sha256: str | None
    marker_hash: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "retired": self.retired,
            "reason": self.reason,
            "source": self.source,
            "target": self.target,
            "journal_id": self.journal_id,
            "state": self.state,
            "payload_sha256": self.payload_sha256,
            "marker_hash": self.marker_hash,
        }


@dataclass(frozen=True)
class RelocationReceipt:
    schema_version: int
    source: str
    target: str
    journal_id: str
    payload_sha256: str
    set_env: bool
    timestamp: str
    instruction: str
    receipt_hash: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "target": self.target,
            "journal_id": self.journal_id,
            "payload_sha256": self.payload_sha256,
            "set_env": self.set_env,
            "timestamp": self.timestamp,
            "instruction": self.instruction,
            "receipt_hash": self.receipt_hash,
        }


@dataclass(frozen=True)
class RelocationResidual:
    path: Path
    location: Literal["staging", "target"]
    marker: RelocationMarker | None
    observed_payload_sha256: str


def normalize_relocation_path(path: Path) -> Path:
    """Return one absolute spelling for relocation state and execution."""
    return Path(path).expanduser().absolute()


def relocation_paths_equal(left: Path | str, right: Path | str) -> bool:
    """Compare relocation paths using the host filesystem's case rules."""
    left_text = os.path.normcase(os.path.normpath(str(normalize_relocation_path(Path(left)))))
    right_text = os.path.normcase(os.path.normpath(str(normalize_relocation_path(Path(right)))))
    return left_text == right_text


def _normalized_path(path: Path) -> str:
    return str(normalize_relocation_path(path))


def _sealed_hash(fields: dict[str, Any]) -> str:
    try:
        return hashlib.sha256(canonical_json_bytes(fields)).hexdigest()
    except (TypeError, UnicodeEncodeError) as exc:
        raise RelocationStateError("relocation record contains invalid text") from exc


def read_relocation_metadata(path: Path, *, label: str) -> dict[str, Any] | None:
    """Read one bounded regular metadata file; absence is distinct from corruption."""
    try:
        raw = read_bounded_regular(path, max_bytes=RELOCATION_METADATA_MAX_BYTES)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise RelocationStateError(f"cannot read {label}: {exc}") from exc
    return _metadata_object(raw, label)


def read_relocation_backup_marker(backup: Path) -> dict[str, Any] | None:
    """Read recovery authority from its private, owned backup namespace."""
    try:
        with control_directory(backup, private=True):
            raw = read_control_bytes(backup / RELOCATION_MARKER_NAME, max_bytes=RELOCATION_BACKUP_METADATA_MAX_BYTES)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise RelocationStateError(f'cannot read relocation backup marker: {exc}') from exc
    return _metadata_object(raw, 'relocation backup marker')


def _metadata_object(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise RelocationStateError(f"{label} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise RelocationStateError(f"{label} root is not an object")
    return value


def _require_real_directory(root: Path, *, label: str) -> None:
    if file_probe.path_is_symlink(root) or file_probe.path_is_junction(root) or not file_probe.path_is_dir(root):
        raise RelocationStateError(f"{label} root is not a real directory")


def relocation_staging_path(target: Path) -> Path:
    target = Path(target).expanduser()
    return target.parent / f".{target.name}.daecore-relocate-staging"


def payload_tree_sha256(root: Path) -> str:
    return tree_snapshot_sha256(
        root,
        label="relocation payload",
        error=RelocationStateError,
        excluded_relative_paths=RELOCATION_CONTROL_PATHS,
        allow_empty=True,
    )


def copy_relocation_payload(source: Path, staging: Path) -> None:
    """Copy a home payload into pre-marked staging without control files."""
    source = Path(source)
    staging = Path(staging)
    _require_real_directory(source, label="relocation source")
    _require_real_directory(staging, label="relocation staging")

    copy_private_tree(source, staging, excluded=RELOCATION_CONTROL_PATHS)


def _marker_from_dict(value: dict[str, Any]) -> RelocationMarker:
    if set(value) != _MARKER_KEYS:
        raise RelocationStateError("relocation marker fields do not match the schema")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise RelocationStateError("unsupported relocation marker schema")
    if value["retired"] is not True:
        raise RelocationStateError("relocation marker is not inert")
    if value["reason"] not in _MARKER_REASONS:
        raise RelocationStateError("relocation marker reason is invalid")
    if value["state"] not in _MARKER_STATES:
        raise RelocationStateError("relocation marker state is invalid")
    for key in ("source", "target"):
        text = value[key]
        if not is_unicode_scalar_text(text) or not text or text != text.strip():
            raise RelocationStateError(f"relocation marker {key} is invalid")
        if text != _normalized_path(Path(text)):
            raise RelocationStateError(f"relocation marker {key} is not normalized")
    if not is_lower_hex(value["journal_id"], 32):
        raise RelocationStateError("relocation marker journal id is invalid")
    payload_sha256 = value["payload_sha256"]
    if value["state"] == "copying":
        if payload_sha256 is not None:
            raise RelocationStateError("copying relocation marker has a payload hash")
    elif not is_lower_hex(payload_sha256, 64):
        raise RelocationStateError("relocation marker payload hash is invalid")
    if not is_lower_hex(value["marker_hash"], 64):
        raise RelocationStateError("relocation marker hash is invalid")
    fields = {key: value[key] for key in _MARKER_KEYS if key != "marker_hash"}
    if value["marker_hash"] != _sealed_hash(fields):
        raise RelocationStateError("relocation marker hash mismatch")
    return RelocationMarker(**value)


def read_relocation_marker(root: Path) -> RelocationMarker | None:
    root = Path(root)
    if file_probe.path_is_symlink(root) or file_probe.path_is_junction(root):
        raise RelocationStateError("relocation marker root is not a real directory")
    value = read_relocation_metadata(root / RELOCATION_MARKER_NAME, label="relocation marker")
    return None if value is None else _marker_from_dict(value)


def publish_relocation_marker(
    root: Path,
    *,
    source: Path,
    target: Path,
    journal_id: str,
    state: Literal["copying", "verified", "residual"],
    payload_sha256: str | None,
    reason: Literal["relocate-staging", "relocate-residual"] | None = None,
) -> RelocationMarker:
    root = Path(root)
    _require_real_directory(root, label="relocation marker")
    marker_reason = reason or (
        "relocate-staging"
        if relocation_paths_equal(root, relocation_staging_path(target))
        else "relocate-residual"
    )
    fields: dict[str, Any] = {
        "schema_version": RELOCATION_STATE_SCHEMA_VERSION,
        "retired": True,
        "reason": marker_reason,
        "source": _normalized_path(source),
        "target": _normalized_path(target),
        "journal_id": journal_id,
        "state": state,
        "payload_sha256": payload_sha256,
    }
    record = _marker_from_dict({**fields, "marker_hash": _sealed_hash(fields)})
    if not atomic_write_bytes(
        root / RELOCATION_MARKER_NAME,
        canonical_json_bytes(record.as_dict()) + b"\n",
    ):
        raise RelocationStateError("could not publish relocation marker")
    reread = read_relocation_marker(root)
    if reread != record:
        raise RelocationStateError("published relocation marker did not read back")
    return record


def _receipt_from_dict(value: dict[str, Any]) -> RelocationReceipt:
    if set(value) != _RECEIPT_KEYS:
        raise RelocationStateError("relocation receipt fields do not match the schema")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise RelocationStateError("unsupported relocation receipt schema")
    for key in ("source", "target"):
        text = value[key]
        if not is_unicode_scalar_text(text) or not text or text != text.strip():
            raise RelocationStateError(f"relocation receipt {key} is invalid")
        if text != _normalized_path(Path(text)):
            raise RelocationStateError(f"relocation receipt {key} is not normalized")
    if not is_lower_hex(value["journal_id"], 32):
        raise RelocationStateError("relocation receipt journal id is invalid")
    if not is_lower_hex(value["payload_sha256"], 64):
        raise RelocationStateError("relocation receipt payload hash is invalid")
    if type(value["set_env"]) is not bool:
        raise RelocationStateError("relocation receipt profile flag is invalid")
    if parse_time(value["timestamp"]) is None:
        raise RelocationStateError("relocation receipt timestamp is invalid")
    if not is_unicode_scalar_text(value["instruction"]) or not value["instruction"]:
        raise RelocationStateError("relocation receipt instruction is invalid")
    if not is_lower_hex(value["receipt_hash"], 64):
        raise RelocationStateError("relocation receipt hash is invalid")
    fields = {key: value[key] for key in _RECEIPT_KEYS if key != "receipt_hash"}
    if value["receipt_hash"] != _sealed_hash(fields):
        raise RelocationStateError("relocation receipt hash mismatch")
    return RelocationReceipt(**value)


def read_final_receipt(root: Path) -> RelocationReceipt | None:
    root = Path(root)
    if file_probe.path_is_symlink(root) or file_probe.path_is_junction(root):
        raise RelocationStateError("relocation receipt root is not a real directory")
    value = read_relocation_metadata(root / RELOCATION_RECEIPT_NAME, label="relocation receipt")
    return None if value is None else _receipt_from_dict(value)


def publish_final_receipt(
    root: Path,
    *,
    source: Path,
    target: Path,
    journal_id: str,
    payload_sha256: str,
    set_env: bool,
) -> RelocationReceipt:
    root = Path(root)
    _require_real_directory(root, label="relocation receipt")
    normalized_target = _normalized_path(target)
    fields: dict[str, Any] = {
        "schema_version": RELOCATION_STATE_SCHEMA_VERSION,
        "source": _normalized_path(source),
        "target": normalized_target,
        "journal_id": journal_id,
        "payload_sha256": payload_sha256,
        "set_env": set_env,
        "timestamp": format_time(utc_now()),
        "instruction": (
            f"Set DAECORE_HOME={normalized_target} in the shell profile "
            f'(Windows: `setx DAECORE_HOME "{normalized_target}"`; POSIX: '
            f'append `export DAECORE_HOME="{normalized_target}"` to the shell '
            "profile) so future sessions resolve the relocated home."
        ),
    }
    record = _receipt_from_dict({**fields, "receipt_hash": _sealed_hash(fields)})
    if not atomic_write_bytes(
        root / RELOCATION_RECEIPT_NAME,
        canonical_json_bytes(record.as_dict()) + b"\n",
    ):
        raise RelocationStateError("could not publish relocation receipt")
    reread = read_final_receipt(root)
    if reread != record:
        raise RelocationStateError("published relocation receipt did not read back")
    return record


def _matching_marker(
    root: Path,
    *,
    source: Path,
    target: Path,
) -> RelocationMarker | None:
    marker = read_relocation_marker(root)
    if marker is None:
        return None
    if not relocation_paths_equal(
        marker.source,
        source,
    ) or not relocation_paths_equal(marker.target, target):
        raise RelocationStateError("relocation residual belongs to another move")
    return marker


def classify_relocation_residual(
    source: Path,
    target: Path,
    *,
    journal_id: str | None = None,
) -> RelocationResidual | None:
    """Classify one exact owned residual without changing the filesystem."""
    source = Path(source).expanduser()
    target = Path(target).expanduser()
    staging = relocation_staging_path(target)
    found: list[RelocationResidual] = []
    for location, root in (("staging", staging), ("target", target)):
        if file_probe.path_is_symlink(root) or file_probe.path_is_junction(root):
            raise RelocationStateError(f"relocation {location} root is a symlink")
        if not file_probe.path_exists(root):
            continue
        if not file_probe.path_is_dir(root):
            raise RelocationStateError(f"relocation {location} path is not a directory")
        marker = _matching_marker(root, source=source, target=target)
        if marker is not None:
            if journal_id is None or marker.journal_id != journal_id:
                raise RelocationStateError(
                    'non-empty relocation state requires its original maintenance recovery journal'
                )
            observed_payload_sha256 = payload_tree_sha256(root)
            if (
                marker.payload_sha256 is not None
                and marker.payload_sha256 != observed_payload_sha256
            ):
                raise RelocationStateError(
                    f"relocation {location} payload does not match its marker"
                )
            found.append(
                RelocationResidual(
                    root,
                    location,
                    marker,
                    observed_payload_sha256,
                )
            )
            continue
        try:
            nonempty = next(root.iterdir(), None) is not None
        except OSError as exc:
            raise RelocationStateError(f"cannot inspect relocation {location}") from exc
        if nonempty:
            raise RelocationStateError(
                f"relocation {location} is non-empty without an exact sealed marker"
            )
        if location == "staging":
            found.append(
                RelocationResidual(
                    root,
                    "staging",
                    None,
                    payload_tree_sha256(root),
                )
            )
    if len(found) > 1:
        raise RelocationStateError("multiple relocation residuals are present")
    return found[0] if found else None


def remove_relocation_residual(
    residual: RelocationResidual,
    *,
    source: Path,
    target: Path,
    journal_id: str | None = None,
) -> None:
    """Delete one owned residual after immediate exact revalidation."""
    expected_path = (
        relocation_staging_path(target)
        if residual.location == "staging"
        else Path(target).expanduser()
    )
    if residual.path != expected_path:
        raise RelocationStateError("relocation residual path changed")
    if residual.marker is None:
        if residual.location != "staging" or read_relocation_marker(residual.path) is not None:
            raise RelocationStateError("relocation staging state changed before cleanup")
        try:
            if next(residual.path.iterdir(), None) is not None:
                raise RelocationStateError("relocation staging changed before cleanup")
            residual.path.rmdir()
        except OSError as exc:
            raise RelocationStateError("relocation staging could not be removed") from exc
        return
    current = _matching_marker(residual.path, source=source, target=target)
    if journal_id is None or current is None or current.journal_id != journal_id:
        raise RelocationStateError('relocation cleanup requires its original recovery journal')
    if current != residual.marker:
        raise RelocationStateError("relocation residual marker changed before cleanup")
    if payload_tree_sha256(residual.path) != residual.observed_payload_sha256:
        raise RelocationStateError("relocation residual payload changed before cleanup")
    remove_control_tree(residual.path)


__all__ = [
    "RELOCATION_CONTROL_PATHS",
    "RELOCATION_MARKER_NAME",
    "RELOCATION_RECEIPT_NAME",
    "RelocationMarker",
    "RelocationReceipt",
    "RelocationResidual",
    "RelocationStateError",
    "classify_relocation_residual",
    "copy_relocation_payload",
    "payload_tree_sha256",
    "normalize_relocation_path",
    "publish_final_receipt",
    "publish_relocation_marker",
    "read_final_receipt",
    "read_relocation_marker",
    "read_relocation_metadata",
    "relocation_staging_path",
    "relocation_paths_equal",
    "remove_relocation_residual",
]
