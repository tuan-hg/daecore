"""Current model ownership formats and exact path identities."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from daecore import paths
from daecore._atomic_file import atomic_write_bytes

from ._storage import (
    _owned_partial_bundle,
)
from ._types import (
    BundleArtifact,
    BundleRecord,
)

_LEASE_SCHEMA = "daecore.model-runtime-lease.v1"


_ABSENCE_SCHEMA = "daecore.model-runtime-absence.v1"


_UNREAD_METADATA = object()


def _canonical_bytes(payload: dict[str, object]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _self_seal(payload: dict[str, object]) -> dict[str, object]:
    material = dict(payload)
    material["self_sha256"] = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
    return material


def _verify_self_seal(payload: object) -> dict[str, object] | None:
    if not isinstance(payload, dict):
        return None
    sealed = dict(payload)
    digest = sealed.pop("self_sha256", None)
    if not isinstance(digest, str) or len(digest) != 64:
        return None
    if hashlib.sha256(_canonical_bytes(sealed)).hexdigest() != digest.lower():
        return None
    return sealed


def _runtime_path(path: Path | str | None = None) -> Path:
    return Path(path if path is not None else sys.prefix).resolve()


def _runtime_key(path: Path) -> str:
    normalized = os.path.normcase(str(Path(path).resolve()))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _lease_path(runtime_path: Path) -> Path:
    return paths.models_home() / "leases" / f"{_runtime_key(runtime_path)}.json"


def _absence_path(lease_path: Path) -> Path:
    return Path(lease_path).with_suffix(".absent")


def _read_absence(path: Path, runtime_path: Path) -> float | None:
    """When ``runtime_path`` was first seen absent, or None for another version's record."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    material = _verify_self_seal(payload)
    if material is None:
        raise ValueError("invalid model-runtime absence record")
    # Another version may name other fields, so its version is read before the fields.
    schema = material.get("schema")
    if isinstance(schema, str) and schema != _ABSENCE_SCHEMA:
        return None
    observed = material.get("first_observed_absent")
    if (
        set(material) != {"schema", "runtime_path", "first_observed_absent"}
        or schema != _ABSENCE_SCHEMA
        or material.get("runtime_path") != str(runtime_path.resolve())
        or isinstance(observed, bool)
        or not isinstance(observed, int | float)
        or not math.isfinite(float(observed))
    ):
        raise ValueError("invalid model-runtime absence record")
    return float(observed)


def _write_absence(path: Path, runtime_path: Path, observed_at: float) -> None:
    payload = _self_seal({
        "schema": _ABSENCE_SCHEMA,
        "runtime_path": str(runtime_path.resolve()),
        "first_observed_absent": float(observed_at),
    })
    if not atomic_write_bytes(path, _canonical_bytes(payload)):
        raise RuntimeError(f"could not publish model-runtime absence record: {path}")


def _managed_relative(path: Path) -> str:
    root = (paths.models_home() / "managed").resolve()
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"model bundle is outside the managed root: {path}") from exc
    if len(relative.parts) != 2:
        raise ValueError(f"model bundle has an invalid managed path: {path}")
    return PurePosixPath(*relative.parts).as_posix()


def _absolute_bundle(relative: str) -> Path:
    parsed = PurePosixPath(relative)
    if (
        parsed.is_absolute()
        or len(parsed.parts) != 2
        or any(part in {"", ".", ".."} for part in parsed.parts)
    ):
        raise ValueError("runtime lease contains an invalid bundle path")
    root = (paths.models_home() / "managed").resolve()
    candidate = root.joinpath(*parsed.parts)
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise ValueError("runtime lease bundle escapes the managed root") from exc
    return resolved


def _bundle_identity(payload: dict, family: str) -> tuple[str, str, str] | None:
    bundle = payload.get('bundle')
    revision = payload.get('revision')
    manifest = payload.get('manifest_sha256')
    if not isinstance(bundle, str) or bundle != family:
        return None
    if not isinstance(revision, str) or len(revision) != 40:
        return None
    if not isinstance(manifest, str) or len(manifest) != 64:
        return None
    return bundle, revision, manifest


def _bundle_artifact(row: object, root: Path) -> BundleArtifact | None:
    if not isinstance(row, dict) or set(row) != {'path', 'sha256', 'bytes'}:
        return None
    local, digest, size = row.get('path'), row.get('sha256'), row.get('bytes')
    if not isinstance(local, str):
        return None
    parsed = PurePosixPath(local)
    if parsed.is_absolute() or not parsed.parts or any(part in {'', '.', '..'} for part in parsed.parts):
        return None
    if not isinstance(digest, str) or len(digest) != 64:
        return None
    try:
        int(digest, 16)
    except ValueError:
        return None
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        return None
    try:
        root.joinpath(*parsed.parts).resolve().relative_to(root)
    except (OSError, ValueError):
        return None
    return BundleArtifact(local, digest.lower(), size)


def _bundle_artifacts(rows: object, root: Path) -> tuple[BundleArtifact, ...] | None:
    if not isinstance(rows, list) or not rows:
        return None
    artifacts = []
    seen: set[str] = set()
    for row in rows:
        # Reject duplicates before inspecting their filesystem targets.
        if isinstance(row, dict) and isinstance(row.get('path'), str) and row['path'] in seen:
            return None
        artifact = _bundle_artifact(row, root)
        if artifact is None:
            return None
        seen.add(artifact.path)
        artifacts.append(artifact)
    return tuple(artifacts)


def _download_source(payload: dict, revision: str) -> str | None:
    source = payload.get('hf_repo')
    if not isinstance(source, str) or not source.strip() or '\x00' in source:
        return None
    return source if re.fullmatch('[0-9a-fA-F]{40}', revision) else None


def _bundle_record(path: Path, *, metadata=_UNREAD_METADATA) -> BundleRecord | None:
    from daecore.inference.model.assets import BUNDLE_SENTINEL, BUNDLE_SENTINEL_SCHEMA

    root = (paths.models_home() / 'managed').resolve()
    try:
        resolved = Path(path).resolve()
        relative = resolved.relative_to(root)
    except (OSError, ValueError):
        return None
    if len(relative.parts) != 2:
        return None
    try:
        payload = (json.loads((resolved / BUNDLE_SENTINEL).read_text(encoding='utf-8'))
                   if metadata is _UNREAD_METADATA else metadata)
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    identity = _bundle_identity(payload, relative.parts[0])
    if identity is None or payload.get('schema') != BUNDLE_SENTINEL_SCHEMA:
        return None
    artifacts = _bundle_artifacts(payload.get('artifacts'), resolved)
    if artifacts is None:
        return None
    bundle, revision, manifest = identity
    return BundleRecord(resolved, bundle, revision, manifest, artifacts, _download_source(payload, revision))


class ParsedLease(NamedTuple):
    runtime_path: Path
    bundles: tuple[tuple[Path, str], ...]
    recorded_at: float


def _lease_identity(material: dict, path: Path) -> tuple[Path, float] | None:
    runtime_raw = material.get('runtime_path')
    runtime_version = material.get('runtime_version')
    recorded_at = material.get('recorded_at')
    if not isinstance(runtime_raw, str) or not Path(runtime_raw).is_absolute():
        return None
    if not isinstance(runtime_version, str) or not runtime_version:
        return None
    if (isinstance(recorded_at, bool) or not isinstance(recorded_at, int | float)
            or not math.isfinite(float(recorded_at))):
        return None
    runtime_path = Path(runtime_raw).resolve()
    if path.name != f'{_runtime_key(runtime_path)}.json':
        return None
    return runtime_path, float(recorded_at)


def _leased_bundle(row: object) -> tuple[Path, str] | None:
    if not isinstance(row, dict) or set(row) != {'path', 'manifest_sha256'}:
        return None
    relative, manifest = row.get('path'), row.get('manifest_sha256')
    if not isinstance(relative, str) or not isinstance(manifest, str) or len(manifest) != 64:
        return None
    try:
        int(manifest, 16)
        absolute = _absolute_bundle(relative)
    except ValueError:
        return None
    return absolute, manifest.lower()


def _leased_bundles(rows: object) -> tuple[tuple[Path, str], ...] | None:
    if not isinstance(rows, list):
        return None
    records = []
    seen: set[Path] = set()
    for row in rows:
        record = _leased_bundle(row)
        if record is None or record[0] in seen:
            return None
        seen.add(record[0])
        records.append(record)
    return tuple(records)


def _parse_lease(path: Path, *, metadata=_UNREAD_METADATA) -> ParsedLease | None:
    try:
        payload = json.loads(path.read_text(encoding='utf-8')) if metadata is _UNREAD_METADATA else metadata
    except (OSError, ValueError):
        return None
    material = _verify_self_seal(payload)
    if material is None or set(material) != {'schema', 'runtime_path', 'runtime_version', 'recorded_at', 'bundles'}:
        return None
    if material.get('schema') != _LEASE_SCHEMA:
        return None
    identity = _lease_identity(material, path)
    if identity is None:
        return None
    bundles = _leased_bundles(material.get('bundles'))
    if bundles is None:
        return None
    runtime_path, recorded_at = identity
    return ParsedLease(runtime_path, bundles, recorded_at)


def _bundle_metadata_notices(paths: list[Path]) -> tuple[str, ...]:
    notices: list[str] = []
    for path in paths:
        record = _bundle_record(path)
        if record is not None:
            if record.source is None:
                notices.append(f'model bundle has no pinned download source; serving and repair copies are retained: {path}')
            continue
        if _owned_partial_bundle(path):
            notices.append(
                f"model bundle is incomplete and retained for repair: {path}"
            )
        else:
            notices.append(
                "model bundle metadata is missing or unreadable; the directory "
                f"is retained: {path}"
            )
    return tuple(notices)
