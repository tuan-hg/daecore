"""Read checkpoint manifests and validate every declared section."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from pathlib import Path
from typing import Any

from daecore.backup.checkpoint.contracts import (
    CHECKPOINT_KIND,
    CHECKPOINT_SCHEMA_VERSION,
    MANIFEST_DIGEST_NAME,
    MANIFEST_NAME,
    MAX_ENVELOPE_BYTES,
    MAX_MANIFEST_BYTES,
    CheckpointError,
    CheckpointTrigger,
    UnsupportedCheckpointFormat,
    canonical_json_bytes,
    manifest_authentication,
    parse_timestamp,
    require_digest,
    validate_checkpoint_id,
)
from daecore.file_read import read_bounded_regular

_MANIFEST_TOP_LEVEL = frozenset(
    {
        "kind",
        "schema_version",
        "checkpoint_id",
        "created_at",
        "trigger",
        "expires_at",
        "source_digest",
        "canonical",
        "key_envelopes",
        "identity",
        "authentication",
    }
)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CheckpointError(f"checkpoint JSON repeats key {key!r}")
        result[key] = value
    return result


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            read_bounded_regular(path, max_bytes=MAX_MANIFEST_BYTES).decode('utf-8'),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except CheckpointError:
        raise
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise CheckpointError(f"checkpoint JSON is unreadable: {path.name}") from exc
    if not isinstance(value, dict):
        raise CheckpointError(f"checkpoint JSON must be an object: {path.name}")
    return value


def _require_exact_keys(value: dict[str, Any], expected: frozenset[str], *, field: str) -> None:
    actual = frozenset(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        detail = []
        if missing:
            detail.append("missing=" + ",".join(missing))
        if extra:
            detail.append("extra=" + ",".join(extra))
        raise CheckpointError(f"checkpoint {field} shape differs ({'; '.join(detail)})")


def _require_int(value: Any, *, field: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise CheckpointError(f"checkpoint {field} must be an integer >= {minimum}")
    return value


def _safe_segment(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or value in {"", ".", ".."}:
        raise CheckpointError(f"checkpoint {field} is not a safe path segment")
    if re.search(r"[/\\\x00]", value):
        raise CheckpointError(f"checkpoint {field} is not a safe path segment")
    return value


def _validate_file_entry(
    entry: dict[str, Any],
    *,
    expected_path: str,
    field: str,
    extra_keys: frozenset[str],
) -> None:
    _require_exact_keys(
        entry,
        frozenset({"path", "ciphertext_sha256", "size_bytes"}) | extra_keys,
        field=field,
    )
    if entry["path"] != expected_path:
        raise CheckpointError(f"checkpoint {field} path is not canonical")
    require_digest(entry["ciphertext_sha256"], field=f"{field} ciphertext_sha256")
    _require_int(entry["size_bytes"], field=f"{field} size_bytes", minimum=1)


def _check_header(manifest: dict[str, Any]) -> None:
    if manifest.get('schema_version') != CHECKPOINT_SCHEMA_VERSION:
        raise UnsupportedCheckpointFormat(
            "this version cannot read the backup's format; keep it for offline recovery or conversion"
        )
    _require_exact_keys(manifest, _MANIFEST_TOP_LEVEL, field="manifest")
    if manifest["kind"] != CHECKPOINT_KIND:
        raise CheckpointError("checkpoint kind is unsupported")
    validate_checkpoint_id(manifest["checkpoint_id"])
    parse_timestamp(manifest["created_at"], field="created_at")
    if manifest["expires_at"] is not None:
        parse_timestamp(manifest["expires_at"], field="expires_at")
    if manifest["trigger"] not in [trigger.value for trigger in CheckpointTrigger]:
        raise CheckpointError("checkpoint trigger is unsupported")
    require_digest(manifest["source_digest"], field="source_digest")
    require_digest(manifest['authentication'], field='manifest authentication')


def _check_digest(manifest: dict[str, Any], digest_path: Path) -> str:
    actual_digest = hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()
    try:
        declared_digest = read_bounded_regular(digest_path, max_bytes=66).decode('ascii').strip()
    except (OSError, UnicodeError) as exc:
        raise CheckpointError("checkpoint manifest digest is unreadable") from exc
    require_digest(declared_digest, field="manifest_digest")
    if not hmac.compare_digest(actual_digest, declared_digest):
        raise CheckpointError("checkpoint manifest digest does not match")
    return declared_digest


def _included(entry: Any, field: str) -> bool:
    if not isinstance(entry, dict) or not isinstance(entry.get("included"), bool):
        raise CheckpointError(f"checkpoint {field} declaration is invalid")
    return entry["included"]


def _schema_version(entry, field):
    if not isinstance(entry["schema_version"], str) or not entry["schema_version"]:
        raise CheckpointError(f"checkpoint {field} schema version is invalid")


def _check_meta(meta: Any) -> None:
    if _included(meta, "canonical meta"):
        _validate_file_entry(
            meta,
            expected_path="canonical/meta.enc",
            field="canonical meta",
            extra_keys=frozenset(
                {
                    "included",
                    "schema_version",
                    "semantic_sha256",
                    "governed_row_count",
                    "ledger_sequence",
                    "ledger_event_hash",
                    "projection_digest",
                }
            ),
        )
        _schema_version(meta, "meta")
        require_digest(meta["semantic_sha256"], field="meta semantic_sha256")
        _require_int(meta["governed_row_count"], field="meta governed_row_count")
        _require_int(meta["ledger_sequence"], field="meta ledger_sequence")
        require_digest(meta["ledger_event_hash"], field="meta ledger_event_hash")
        require_digest(meta["projection_digest"], field="meta projection_digest")
    else:
        _require_exact_keys(meta, frozenset({"included"}), field="canonical meta")


def _check_projects(projects: Any) -> None:
    if not isinstance(projects, list):
        raise CheckpointError("checkpoint projects declaration must be a list")
    seen_projects: set[str] = set()
    for index, project in enumerate(projects):
        if not isinstance(project, dict):
            raise CheckpointError("checkpoint project declaration must be an object")
        project_id = _safe_segment(project.get("id"), field="project id")
        if project_id in seen_projects:
            raise CheckpointError("checkpoint repeats a project id")
        seen_projects.add(project_id)
        _check_project(index, project, project_id)


def _check_project(index: int, project: dict, project_id: str) -> None:
    _validate_file_entry(
        project,
        expected_path=f"canonical/projects/{project_id}/store.enc",
        field=f"project {index}",
        extra_keys=frozenset(
            {
                "id",
                "schema_version",
                "semantic_sha256",
                "record_count",
                "canonical_row_count",
                "projection_outbox_count",
                "projection_outbox_max_seq",
            }
        ),
    )
    _schema_version(project, "project")
    require_digest(project["semantic_sha256"], field="project semantic_sha256")
    for name in (
        "record_count",
        "canonical_row_count",
        "projection_outbox_count",
        "projection_outbox_max_seq",
    ):
        _require_int(project[name], field=f"project {name}")


def _check_envelopes(envelopes: Any) -> None:
    if not isinstance(envelopes, list):
        raise CheckpointError("checkpoint key envelopes declaration must be a list")
    seen_envelopes: set[str] = set()
    for index, envelope in enumerate(envelopes):
        if not isinstance(envelope, dict):
            raise CheckpointError("checkpoint key envelope declaration is invalid")
        name = _safe_segment(envelope.get("name"), field="key envelope name")
        if not name.endswith(".sealed") or name in seen_envelopes:
            raise CheckpointError("checkpoint key envelope name is invalid or repeated")
        seen_envelopes.add(name)
        _check_envelope(index, envelope, name)


def _check_envelope(index: int, envelope: dict, name: str) -> None:
    _validate_file_entry(
        envelope,
        expected_path=f"key-envelopes/{name}",
        field=f"key envelope {index}",
        extra_keys=frozenset({"name"}),
    )
    if envelope['size_bytes'] > MAX_ENVELOPE_BYTES:
        raise CheckpointError('checkpoint key envelope exceeds the bounded checkpoint size')


def _check_identity(identity: Any) -> None:
    if _included(identity, "identity"):
        _validate_file_entry(
            identity,
            expected_path="identity/home-id.json",
            field="identity",
            extra_keys=frozenset({"included", "home_id"}),
        )
        home_id = identity["home_id"]
        if not isinstance(home_id, str) or re.fullmatch("[a-f0-9]{32}", home_id) is None:
            raise CheckpointError("checkpoint home identity is invalid")
    else:
        _require_exact_keys(identity, frozenset({"included"}), field="identity")


def load_manifest(checkpoint: Path | str) -> tuple[dict[str, Any], str]:
    """Read and structurally validate a manifest without creating any state."""
    root = Path(checkpoint)
    manifest_path = root / MANIFEST_NAME
    digest_path = root / MANIFEST_DIGEST_NAME
    manifest = _read_json_object(manifest_path)
    _check_header(manifest)
    declared_digest = _check_digest(manifest, digest_path)
    canonical = manifest["canonical"]
    if not isinstance(canonical, dict):
        raise CheckpointError("checkpoint canonical section must be an object")
    _require_exact_keys(canonical, frozenset({"meta", "projects"}), field="canonical")
    _check_meta(canonical["meta"])
    _check_projects(canonical["projects"])
    _check_envelopes(manifest["key_envelopes"])
    _check_identity(manifest["identity"])
    return manifest, declared_digest


def authenticate_manifest(manifest: dict[str, Any], master_key: bytes | None) -> None:
    if not hmac.compare_digest(
        manifest_authentication(manifest, master_key), manifest['authentication']
    ):
        raise CheckpointError('checkpoint manifest authentication failed')


def validate_identity(path: Path, expected_home_id: str) -> None:
    value = _read_json_object(path)
    if value.get("version") != 1 or value.get("home_id") != expected_home_id:
        raise CheckpointError("checkpoint home identity payload differs from its manifest")
