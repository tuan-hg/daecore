"""Build and seal the exact bytes of a staged canonical checkpoint."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore.backup.checkpoint.contracts import (
    CHECKPOINT_KIND,
    CHECKPOINT_SCHEMA_VERSION,
    MANIFEST_DIGEST_NAME,
    MANIFEST_NAME,
    CheckpointError,
    CheckpointTrigger,
    canonical_json_bytes,
    format_timestamp,
    manifest_authentication,
)
from daecore.file_hash import sha256_file
from daecore.private_files import write_private
from daecore.security.key_material import derive_meta_key
from daecore.stage_timings import stage as time_stage
from daecore.storage.encrypted_snapshot import (
    BackupRestoreError,
)

from . import inspection


def source_databases(files, master_key: bytes | None) -> list[tuple[Path, bytes]]:
    from daecore.security.key_material import derive_project_key

    databases = []
    if files.meta is not None:
        assert master_key is not None
        databases.append((files.meta, derive_meta_key(master_key)))
    for project_id, path in files.projects:
        assert master_key is not None
        databases.append((path, derive_project_key(master_key, project_id)))
    return databases


def _source_stamp(path, *, ignore_empty=False):
    try:
        info = path.stat()
    except FileNotFoundError:
        return str(path), 0, None
    if ignore_empty and info.st_size == 0:
        return str(path), 0, None
    return str(path), info.st_size, info.st_mtime_ns


def source_change_token(files) -> tuple:
    """Ignore reader-only shared memory. A changed token only triggers a full inspection."""
    stamps = []
    for path in (
        *((files.meta,) if files.meta is not None else ()),
        *(path for _project, path in files.projects),
    ):
        stamps.append(_source_stamp(path))
        # A read-only open may create an empty write log.
        stamps.append(_source_stamp(path.with_name(path.name + '-wal'), ignore_empty=True))
    return tuple(stamps), files.envelopes, files.identity


def _write_private_file(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_private(path, body)
    except OSError as exc:
        raise CheckpointError(f"could not write staged checkpoint file {path.name}") from exc


def copy_exact(
    source: inspection._FileIdentity, destination: Path, *, description: str
) -> dict[str, Any]:
    body = inspection._read_small_file(source.source_path, description=description)
    digest = hashlib.sha256(body).hexdigest()
    if len(body) != source.size_bytes or not hmac.compare_digest(digest, source.sha256):
        raise CheckpointError(f"{description} changed during checkpoint creation")
    _write_private_file(destination, body)
    return {
        "ciphertext_sha256": digest,
        "size_bytes": len(body),
    }


@time_stage('digests')
def _database_file_fields(path: Path) -> dict[str, Any]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise CheckpointError("staged encrypted database is unreadable") from exc
    if size <= 0:
        raise CheckpointError("staged encrypted database is empty")
    return {"ciphertext_sha256": sha256_file(path), "size_bytes": size}


def _remove_staged_database_sidecars(path: Path) -> None:
    """Remove closed-connection WAL artifacts that are not checkpoint payload."""
    partial = path.with_suffix(path.suffix + ".partial")
    for candidate in (
        Path(str(path) + "-wal"),
        Path(str(path) + "-shm"),
        Path(str(partial) + "-wal"),
        Path(str(partial) + "-shm"),
    ):
        candidate.unlink(missing_ok=True)


@dataclass(frozen=True)
class Capture:
    created_at: datetime
    trigger: CheckpointTrigger
    expires_at: datetime | None
    source_digest: str

    @property
    def checkpoint_id(self) -> str:
        compact = self.created_at.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        suffix = {
            CheckpointTrigger.EXPLICIT: "e",
            CheckpointTrigger.MANAGED: "m",
            CheckpointTrigger.PRE_MUTATION: "p",
            CheckpointTrigger.PRE_IMPORT: "i",
        }[self.trigger]
        return f"cp-{compact}-{self.source_digest[:12]}-{suffix}"

    def fields(self) -> dict[str, Any]:
        return {
            'checkpoint_id': self.checkpoint_id,
            'created_at': format_timestamp(self.created_at),
            'trigger': self.trigger.value,
            'expires_at': None if self.expires_at is None else format_timestamp(self.expires_at),
            'source_digest': self.source_digest,
        }

    def require_match(self, manifest: dict[str, Any]) -> None:
        # Directory names contain only a digest prefix and omit expiry altogether.
        for key, value in self.fields().items():
            if manifest[key] != value:
                field = 'expiry' if key == 'expires_at' else key
                raise CheckpointError(f'existing pre-mutation checkpoint has a different {field}')


@dataclass(frozen=True)
class CheckpointStage:
    path: Path
    master_key: bytes | None
    copy_store: Callable

    def _database(self, source, relative: str, key: bytes) -> dict[str, Any]:
        destination = self.path / relative
        try:
            self.copy_store(source.source_path, destination, key)
        except BackupRestoreError as exc:
            raise CheckpointError(str(exc)) from exc
        _remove_staged_database_sidecars(destination)
        return {"path": relative, **_database_file_fields(destination)}

    def _meta(self, expected):
        if expected is None:
            return {'included': False}
        assert self.master_key is not None
        return {
            "included": True,
            **self._database(expected, 'canonical/meta.enc', derive_meta_key(self.master_key)),
            "schema_version": expected.schema_version,
            "semantic_sha256": expected.semantic_sha256,
            "governed_row_count": expected.governed_row_count,
            "ledger_sequence": expected.ledger_sequence,
            "ledger_event_hash": expected.ledger_event_hash,
            "projection_digest": expected.projection_digest,
        }

    def _project(self, expected):
        from daecore.security.key_material import derive_project_key

        assert self.master_key is not None
        relative = f"canonical/projects/{expected.project_id}/store.enc"
        key = derive_project_key(self.master_key, expected.project_id)
        return {
            "id": expected.project_id,
            **self._database(expected, relative, key),
            "schema_version": expected.schema_version,
            "semantic_sha256": expected.semantic_sha256,
            "record_count": expected.record_count,
            "canonical_row_count": expected.canonical_row_count,
            "projection_outbox_count": expected.projection_outbox_count,
            "projection_outbox_max_seq": expected.projection_outbox_max_seq,
        }

    def _envelope(self, envelope):
        relative = f"key-envelopes/{envelope.name}"
        fields = copy_exact(
            envelope, self.path / relative, description=f"key envelope {envelope.name}"
        )
        return {"name": envelope.name, "path": relative, **fields}

    def _identity(self, identity):
        if identity is None:
            return {'included': False}
        relative = "identity/home-id.json"
        fields = copy_exact(identity, self.path / relative, description="home identity")
        return {"included": True, "path": relative, "home_id": identity.home_id, **fields}

    def seal(self, source, capture: Capture) -> tuple[dict[str, Any], str]:
        stage = self.path
        stage.mkdir(parents=False, exist_ok=False)
        # The independent read-back must match the original source inspection.
        manifest = {
            'kind': CHECKPOINT_KIND,
            'schema_version': CHECKPOINT_SCHEMA_VERSION,
            **capture.fields(),
            'canonical': {
                'meta': self._meta(source.meta),
                'projects': [self._project(project) for project in source.projects],
            },
            'key_envelopes': [self._envelope(item) for item in source.envelopes],
            'identity': self._identity(source.identity),
        }
        manifest['authentication'] = manifest_authentication(manifest, self.master_key)
        body = canonical_json_bytes(manifest)
        manifest_digest = hashlib.sha256(body).hexdigest()
        _write_private_file(stage / MANIFEST_NAME, body)
        _write_private_file(
            stage / MANIFEST_DIGEST_NAME,
            (manifest_digest + "\n").encode("ascii"),
        )
        return manifest, manifest_digest
