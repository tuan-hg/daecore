"""Prepare and publish a verified checkpoint into the offline home."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.file_hash import sha256_file
from daecore.file_replace import LONG_WAIT_S, while_busy
from daecore.operations.contract import Authority, Effect
from daecore.security.key_material import derive_meta_key
from daecore.storage.encrypted_snapshot import backup_encrypted_store

from . import inspection
from .contracts import (
    CheckpointError,
    RestorePlan,
)


def _copy_declared_file(source: Path, target: Path, expected_sha256: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    if sha256_file(target) != expected_sha256:
        raise CheckpointError(f"checkpoint copy changed while staging: {source.name}")


_READ_COPY_DIR = ".checkpoint-source"


@contextmanager
def _readable_copy(
    checkpoint: Path,
    entry: dict[str, Any],
    scratch: Path,
) -> Iterator[Path]:
    """Open a copy so SQLCipher sidecars never invalidate the sealed checkpoint."""
    target = scratch / Path(entry["path"])
    _copy_declared_file(checkpoint / entry["path"], target, entry["ciphertext_sha256"])
    try:
        yield target
    finally:
        # Bound peak scratch space to a single extra database.
        try:
            target.unlink(missing_ok=True)
            for sidecar in file_probe.path_glob(target.parent, f'{target.name}-*'):
                sidecar.unlink(missing_ok=True)
        except OSError:
            # Stage cleanup can retry files still held by a scanner.
            pass


def prepare_stage(plan: RestorePlan, stage: Path, manifest: dict[str, Any]) -> None:
    checkpoint, master_key, owner_home = plan.path, plan.master_key, plan.destination_home
    if file_probe.path_exists(stage):
        raise CheckpointError("restore staging path already exists")
    stage.mkdir(parents=True)
    meta = manifest["canonical"]["meta"]
    projects = manifest["canonical"]["projects"]
    encrypted = meta["included"] or projects
    if encrypted and master_key is None:
        raise CheckpointError("a master key is required to restore canonical state")

    # Read copies stay under stage cleanup and never enter publication.
    read_copies = stage / _READ_COPY_DIR
    if meta["included"]:
        assert master_key is not None
        with _readable_copy(checkpoint, meta, read_copies) as source:
            backup_encrypted_store(
                source,
                stage / "meta.enc",
                derive_meta_key(master_key),
                owner_home=owner_home,
            )

    from daecore.security.key_material import derive_project_key

    staged_projects = stage / "projects"
    staged_projects.mkdir()
    for project in projects:
        assert master_key is not None
        with _readable_copy(checkpoint, project, read_copies) as source:
            backup_encrypted_store(
                source,
                staged_projects / project["id"] / "store.enc",
                derive_project_key(master_key, project["id"]),
                owner_home=owner_home,
            )
    shutil.rmtree(read_copies, ignore_errors=True)

    for envelope in manifest["key_envelopes"]:
        _copy_declared_file(
            checkpoint / envelope["path"],
            stage / "key-envelopes" / envelope["name"],
            envelope["ciphertext_sha256"],
        )
    identity = manifest["identity"]
    if identity["included"]:
        _copy_declared_file(
            checkpoint / identity["path"],
            stage / "identity" / "home-id.json",
            identity["ciphertext_sha256"],
        )


def _patiently(step: Callable[..., object], *args: Path, **options: object) -> None:
    """Take one step on the live files. A program that has one open gets time to finish, because a step that fails
    rolls the whole restore back."""
    while_busy(partial(step, *args, **options), seconds=LONG_WAIT_S)


def _remove_database(path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        _patiently(path.with_name(path.name + suffix).unlink, missing_ok=True)


def _require_directory(path, name):
    if not file_probe.path_is_dir(path) or file_probe.path_is_symlink(path):
        raise CheckpointError(f"canonical {name} target is not a trusted directory")


def _publish_stage(
    home: Path,
    stage: Path,
    manifest: dict[str, Any],
) -> None:
    from daecore.operations.context import require_operation_authority
    from daecore.testing.crashpoints import crashpoint

    require_operation_authority(Authority.CANONICAL_STORE, Effect.REPLACE)
    require_operation_authority(Authority.KEY_MATERIAL, Effect.MUTATE)
    meta = manifest["canonical"]["meta"]
    live_meta = home / "meta.enc"
    _remove_database(live_meta)
    if meta["included"]:
        live_meta.parent.mkdir(parents=True, exist_ok=True)
        _patiently(os.replace, stage / "meta.enc", live_meta)

    # The next open must detect mixed generations if the process stops here.
    crashpoint('restore-meta-replaced')

    live_projects = home / "projects"
    if file_probe.path_exists(live_projects):
        _require_directory(live_projects, 'projects')
        _patiently(shutil.rmtree, live_projects)
    _patiently(os.replace, stage / "projects", live_projects)

    _publish_custody(home, stage)


def _publish_custody(home: Path, stage: Path) -> None:
    keystore = home / ".keystore"
    if file_probe.path_exists(keystore):
        _require_directory(keystore, 'keystore')
    keystore.mkdir(parents=True, exist_ok=True)
    staged_envelopes = stage / "key-envelopes"
    if file_probe.path_is_dir(staged_envelopes):
        for source in sorted(staged_envelopes.iterdir(), key=lambda item: item.name):
            target = keystore / source.name
            # A recovery copy never replaces a working live platform key.
            if not file_probe.path_exists(target):
                _patiently(os.replace, source, target)
    staged_identity = stage / "identity" / "home-id.json"
    live_identity = keystore / "home-id.json"
    if file_probe.path_is_file(staged_identity) and not file_probe.path_exists(live_identity):
        _patiently(os.replace, staged_identity, live_identity)


def _verify_live_meta(home, meta, master_key):
    if meta["included"]:
        assert master_key is not None
        observed = inspection.inspect_meta(home / "meta.enc", master_key)
        expected = (
            str(meta["schema_version"]),
            str(meta["semantic_sha256"]),
            int(meta["governed_row_count"]),
            int(meta["ledger_sequence"]),
            str(meta["ledger_event_hash"]),
            str(meta["projection_digest"]),
        )
        actual = (
            observed.schema_version,
            observed.semantic_sha256,
            observed.governed_row_count,
            observed.ledger_sequence,
            observed.ledger_event_hash,
            observed.projection_digest,
        )
        if actual != expected:
            raise CheckpointError("restored meta-store differs from its checkpoint")
    elif file_probe.path_exists(home / "meta.enc"):
        raise CheckpointError("empty checkpoint left an undeclared meta-store")


def _verify_live_projects(home, manifest, master_key) -> int:
    declared_projects = {
        str(project["id"]): project for project in manifest["canonical"]["projects"]
    }
    live_projects = {
        path.parent.name
        for path in file_probe.path_glob(home / "projects", "*/store.enc")
        if file_probe.path_is_file(path)
    }
    if live_projects != set(declared_projects):
        raise CheckpointError("restored project inventory differs from its checkpoint")
    record_count = 0
    for project_id, expected_project in declared_projects.items():
        assert master_key is not None
        observed = inspection.inspect_project(
            home / "projects" / project_id / "store.enc",
            project_id,
            master_key,
        )
        expected = (
            str(expected_project["schema_version"]),
            str(expected_project["semantic_sha256"]),
            int(expected_project["record_count"]),
            int(expected_project["canonical_row_count"]),
            int(expected_project["projection_outbox_count"]),
            int(expected_project["projection_outbox_max_seq"]),
        )
        actual = (
            observed.schema_version,
            observed.semantic_sha256,
            observed.record_count,
            observed.canonical_row_count,
            observed.projection_outbox_count,
            observed.projection_outbox_max_seq,
        )
        if actual != expected:
            raise CheckpointError(f"restored project {project_id} differs from its checkpoint")
        record_count += observed.record_count
    return record_count


def _verify_live_state(
    home: Path,
    manifest: dict[str, Any],
    master_key: bytes | None,
) -> int:
    meta = manifest["canonical"]["meta"]
    _verify_live_meta(home, meta, master_key)
    record_count = _verify_live_projects(home, manifest, master_key)
    for envelope in manifest["key_envelopes"]:
        live = home / ".keystore" / envelope["name"]
        if not file_probe.path_is_file(live):
            raise CheckpointError("restored key envelope is missing")
    return record_count


def _bind_restored_custody(
    config: Any,
    home: Path,
    expected_master: bytes | None,
) -> None:
    """Finish provider ownership after restoring identity and key envelopes."""
    if expected_master is None:
        return
    import hmac

    from daecore.security.key_material import bootstrap_master

    resolved = bootstrap_master(config=config, home=home)
    if not hmac.compare_digest(bytes(resolved.key), bytes(expected_master)):
        raise CheckpointError(
            'restored key custody does not match the key that verified the checkpoint'
        )


def publish_and_verify(config, plan: RestorePlan, stage: Path, manifest) -> int:
    from daecore.testing.crashpoints import crashpoint

    home = plan.destination_home
    _publish_stage(home, stage, manifest)
    crashpoint('restore-published-pre-verify')
    if plan.custody_binding_required:
        _bind_restored_custody(config, home, plan.master_key)
    return _verify_live_state(home, manifest, plan.master_key)
