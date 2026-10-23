"""Creation, scheduling, and retention for canonical-state checkpoints."""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore._exclusive_lock import LockHeldError
from daecore.assurance.events import AssuranceEventType
from daecore.backup.checkpoint.contracts import (
    CHECKPOINT_KIND,
    CHECKPOINT_SCHEMA_VERSION,
    MANAGED_CHECKPOINT_DIRNAME,
    MANAGED_MIN_INTERVAL,
    MANIFEST_DIGEST_NAME,
    MANIFEST_NAME,
    CheckpointError,
    CheckpointInventoryEntry,
    CheckpointResult,
    CheckpointTrigger,
    UnsupportedCheckpointFormat,
    canonical_json_bytes,
    digest_json,
    format_timestamp,
    manifest_authentication,
    parse_timestamp,
    require_aware,
    retained_checkpoint_ids,
)
from daecore.file_hash import sha256_file
from daecore.memory.canonical.access_lock import StoreAccessBusyError, store_access
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import domain_authority_scope
from daecore.security.key_material import derive_meta_key
from daecore.storage.encrypted_snapshot import (
    BackupRestoreError,
    EncryptedStoreSnapshot,
    backup_encrypted_store,
)
from daecore.storage.meta_store import open_meta_store
from daecore.time_utils import utc_now
from daecore.work import WorkArea, WorkError, WorkResult

from . import inspection
from .verify import (
    CheckpointInUse,
    _verify_checkpoint,
    checkpoint_access,
    load_manifest,
)

_CREATE_OPERATION = INTERNAL_OPERATION_TYPES["recovery-checkpoint-create"]
_MAX_CHECKPOINT_CENSUS = 4096
_CLEANUP_SECONDS = 2.0
def collect_checkpoint_artifacts(home: Path) -> tuple[WorkResult, ...]:
    """Authenticate managed retention choices; collect independently owned work."""
    from daecore.operations.context import require_operation_authority
    from daecore.security.key_material import KeyMaterialUnavailableError, resolve_master

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    engine = CanonicalCheckpointEngine(home, None)
    results = []
    try:
        if engine._managed_boundary() is not None:
            try:
                engine.master_key = bytes(resolve_master(home=home).key)
            except KeyMaterialUnavailableError as exc:
                raise CheckpointError(f'checkpoint retention needs initialized key custody: {exc}') from exc
            with store_access(home, operation='checkpoint cleanup', timeout_seconds=0):
                results.extend(engine._prune_managed(now=utc_now()))
    except StoreAccessBusyError:
        results.append(WorkResult(engine.managed_root, 'deferred', 'canonical state is in use'))
    except (OSError, CheckpointError, WorkError) as exc:
        results.append(WorkResult(engine.managed_root, 'failed', str(exc)))
    # Read pins live in the existing independent verification space, not in
    # canonical state. They carry no content and use the same lifetime rules.
    from .verify import collect_verification_scratch

    try:
        results.extend(collect_verification_scratch())
    except (OSError, CheckpointError, WorkError) as exc:
        results.append(WorkResult(engine.managed_root, 'failed', f'verification scratch cleanup: {exc}'))
    return tuple(results)


def _write_private_file(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            path.chmod(0o600)
        except OSError:
            pass
    except OSError as exc:
        raise CheckpointError(f"could not write staged checkpoint file {path.name}") from exc


def _copy_exact(source: inspection._FileIdentity, destination: Path, *, description: str) -> dict[str, Any]:
    body = inspection._read_small_file(source.source_path, description=description)
    digest = hashlib.sha256(body).hexdigest()
    if len(body) != source.size_bytes or not hmac.compare_digest(digest, source.sha256):
        raise CheckpointError(f"{description} changed during checkpoint creation")
    _write_private_file(destination, body)
    return {
        "ciphertext_sha256": digest,
        "size_bytes": len(body),
    }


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


def _checkpoint_id(trigger: CheckpointTrigger, created_at: datetime, source_digest: str) -> str:
    compact = created_at.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    suffix = {
        CheckpointTrigger.EXPLICIT: "e",
        CheckpointTrigger.MANAGED: "m",
        CheckpointTrigger.PRE_MUTATION: "p",
    }[trigger]
    return f"cp-{compact}-{source_digest[:12]}-{suffix}"


def _checkpoint_declares_current_schemas(path: Path) -> bool:
    """Whether this runtime can attempt the checkpoint's encrypted stores.

    The managed interval protects ordinary checkpoint work. It must not keep
    the only restore point on a schema the running code deliberately refuses
    to open after an upgrade. This is a cheap manifest decision; full content
    and restore verification remain owned by the checkpoint verifier.
    """
    from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
    from daecore.storage.encrypted_meta_schema import ENCRYPTED_META_SCHEMA_VERSION

    manifest, _digest = load_manifest(path)
    canonical = manifest["canonical"]
    meta = canonical["meta"]
    if meta["included"] and meta["schema_version"] != str(
        ENCRYPTED_META_SCHEMA_VERSION
    ):
        return False
    return all(
        project["schema_version"] == str(ENCRYPTED_SCHEMA_VERSION)
        for project in canonical["projects"]
    )


def _refuse_existing_entry(target: Path) -> None:
    """Refuse any entry already occupying the checkpoint destination.

    ``lstat`` is used rather than ``exists`` so a symlink or junction pointing
    at a missing path still counts as an occupied name: publishing through it
    would write outside the destination the operator named.
    """
    try:
        target.lstat()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise CheckpointError(
            f"checkpoint destination cannot be inspected: {exc}"
        ) from exc
    raise CheckpointError(
        f"checkpoint destination already exists: {target}. Every checkpoint is "
        "immutable at its destination; choose a new path."
    )


class CanonicalCheckpointEngine:
    """The single checkpoint engine used by explicit, managed, and mutation flows."""

    def __init__(
        self,
        home: Path | str,
        master_key: bytes | None,
        *,
        managed_root: Path | str | None = None,
        clock: Callable[[], datetime] = utc_now,
        on_manifest_sealed: Callable[[], None] | None = None,
    ) -> None:
        self.home = Path(home)
        self.master_key = None if master_key is None else bytes(master_key)
        if self.master_key is not None and len(self.master_key) != 32:
            raise ValueError("master_key must be exactly 32 bytes")
        self.managed_root = (
            Path(managed_root)
            if managed_root is not None
            else self.home / "recovery" / MANAGED_CHECKPOINT_DIRNAME
        )
        self._default_managed_root = managed_root is None
        self._clock = clock
        self._on_manifest_sealed = on_manifest_sealed

    def _now(self) -> datetime:
        return require_aware(self._clock(), field="checkpoint clock")

    def _manifest_sealed(self) -> None:
        # An observer may time verification separately from producing its
        # input. It neither verifies the checkpoint nor authorizes mutation.
        if self._on_manifest_sealed is not None:
            try:
                self._on_manifest_sealed()
            except Exception:  # noqa: BLE001 - phase telemetry cannot refuse a checkpoint
                pass

    def _home_lease(self):
        if not file_probe.path_exists(self.home):
            return contextlib.nullcontext()
        return store_access(self.home, operation="canonical checkpoint")

    @contextlib.contextmanager
    def _source_snapshot(self):
        """Capture one cross-store view; inspect only private copies after unlocking."""
        from daecore.security.key_material import derive_project_key

        try:
            with WorkArea(self.home).allocate(
                'checkpoint-source', reason='private canonical checkpoint source',
            ) as work:
                snapshot = work.payload
                snapshot.mkdir()
                with contextlib.ExitStack() as readers:
                    with self._home_lease():
                        files = inspection._source_files(self.home, self.master_key)
                        databases = []
                        if files.meta is not None:
                            assert self.master_key is not None
                            databases.append((files.meta, derive_meta_key(self.master_key)))
                        for project_id, path in files.projects:
                            assert self.master_key is not None
                            databases.append((path, derive_project_key(self.master_key, project_id)))
                        pinned = [readers.enter_context(EncryptedStoreSnapshot(path, key))
                                  for path, key in databases]
                        for item in (*files.envelopes, files.identity):
                            if item is not None:
                                _copy_exact(
                                    item, snapshot / '.keystore' / item.name,
                                    description=item.name,
                                )
                    for database in pinned:
                        database.backup_to(
                            snapshot / database.path.relative_to(self.home), owner_home=self.home,
                        )
                yield inspection.inspect_source(snapshot, self.master_key)
        except CheckpointError:
            raise
        except (BackupRestoreError, WorkError, LockHeldError, OSError) as exc:
            raise CheckpointError(f'checkpoint source capture failed: {exc}') from exc

    def _managed_boundary(self) -> tuple[tuple[int, int], ...] | None:
        """Bind the owned ring, including parents below an implicitly chosen home."""
        paths = (self.home / 'recovery', self.managed_root) if self._default_managed_root else (self.managed_root,)
        identities = []
        for path in paths:
            try:
                info = path.lstat()
            except FileNotFoundError:
                return None
            if file_probe.path_is_symlink(path) or getattr(info, 'st_file_attributes', 0) & 0x400 or not file_probe.path_is_dir(path):
                raise CheckpointError('managed checkpoint boundary is linked or not a directory')
            identities.append((info.st_dev, info.st_ino))
        return tuple(identities)

    def refresh_applicability(self) -> bool:
        """Set the durable one-way latch after first restorable state appears."""
        with domain_authority_scope(
            internal_operation_type=_CREATE_OPERATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            with self._home_lease():
                from daecore.security.key_material import home_identity

                # Every checkpoint, including an intentionally empty one,
                # must be bound to one installation before it can be approved
                # as a complete replacement later.
                home_identity(create=True, home=self.home)
                if self.master_key is not None and file_probe.path_is_file(self.home / "meta.enc"):
                    store = open_meta_store(
                        self.home,
                        self.master_key,
                        allow_provision=False,
                    )
                    try:
                        if store.assurance_ledger().recovery_policy() is not None:
                            return True
                    finally:
                        store.close()
            with self._source_snapshot() as source:
                if not source.restorable:
                    return False
                if self.master_key is None:
                    raise CheckpointError("restorable state has no usable master key")
                with self._home_lease():
                    return self._latch_applicability(source)

    def _latch_applicability(self, source: inspection._SourceState) -> bool:
        store = open_meta_store(self.home, self.master_key)
        try:
            ledger = store.assurance_ledger()
            if ledger.recovery_policy() is None:
                evidence_digest = digest_json(
                    {
                        "source_digest": source.source_digest,
                        "project_count": len(source.projects),
                        "record_count": source.record_count,
                        "governed_row_count": (
                            0 if source.meta is None else source.meta.governed_row_count
                        ),
                    }
                )
                ledger.append(
                    AssuranceEventType.RECOVERY_APPLICABILITY_LATCHED,
                    {
                        "state": "applicable",
                        "reason_code": "first_restorable_state",
                        "evidence_digest": evidence_digest,
                    },
                    correlation_id=f"recovery-latch-{evidence_digest[:24]}",
                    event_id=f"recovery-latch-{evidence_digest[:32]}",
                    timestamp=format_timestamp(self._now()),
                )
            return True
        finally:
            store.close()

    def _record_create_failure(self, checkpoint_id: str | None) -> bool:
        """Record a failed creation in the ledger; False tells the caller it is unrecorded."""
        if checkpoint_id is None:
            return False
        try:
            self._append_checkpoint_event(
                AssuranceEventType.CHECKPOINT_FAILED,
                checkpoint_id=checkpoint_id,
                state="failed",
                reason_code="checkpoint_create_failed",
            )
        except Exception:  # noqa: BLE001 - the caller learns the failure is unrecorded
            return False
        return True

    def _append_checkpoint_event(
        self,
        event_type: AssuranceEventType,
        *,
        checkpoint_id: str,
        state: str,
        manifest_digest: str | None = None,
        evidence_digest: str | None = None,
        reason_code: str | None = None,
    ) -> None:
        if self.master_key is None or not file_probe.path_is_file(self.home / "meta.enc"):
            return
        payload: dict[str, Any] = {"checkpoint_id": checkpoint_id, "state": state}
        if manifest_digest is not None:
            payload["manifest_digest"] = manifest_digest
        if evidence_digest is not None:
            payload["evidence_digest"] = evidence_digest
        if reason_code is not None:
            payload["reason_code"] = reason_code
        with self._home_lease():
            store = open_meta_store(self.home, self.master_key)
            try:
                event_suffix = event_type.value.replace(".", "-")
                store.assurance_ledger().append(
                    event_type,
                    payload,
                    correlation_id=f"checkpoint-{checkpoint_id}",
                    event_id=f"{event_suffix}-{checkpoint_id}",
                    timestamp=format_timestamp(self._now()),
                )
            finally:
                store.close()

    def _build_stage(
        self,
        stage: Path,
        *,
        source: inspection._SourceState,
        checkpoint_id: str,
        created_at: datetime,
        trigger: CheckpointTrigger,
        expires_at: datetime | None,
    ) -> tuple[dict[str, Any], str]:
        stage.mkdir(parents=False, exist_ok=False)
        meta_manifest: dict[str, Any] = {"included": False}
        if source.meta is not None:
            assert self.master_key is not None
            destination = stage / "canonical" / "meta.enc"
            try:
                backup_encrypted_store(
                    source.meta.source_path,
                    destination,
                    derive_meta_key(self.master_key),
                    owner_home=self.home,
                    expected_digest=source.meta.semantic_sha256,
                )
            except BackupRestoreError as exc:
                raise CheckpointError(str(exc)) from exc
            # Reuse the captured identity as the expected manifest. The
            # independent destination verifier below must reproduce it before
            # publication; an intervening source change still refuses.
            expected = source.meta
            _remove_staged_database_sidecars(destination)
            meta_manifest = {
                "included": True,
                "path": "canonical/meta.enc",
                **_database_file_fields(destination),
                "schema_version": expected.schema_version,
                "semantic_sha256": expected.semantic_sha256,
                "governed_row_count": expected.governed_row_count,
                "ledger_sequence": expected.ledger_sequence,
                "ledger_event_hash": expected.ledger_event_hash,
                "projection_digest": expected.projection_digest,
            }

        project_manifests: list[dict[str, Any]] = []
        from daecore.security.key_material import derive_project_key

        for project in source.projects:
            assert self.master_key is not None
            relative = f"canonical/projects/{project.project_id}/store.enc"
            destination = stage / Path(relative)
            try:
                backup_encrypted_store(
                    project.source_path,
                    destination,
                    derive_project_key(self.master_key, project.project_id),
                    owner_home=self.home,
                )
            except BackupRestoreError as exc:
                raise CheckpointError(str(exc)) from exc
            expected = project
            _remove_staged_database_sidecars(destination)
            project_manifests.append(
                {
                    "id": project.project_id,
                    "path": relative,
                    **_database_file_fields(destination),
                    "schema_version": expected.schema_version,
                    "semantic_sha256": expected.semantic_sha256,
                    "record_count": expected.record_count,
                    "canonical_row_count": expected.canonical_row_count,
                    "projection_outbox_count": expected.projection_outbox_count,
                    "projection_outbox_max_seq": expected.projection_outbox_max_seq,
                }
            )

        envelope_manifests: list[dict[str, Any]] = []
        for envelope in source.envelopes:
            relative = f"key-envelopes/{envelope.name}"
            fields = _copy_exact(
                envelope,
                stage / Path(relative),
                description=f"key envelope {envelope.name}",
            )
            envelope_manifests.append(
                {"name": envelope.name, "path": relative, **fields}
            )

        identity_manifest: dict[str, Any] = {"included": False}
        if source.identity is not None:
            relative = "identity/home-id.json"
            fields = _copy_exact(
                source.identity,
                stage / Path(relative),
                description="home identity",
            )
            identity_manifest = {
                "included": True,
                "path": relative,
                "home_id": source.identity.home_id,
                **fields,
            }

        manifest = {
            "kind": CHECKPOINT_KIND,
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "checkpoint_id": checkpoint_id,
            "created_at": format_timestamp(created_at),
            "trigger": trigger.value,
            "expires_at": None if expires_at is None else format_timestamp(expires_at),
            "source_digest": source.source_digest,
            "canonical": {
                "meta": meta_manifest,
                "projects": project_manifests,
            },
            "key_envelopes": envelope_manifests,
            "identity": identity_manifest,
        }
        manifest['authentication'] = manifest_authentication(manifest, self.master_key)
        body = canonical_json_bytes(manifest)
        manifest_digest = hashlib.sha256(body).hexdigest()
        _write_private_file(stage / MANIFEST_NAME, body)
        _write_private_file(
            stage / MANIFEST_DIGEST_NAME,
            (manifest_digest + "\n").encode("ascii"),
        )
        self._manifest_sealed()
        return manifest, manifest_digest

    @staticmethod
    def _publish(stage: Path, target: Path) -> None:
        """Move the verified staging directory onto an unoccupied name.

        Every checkpoint is immutable at its destination, so publication never
        replaces or merges into anything. Nonexistence is rechecked here, at
        the commit boundary, rather than trusted from planning time: a
        destination that appeared in between must refuse rather than be
        overwritten.

        ``os.rename`` is used rather than ``os.replace`` because it refuses an
        existing destination on Windows and a non-empty one everywhere. It is
        not a complete interlock: POSIX ``rename(2)`` will still replace an
        empty directory that appeared after the recheck. Concurrency is the
        home lease's job -- ``_create`` holds it during publication --
        and an empty directory holds no checkpoint to lose, so
        that residual window destroys nothing.
        """
        _refuse_existing_entry(target)
        try:
            os.rename(stage, target)
        except OSError as exc:
            raise CheckpointError(
                f"checkpoint destination was claimed during publication: {exc}"
            ) from exc

    def _create(
        self,
        target: Path,
        *,
        trigger: CheckpointTrigger,
        expires_at: datetime | None,
        source: inspection._SourceState,
        checkpoint_id: str | None = None,
        created_at: datetime | None = None,
    ) -> CheckpointResult | None:
        from daecore.testing.crashpoints import crashpoint

        target_parent = target.parent
        target_parent.mkdir(parents=True, exist_ok=True)
        _refuse_existing_entry(target)
        created_at = (
            self._now()
            if created_at is None
            else require_aware(created_at, field="checkpoint created_at")
        )
        normalized_expiry = (
            None
            if expires_at is None
            else require_aware(expires_at, field="checkpoint expires_at")
        )
        source_verified = False
        resolved_id = checkpoint_id
        try:
            area = WorkArea.for_publication(self.home, target)
            with area.allocate('checkpoint', reason='unpublished checkpoint creation files') as work:
                stage = work.payload
                source_verified = True
                if resolved_id is None:
                    resolved_id = _checkpoint_id(trigger, created_at, source.source_digest)
                _manifest, manifest_digest = self._build_stage(
                    stage,
                    source=source,
                    checkpoint_id=resolved_id,
                    created_at=created_at,
                    trigger=trigger,
                    expires_at=normalized_expiry,
                )
                # A pre-mutation source was fully proved by its inspection and
                # the copy must match its semantic digest. Explicit and managed
                # backups keep an independent ledger proof of their copy.
                verification = _verify_checkpoint(
                    stage,
                    master_key=self.master_key,
                    scratch_root=None,
                    immutable=True,
                    ledger_proven=trigger is CheckpointTrigger.PRE_MUTATION,
                )
                # A fully built, independently verified checkpoint that has not been
                # published. Dying here must leave the previous ring intact and the
                # stage reclaimable, never a half-visible checkpoint.
                crashpoint('checkpoint-verified-pre-publish')
                with self._home_lease():
                    # Another creator may have finished while this private copy
                    # was checked. Never publish an older managed snapshot over it.
                    if trigger is CheckpointTrigger.MANAGED and not self._managed_due(
                        created_at, source.source_digest,
                    ):
                        return None
                    self._publish(stage, target)
                    # The checkpoint directory is live but no ledger event names it.
                    # Dying here must not let a later read treat it as verified.
                    crashpoint('checkpoint-published-pre-event')
                    self._append_checkpoint_event(
                        AssuranceEventType.CHECKPOINT_CREATED,
                        checkpoint_id=resolved_id,
                        state="created",
                        manifest_digest=manifest_digest,
                    )
                    self._append_checkpoint_event(
                        AssuranceEventType.CHECKPOINT_VERIFIED,
                        checkpoint_id=resolved_id,
                        state="verified",
                        manifest_digest=manifest_digest,
                        evidence_digest=verification.evidence_digest,
                    )
                return CheckpointResult(
                    path=target,
                    checkpoint_id=resolved_id,
                    manifest_digest=manifest_digest,
                    source_digest=source.source_digest,
                    meta_included=source.meta is not None,
                    project_count=len(source.projects),
                    record_count=source.record_count,
                    key_envelope_count=len(source.envelopes),
                    empty=not source.restorable,
                )
        except CheckpointError as exc:
            exc.failure_recorded = source_verified and self._record_create_failure(resolved_id)
            raise
        except Exception as exc:
            wrapped = CheckpointError(f"checkpoint creation failed: {exc}")
            wrapped.failure_recorded = source_verified and self._record_create_failure(resolved_id)
            raise wrapped from exc

    def create_explicit(
        self,
        target: Path | str,
        *,
        expires_at: datetime | None = None,
    ) -> CheckpointResult:
        """Create and independently verify an operator-selected checkpoint.

        The destination must not already exist. A checkpoint is immutable
        recovery material: replacing one in place would destroy the only
        verified copy of the state it captured at the moment a person is most
        likely to need it.
        """
        if self.master_key is None:
            raise CheckpointError('initialized key custody is required to create a checkpoint; run `daecore setup` first')
        with domain_authority_scope(
            internal_operation_type=_CREATE_OPERATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            self.refresh_applicability()
            with self._source_snapshot() as source:
                result = self._create(
                    Path(target),
                    trigger=CheckpointTrigger.EXPLICIT,
                    expires_at=expires_at,
                    source=source,
                )
                assert result is not None
                return result

    def managed_inventory(self) -> tuple[CheckpointInventoryEntry, ...]:
        """Return every sealed checkpoint in the managed ring; ignore unknown files."""
        entries, outcomes = self._managed_inventory()
        incomplete = [item.reason for item in outcomes if item.status in {'failed', 'deferred'}]
        if incomplete:
            raise CheckpointError('managed checkpoint inventory is incomplete: ' + '; '.join(incomplete))
        return entries

    def managed_census(self) -> tuple[tuple[CheckpointInventoryEntry, ...], tuple[str, ...]]:
        """The managed checkpoints that could be read, newest first, and why any
        others could not. Each entry authenticated on its own, so a damaged
        checkpoint never hides the rest; restore still verifies the one picked."""
        entries, outcomes = self._managed_inventory()
        return entries, tuple(
            item.reason if item.path == self.managed_root else f'{item.path.name}: {item.reason}'
            for item in outcomes if item.status in {'failed', 'deferred'})

    def _managed_inventory(self) -> tuple[tuple[CheckpointInventoryEntry, ...], tuple[WorkResult, ...]]:
        """Keep retention evidence separate from excluded or unreadable artifacts."""
        entries: list[CheckpointInventoryEntry] = []
        outcomes = []
        deadline = time.monotonic() + _CLEANUP_SECONDS
        try:
            if self._managed_boundary() is None:
                return (), ()
            candidates = []
            with os.scandir(self.managed_root) as children:
                for count, child in enumerate(children):
                    if count >= _MAX_CHECKPOINT_CENSUS or time.monotonic() >= deadline:
                        outcomes.append(WorkResult(self.managed_root, 'deferred', 'checkpoint inventory budget exhausted'))
                        break
                    candidates.append(self.managed_root / child.name)
        except FileNotFoundError:
            return (), ()
        except (OSError, CheckpointError) as exc:
            return (), (WorkResult(self.managed_root, 'failed', str(exc)),)
        for candidate in sorted(candidates):
            if time.monotonic() >= deadline:
                outcomes.append(WorkResult(self.managed_root, 'deferred', 'checkpoint inventory budget exhausted'))
                break
            if candidate.name.startswith('.'):
                continue
            try:
                info = candidate.lstat()
                if file_probe.path_is_symlink(candidate) or getattr(info, 'st_file_attributes', 0) & 0x400 or not file_probe.path_is_dir(candidate):
                    continue
                if not file_probe.path_is_file(candidate / MANIFEST_NAME):
                    continue
                manifest, manifest_digest = load_manifest(candidate)
                from .verify import authenticate_manifest

                authenticate_manifest(manifest, self.master_key)
                if (manifest['trigger'] not in {CheckpointTrigger.MANAGED.value, CheckpointTrigger.PRE_MUTATION.value}
                        or candidate.name != manifest['checkpoint_id']):
                    outcomes.append(WorkResult(candidate, 'retained', 'checkpoint does not belong to the managed ring'))
                    continue
                entries.append(
                    CheckpointInventoryEntry(
                        checkpoint_id=str(manifest['checkpoint_id']),
                        path=candidate,
                        created_at=parse_timestamp(manifest['created_at'], field='created_at'),
                        manifest_digest=manifest_digest,
                        source_digest=str(manifest['source_digest']),
                        expires_at=(None if manifest['expires_at'] is None else
                                    parse_timestamp(manifest['expires_at'], field='expires_at')),
                    )
                )
            except UnsupportedCheckpointFormat as exc:
                outcomes.append(WorkResult(candidate, 'retained', str(exc)))
            except FileNotFoundError:
                outcomes.append(WorkResult(candidate, 'absent', 'checkpoint was already removed'))
            except (OSError, CheckpointError, ValueError) as exc:
                outcomes.append(WorkResult(candidate, 'failed', str(exc)))
        return (tuple(sorted(entries, key=lambda item: (item.created_at, item.checkpoint_id), reverse=True)),
                tuple(outcomes))

    def _prune_managed(self, *, now: datetime) -> tuple[WorkResult, ...]:
        """Release eligible artifacts; interrupted deletion stays retryable work."""
        # The handoff precedes checkpoint creation and outlives recovery. Keep
        # the whole ring until its owner releases it, including unreadable or
        # partial evidence. The caller's store lease excludes a new checkpoint
        # capture between this check and deletion; restore readers have pins.
        from daecore.daemon.update_transaction import checkpoint_retention_blockers

        blockers = checkpoint_retention_blockers(self.home)
        if blockers:
            return blockers
        try:
            boundary = self._managed_boundary()
        except (OSError, CheckpointError) as exc:
            return (WorkResult(self.managed_root, 'failed', str(exc)),)
        inventory, outcomes = self._managed_inventory()
        # Adding checkpoints can displace a retained choice, but cannot make an
        # already excluded entry necessary. A partial census therefore permits
        # removing its excluded entries while keeping every uncertain artifact.
        keep = retained_checkpoint_ids(inventory, now=now)
        candidates = [item for item in inventory if item.checkpoint_id not in keep]
        results = list(outcomes)
        deadline = time.monotonic() + _CLEANUP_SECONDS
        for count, entry in enumerate(candidates):
            if count >= 128 or time.monotonic() >= deadline:
                results.append(WorkResult(self.managed_root, 'deferred', 'checkpoint cleanup budget exhausted'))
                break
            assert entry.path is not None
            source = entry.path.absolute()
            try:
                if source.parent != self.managed_root.absolute() or file_probe.path_is_symlink(source) or getattr(source.lstat(), 'st_file_attributes', 0) & 0x400:
                    raise CheckpointError('managed checkpoint prune escaped its ring')
                with checkpoint_access(source, removing=True):
                    if self._managed_boundary() != boundary:
                        results.append(WorkResult(source, 'changed', 'managed checkpoint boundary changed during retention'))
                        continue
                    _manifest, digest = load_manifest(source)
                    if digest != entry.manifest_digest:
                        results.append(WorkResult(source, 'changed', 'checkpoint changed during retention'))
                        continue
                    area = WorkArea.for_publication(self.home, source)
                    with area.allocate('checkpoint-prune', reason='outside the managed checkpoint recovery ring', reference=entry.checkpoint_id, timeout=0) as work:
                        os.replace(source, work.payload)
                        from daecore.testing.crashpoints import crashpoint
                        crashpoint('checkpoint-prune-detached')
                    if work.cleanup is not None:
                        results.append(work.cleanup)
            except CheckpointInUse:
                results.append(WorkResult(source, 'deferred', 'checkpoint has an active reader or restore plan'))
            except LockHeldError:
                results.append(WorkResult(source, 'deferred', 'checkpoint work allocation is busy'))
            except (OSError, CheckpointError, WorkError) as exc:
                results.append(WorkResult(source, 'failed', str(exc)))
        return tuple(results)

    def _managed_due(self, now: datetime, source_digest: str | None = None) -> bool:
        inventory = self.managed_inventory()
        newest = inventory[0] if inventory else None
        if newest is None or (
            newest.path is not None and not _checkpoint_declares_current_schemas(newest.path)
        ):
            return True
        return (
            now - newest.created_at >= MANAGED_MIN_INTERVAL
            and (source_digest is None or newest.source_digest != source_digest)
        )

    def maybe_create_managed(
        self,
        *,
        changed: bool,
        idle: bool,
    ) -> CheckpointResult | None:
        """Create at the first changed-and-idle opportunity after six hours."""
        with domain_authority_scope(
            internal_operation_type=_CREATE_OPERATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            applicable = self.refresh_applicability()
            if not applicable or not changed or not idle:
                return None
            with self._home_lease():
                now = self._now()
                if not self._managed_due(now):
                    return None
            with self._source_snapshot() as source:
                with self._home_lease():
                    if not self._managed_due(now, source.source_digest):
                        return None
                self.managed_root.mkdir(parents=True, exist_ok=True)
                checkpoint_id = _checkpoint_id(
                    CheckpointTrigger.MANAGED, now, source.source_digest
                )
                target = self.managed_root / checkpoint_id
                result = self._create(
                    target,
                    trigger=CheckpointTrigger.MANAGED,
                    expires_at=None,
                    source=source,
                    checkpoint_id=checkpoint_id,
                    created_at=now,
                )
                if result is None:
                    return None
                with self._home_lease():
                    cleanup = self._prune_managed(now=now)
                for outcome in cleanup:
                    if outcome.status == 'failed':
                        import logging
                        logging.getLogger(__name__).warning('checkpoint cleanup pending: %s', outcome.reason)
                return result

    def plan_explicit_restore(
        self, config: Any, checkpoint: Path | str,
    ):
        """Build the immutable replacement plan shown before approval."""
        from .restore import plan_restore

        return plan_restore(
            config,
            checkpoint,
            home=self.home,
            master_key=self.master_key,
        )

    def restore_explicit(self, config: Any, plan):
        """Apply one previously proved restore plan through the offline boundary."""
        from .restore import restore_checkpoint

        return restore_checkpoint(
            config,
            plan,
            home=self.home,
        )

    def ensure_pre_mutation(
        self,
        *,
        expires_at: datetime | None = None,
    ) -> CheckpointResult | None:
        """Seal the current state before a high-risk canonical mutation.

        Expiring recovery material keeps its exact expiry and can never
        become an anchor. Permanent erasure never calls this: a completed
        forget deliberately leaves no recovery material at all.
        """
        from daecore.operations.context import checkpoint_preparation_scope

        with checkpoint_preparation_scope(), domain_authority_scope(
            internal_operation_type=_CREATE_OPERATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            self.refresh_applicability()
            with self._home_lease():
                now = self._now()
                source = inspection.inspect_source(self.home, self.master_key)
                self.managed_root.mkdir(parents=True, exist_ok=True)
                checkpoint_id = _checkpoint_id(
                    CheckpointTrigger.PRE_MUTATION, now, source.source_digest
                )
                target = self.managed_root / checkpoint_id
                if file_probe.path_exists(target):
                    manifest, digest = load_manifest(target)
                    self._manifest_sealed()
                    verification = _verify_checkpoint(
                        target,
                        master_key=self.master_key,
                        scratch_root=None,
                        expected_manifest_digest=digest,
                    )
                    return CheckpointResult(
                        path=target,
                        checkpoint_id=checkpoint_id,
                        manifest_digest=digest,
                        source_digest=str(manifest["source_digest"]),
                        meta_included=bool(manifest["canonical"]["meta"]["included"]),
                        project_count=verification.project_count,
                        record_count=verification.record_count,
                        key_envelope_count=len(manifest["key_envelopes"]),
                        empty=verification.empty,
                    )
                result = self._create(
                    target,
                    trigger=CheckpointTrigger.PRE_MUTATION,
                    expires_at=expires_at,
                    source=source,
                    checkpoint_id=checkpoint_id,
                    created_at=now,
                )
                cleanup = self._prune_managed(now=now)
                for outcome in cleanup:
                    if outcome.status == 'failed':
                        import logging
                        logging.getLogger(__name__).warning('checkpoint cleanup pending: %s', outcome.reason)
                return result


__all__ = ["CanonicalCheckpointEngine"]
