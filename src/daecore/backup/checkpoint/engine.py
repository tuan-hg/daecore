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
from typing import TYPE_CHECKING, Any

from daecore import disk_capacity, file_probe
from daecore._exclusive_lock import LockHeldError
from daecore.assurance.events import AssuranceEventType
from daecore.backup.checkpoint.contracts import (
    CHECKPOINT_KIND,
    CHECKPOINT_SCHEMA_VERSION,
    MANAGED_CHECKPOINT_DIRNAME,
    MANAGED_MIN_INTERVAL,
    MANIFEST_DIGEST_NAME,
    MANIFEST_NAME,
    MAX_MANIFEST_BYTES,
    CheckpointError,
    CheckpointInventoryEntry,
    CheckpointResult,
    CheckpointTrigger,
    canonical_json_bytes,
    checkpoint_reference,
    digest_json,
    format_timestamp,
    manifest_authentication,
    require_aware,
    retained_checkpoint_ids,
)
from daecore.file_hash import sha256_file
from daecore.memory.canonical.access_lock import StoreAccessBusyError, store_access
from daecore.operation_files import WorkArea, WorkError, WorkResult
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import domain_authority_scope
from daecore.private_files import write_private
from daecore.security.key_material import derive_meta_key
from daecore.stage_timings import stage as time_stage
from daecore.storage.database import database_family_paths
from daecore.storage.encrypted_snapshot import (
    BackupRestoreError,
    EncryptedStoreSnapshot,
    backup_encrypted_store,
)
from daecore.storage.meta_store import open_meta_store
from daecore.time_utils import utc_now

from . import inspection
from . import inventory as checkpoint_inventory
from .verify import (
    CheckpointInUse,
    CreationEvidence,
    _verify_checkpoint,
    checkpoint_access,
    load_manifest,
)

if TYPE_CHECKING:
    from daecore.memory.canonical.store_schema import StoreRead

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
        write_private(path, body)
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


def _checkpoint_id(trigger: CheckpointTrigger, created_at: datetime, source_digest: str) -> str:
    compact = created_at.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    suffix = {
        CheckpointTrigger.EXPLICIT: "e",
        CheckpointTrigger.MANAGED: "m",
        CheckpointTrigger.PRE_MUTATION: "p",
    }[trigger]
    return f"cp-{compact}-{source_digest[:12]}-{suffix}"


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


def _copy_space(database_bytes: int, small_file_bytes: int) -> int:
    # The online backup can hold destination main and WAL together. The third
    # allowance covers frames and coordination; publication renames the stage.
    return 3 * database_bytes + small_file_bytes + MAX_MANIFEST_BYTES + 1024 * 1024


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
        on_copy: Callable[[int, int], None] | None = None,
    ) -> None:
        self.home = Path(home)
        # The source files last fully inspected and found identical to a
        # verified checkpoint, with that checkpoint's id.
        self._unchanged_source: tuple | None = None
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
        self._on_copy = on_copy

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

    def pre_mutation_space(self) -> tuple[int, int, int, Path]:
        """Creation peak, retained image, global store undo and independent verification volume."""
        from daecore.memory.canonical.location import GLOBAL_MEMORY_STORE_ID

        from .verify import _scratch_parent

        files = inspection._source_files(self.home, self.master_key)
        sizes = {project: disk_capacity.logical_file_bytes(database_family_paths(path))
                 for project, path in files.projects}
        database_bytes = sum(sizes.values())
        if files.meta is not None:
            database_bytes += disk_capacity.logical_file_bytes(database_family_paths(files.meta))
        small = sum(item.size_bytes for item in files.envelopes)
        if files.identity is not None:
            small += files.identity.size_bytes
        scratch = _scratch_parent(None)
        return (_copy_space(database_bytes, small), database_bytes + small + MAX_MANIFEST_BYTES,
                sizes.get(GLOBAL_MEMORY_STORE_ID, 0), scratch if file_probe.path_is_dir(scratch) else scratch.parent)

    def _require_copy_capacity(self, destination: Path, databases: tuple[Path, ...],
                               files: tuple[inspection._FileIdentity, ...]) -> None:
        from daecore.artifact_cleanup import prepare_capacity

        def inspect():
            database_bytes = disk_capacity.logical_file_bytes(
                path for database in databases for path in database_family_paths(database))
            required = _copy_space(database_bytes, sum(item.size_bytes for item in files))
            return disk_capacity.assess_capacity([(destination, required)])

        result = prepare_capacity(self.home, inspect=inspect, fits=lambda plan: plan.sufficient)
        shortfall = result.after.shortfall
        if shortfall is not None:
            raise CheckpointError(
                f'checkpoint copy needs {shortfall.required_bytes} additional bytes under {destination}; '
                f'{shortfall.free_bytes} are free; existing recovery copies remain protected')
        if not result.allowed:
            error = result.after.error
            raise CheckpointError(f'checkpoint copy capacity cannot be measured: {error}')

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
                    small_files = (*files.envelopes, *((files.identity,) if files.identity is not None else ()))
                    self._require_copy_capacity(self.home, tuple(path for path, _key in databases), small_files)
                    for item in small_files:
                        _copy_exact(item, snapshot / '.keystore' / item.name, description=item.name)
                    for database in pinned:
                        database.backup_to(
                            snapshot / database.path.relative_to(self.home), owner_home=self.home, on_copy=self._on_copy,
                        )
                yield inspection.inspect_source(snapshot, self.master_key)
        except CheckpointError:
            raise
        except (BackupRestoreError, WorkError, LockHeldError, OSError) as exc:
            raise CheckpointError(f'checkpoint source capture failed: {exc}') from exc

    def _managed_boundary(self) -> tuple[tuple[int, int], ...] | None:
        return checkpoint_inventory.boundary(
            self.managed_root, home=self.home if self._default_managed_root else None,
        )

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

    @time_stage('copy')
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
                    caller_verifies=True,
                    on_copy=self._on_copy,
                )
            except BackupRestoreError as exc:
                raise CheckpointError(str(exc)) from exc
            # Reuse the captured identity as the expected manifest. The
            # independent destination verifier must reproduce it before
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
                    caller_verifies=True,
                    on_copy=self._on_copy,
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
        from daecore.memory.publication import checked_handoff, exclusion_generation
        from daecore.testing.crashpoints import crashpoint

        def current_content():
            try:
                for project in source.projects:
                    exclusion_generation(self.home, project.erasure_generation_floor, master_key=self.master_key)
            except RuntimeError as exc:
                raise CheckpointError('memory exclusion state changed; create a new checkpoint from current state') from exc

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
            databases = tuple(item.source_path for item in (source.meta, *source.projects) if item is not None)
            files = (*source.envelopes, *((source.identity,) if source.identity is not None else ()))
            self._require_copy_capacity(target_parent, databases, files)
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
                    creation=CreationEvidence(
                        ledger_proven=trigger is CheckpointTrigger.PRE_MUTATION,
                        whole_digests={item.project_id: item.whole_sha256 for item in source.projects},
                    ),
                )
                # A fully built, independently verified checkpoint that has not been
                # published. Dying here must leave the previous ring intact and the
                # stage reclaimable, never a half-visible checkpoint.
                crashpoint('checkpoint-verified-pre-publish')
                with checked_handoff(current_content), self._home_lease():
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
                    created_at=_manifest['created_at'],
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

    def artifact_census(self, *, seconds: float = _CLEANUP_SECONDS,
                        max_entries: int | None = None) -> checkpoint_inventory.CheckpointCensus:
        """One read-only inventory for operation owners and informational views."""
        return checkpoint_inventory.read_managed(
            self.managed_root, self.master_key,
            home=self.home if self._default_managed_root else None,
            seconds=seconds, max_entries=_MAX_CHECKPOINT_CENSUS if max_entries is None else max_entries,
        )

    def managed_inventory(self) -> tuple[CheckpointInventoryEntry, ...]:
        """Authenticated entries from a safe census; isolated damage is disclosed separately."""
        census = self.artifact_census()
        census.require_complete_scope()
        return census.entries

    def _breach_open(self) -> bool:
        """Whether the home holds a breach, which may need an earlier checkpoint to clear."""
        from daecore.assurance.integrity.breach import BreachWatcher

        return BreachWatcher(self.home).current_state().active

    def _prune_managed(self, *, now: datetime, just_created: str | None = None) -> tuple[WorkResult, ...]:
        """Release eligible artifacts; interrupted deletion stays retryable work."""
        # The handoff precedes checkpoint creation and outlives recovery. Keep
        # the whole ring until its owner releases it, including unreadable or
        # partial evidence. The caller's store lease excludes a new checkpoint
        # capture between this check and deletion; restore readers have pins.
        from daecore.daemon.update.artifacts import checkpoint_retention_blockers

        blockers = checkpoint_retention_blockers(self.home)
        if blockers:
            return blockers
        if self._breach_open():
            return (WorkResult(self.managed_root, 'retained', 'an older checkpoint may be needed to clear a breach'),)
        try:
            boundary = self._managed_boundary()
        except (OSError, CheckpointError) as exc:
            return (WorkResult(self.managed_root, 'failed', str(exc)),)
        census = self.artifact_census()
        inventory, outcomes = census.entries, census.outcomes
        # Adding checkpoints can displace a retained choice, but cannot make an
        # already excluded entry necessary. A partial census therefore permits
        # removing its excluded entries while keeping every uncertain artifact.
        keep = retained_checkpoint_ids(inventory, now=now)
        if just_created is not None:
            # The caller still holds store_access while binding its work to this checkpoint.
            # A clock adjustment can put the new copy outside the usual recent choices.
            keep.add(just_created)
        candidates = [item for item in inventory if item.checkpoint_id not in keep]
        results = list(outcomes)
        deadline = time.monotonic() + _CLEANUP_SECONDS
        if candidates:
            try:
                pinned = WorkArea(self.home).retained_references('transfer-rollback', deadline=deadline)
            except (OSError, WorkError) as exc:
                return (*results, WorkResult(self.managed_root, 'deferred', f'checkpoint dependencies are uncertain: {exc}'))
            candidates = [entry for entry in candidates
                          if checkpoint_reference(entry.checkpoint_id, entry.manifest_digest) not in pinned]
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

    def _newest_verified(self, now: datetime):
        """The newest recovery candidate the assurance ledger verified, or None."""
        inventory = checkpoint_inventory.recovery_candidates(self.managed_inventory(), now=now)
        if not inventory:
            return None
        store = open_meta_store(self.home, self.master_key, allow_provision=False, read_only=True)
        try:
            proof = store.assurance_ledger().checkpoint_status(
                {entry.checkpoint_id: entry.manifest_digest for entry in inventory})
        finally:
            store.close()
        verified_ids = {event.payload['checkpoint_id'] for event in proof.verified}
        return next((entry for entry in inventory if entry.checkpoint_id in verified_ids), None)

    @staticmethod
    def _capture_due(newest, now: datetime, source_digest: str | None = None) -> bool:
        return newest is None or (
            now - newest.created_at >= MANAGED_MIN_INTERVAL
            and (source_digest is None or newest.source_digest != source_digest)
        )

    def _managed_due(self, now: datetime, source_digest: str | None = None) -> bool:
        return self._capture_due(self._newest_verified(now), now, source_digest)

    def _source_change_token(self) -> tuple:
        """A cheap fingerprint of what a capture reads.

        Each database's and write log's size and modification time, plus the
        key envelope and identity evidence. Shared-memory files are left out
        because readers change them. Any committed write changes the token; a
        changed token only leads to a full inspection, never to a skipped one.
        """
        files = inspection._source_files(self.home, self.master_key)
        stamps = []
        for path in (*((files.meta,) if files.meta is not None else ()), *(path for _project, path in files.projects)):
            for candidate in (path, path.with_name(path.name + '-wal')):
                try:
                    info = candidate.stat()
                except FileNotFoundError:
                    info = None
                # Opening a store creates an empty write log and closing it may
                # remove the log; an empty log holds no data either way.
                if info is None or (candidate != path and info.st_size == 0):
                    stamps.append((str(candidate), 0, None))
                else:
                    stamps.append((str(candidate), info.st_size, info.st_mtime_ns))
        return tuple(stamps), files.envelopes, files.identity

    def maybe_create_managed(self, *, idle: bool) -> CheckpointResult | None:
        """Create at the first idle opportunity after six hours once state changed.

        A full capture copies and inspects every canonical store, so state an
        earlier capture already found unchanged is not inspected again until
        a write changes the source files or that checkpoint stops protecting them."""
        with domain_authority_scope(
            internal_operation_type=_CREATE_OPERATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            applicable = self.refresh_applicability()
            if not applicable or not idle or self._breach_open():
                return None
            with self._home_lease():
                now = self._now()
                newest = self._newest_verified(now)
                if not self._capture_due(newest, now):
                    return None
                token = self._source_change_token()
                # Skip only while the same verified checkpoint still matches
                # the same source files; a lost checkpoint is replaced.
                if newest is not None and (token, newest.checkpoint_id) == self._unchanged_source:
                    return None
            with self._source_snapshot() as source:
                with self._home_lease():
                    newest = self._newest_verified(now)
                    if not self._capture_due(newest, now, source.source_digest):
                        if newest.source_digest == source.source_digest:
                            self._unchanged_source = (token, newest.checkpoint_id)
                        return None
                self._unchanged_source = None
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

    def plan_explicit_restore(self, checkpoint: Path | str):
        """Build the immutable replacement plan shown before approval."""
        from .restore import plan_restore

        return plan_restore(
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

    def rollback_memory_store(self, checkpoint_id: str, manifest_digest: str) -> None:
        """Restore only the fenced writer's canonical database, including its outbox."""
        from daecore._atomic_file import publication_area
        from daecore.backup.checkpoint.contracts import validate_checkpoint_id
        from daecore.file_read import open_checked_regular
        from daecore.memory.canonical.location import (
            GLOBAL_MEMORY_STORE_ID,
            memory_store_location_for_home,
        )
        from daecore.operation_files import replace_file, sync_parent
        from daecore.operations.context import require_operation_authority
        from daecore.tree_copy import remove_control_file

        require_operation_authority(Authority.CANONICAL_STORE, Effect.REPLACE)
        checkpoint = self.managed_root / validate_checkpoint_id(checkpoint_id)
        target = memory_store_location_for_home(self.home).store_dir / 'store.enc'
        with self._home_lease(), checkpoint_access(checkpoint):
            manifest, digest = load_manifest(checkpoint)
            if (digest != manifest_digest or manifest['checkpoint_id'] != checkpoint_id
                    or manifest['trigger'] != 'pre-mutation'
                    or not hmac.compare_digest(manifest['authentication'], manifest_authentication(manifest, self.master_key))):
                raise CheckpointError('the pinned recovery checkpoint no longer matches the publication')
            entry = next((p for p in manifest['canonical']['projects'] if p['id'] == GLOBAL_MEMORY_STORE_ID), None)
            if entry is None:
                for member in reversed(database_family_paths(target)):
                    remove_control_file(member)
                if file_probe.path_is_dir(target.parent):
                    sync_parent(target)
                return
            target.parent.mkdir(parents=True, exist_ok=True)
            with publication_area(target, owner_home=self.home).atomic_file() as stage:
                observed = hashlib.sha256()
                with open_checked_regular(checkpoint / entry['path']) as fd:
                    while block := os.read(fd, 1 << 20):
                        observed.update(block)
                        stage.handle.write(block)
                if observed.hexdigest() != entry['ciphertext_sha256']:
                    raise CheckpointError('the pinned memory database failed its content check')
                stage.handle.flush()
                os.fsync(stage.handle.fileno())
                with stage.publication() as source:
                    for sidecar in database_family_paths(target):
                        if sidecar != target:
                            remove_control_file(sidecar)
                    replace_file(source, target)
                    sync_parent(target)

    def ensure_pre_mutation(
        self,
        *,
        expires_at: datetime | None = None,
        held_store: StoreRead | None = None,
    ) -> CheckpointResult | None:
        """Seal the current state before a high-risk canonical mutation.

        Expiring recovery material keeps its exact expiry and can never
        become an anchor. Permanent erasure never calls this: a completed
        forget deliberately leaves no recovery material at all.

        A caller that read a store and has held it unchanged since passes that
        ``held_store``, which is not read again. The copy must still match that
        read, so a store that did change refuses the checkpoint.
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
                source = inspection.inspect_source(self.home, self.master_key, held_store=held_store)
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
                        created_at=manifest['created_at'],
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
                cleanup = self._prune_managed(now=now, just_created=result.checkpoint_id if result else None)
                for outcome in cleanup:
                    if outcome.status == 'failed':
                        import logging
                        logging.getLogger(__name__).warning('checkpoint cleanup pending: %s', outcome.reason)
                return result


__all__ = ["CanonicalCheckpointEngine"]
