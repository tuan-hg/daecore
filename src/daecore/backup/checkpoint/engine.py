"""Creation, scheduling, and retention for canonical-state checkpoints."""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import disk_capacity, file_probe
from daecore._exclusive_lock import LockHeldError
from daecore.assurance.events import AssuranceEventType
from daecore.backup.checkpoint.contracts import (
    MANAGED_CHECKPOINT_DIRNAME,
    MANAGED_MIN_INTERVAL,
    MAX_MANIFEST_BYTES,
    PRE_CHANGE_TRIGGERS,
    CheckpointError,
    CheckpointInventoryEntry,
    CheckpointResult,
    CheckpointTrigger,
    digest_json,
    format_timestamp,
    require_aware,
)
from daecore.file_replace import LONG_WAIT_S, sync_parent, while_busy
from daecore.memory.canonical.access_lock import StoreAccessBusyError, store_access
from daecore.operation_files.results import WorkError, WorkResult
from daecore.operation_files.work_area import WorkArea
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import domain_authority_scope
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
from .creation import Capture, CheckpointStage, copy_exact, source_change_token, source_databases
from .retention import Retention, report_cleanup
from .verify import (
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
                raise CheckpointError(
                    f'checkpoint retention needs initialized key custody: {exc}'
                ) from exc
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
        results.append(
            WorkResult(engine.managed_root, 'failed', f'verification scratch cleanup: {exc}')
        )
    return tuple(results)


def _refuse_existing_entry(target: Path) -> None:
    """A dangling link or junction still occupies a destination name."""
    try:
        target.lstat()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise CheckpointError(f"checkpoint destination cannot be inspected: {exc}") from exc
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
        sizes = {
            project: disk_capacity.logical_file_bytes(database_family_paths(path))
            for project, path in files.projects
        }
        database_bytes = sum(sizes.values())
        if files.meta is not None:
            database_bytes += disk_capacity.logical_file_bytes(database_family_paths(files.meta))
        small = sum(item.size_bytes for item in files.envelopes)
        if files.identity is not None:
            small += files.identity.size_bytes
        scratch = _scratch_parent(None)
        return (
            _copy_space(database_bytes, small),
            database_bytes + small + MAX_MANIFEST_BYTES,
            sizes.get(GLOBAL_MEMORY_STORE_ID, 0),
            scratch if file_probe.path_is_dir(scratch) else scratch.parent,
        )

    def _require_copy_capacity(
        self,
        destination: Path,
        databases: tuple[Path, ...],
        files: tuple[inspection._FileIdentity, ...],
    ) -> None:
        from daecore.artifact_cleanup import prepare_capacity

        def inspect():
            database_bytes = disk_capacity.logical_file_bytes(
                path for database in databases for path in database_family_paths(database)
            )
            required = _copy_space(database_bytes, sum(item.size_bytes for item in files))
            return disk_capacity.assess_capacity([(destination, required)])

        result = prepare_capacity(self.home, inspect=inspect, fits=lambda plan: plan.sufficient)
        shortfall = result.after.shortfall
        if shortfall is not None:
            raise CheckpointError(
                f'checkpoint copy needs {shortfall.required_bytes} additional bytes under {destination}; '
                f'{shortfall.free_bytes} are free; existing recovery copies remain protected'
            )
        if not result.allowed:
            error = result.after.error
            raise CheckpointError(f'checkpoint copy capacity cannot be measured: {error}')

    @contextlib.contextmanager
    def _source_snapshot(self):
        """Capture one cross-store view; inspect only private copies after unlocking."""

        try:
            with WorkArea(self.home).allocate(
                'checkpoint-source',
                reason='private canonical checkpoint source',
            ) as work:
                snapshot = work.payload
                snapshot.mkdir()
                with contextlib.ExitStack() as readers:
                    with self._home_lease():
                        files = inspection._source_files(self.home, self.master_key)
                        databases = source_databases(files, self.master_key)
                        pinned = [
                            readers.enter_context(EncryptedStoreSnapshot(path, key))
                            for path, key in databases
                        ]
                    small_files = (
                        *files.envelopes,
                        *((files.identity,) if files.identity is not None else ()),
                    )
                    self._require_copy_capacity(
                        self.home, tuple(path for path, _key in databases), small_files
                    )
                    for item in small_files:
                        copy_exact(item, snapshot / '.keystore' / item.name, description=item.name)
                    for database in pinned:
                        database.backup_to(
                            snapshot / database.path.relative_to(self.home),
                            owner_home=self.home,
                            on_copy=self._on_copy,
                        )
                yield inspection.inspect_source(snapshot, self.master_key)
        except CheckpointError:
            raise
        except (BackupRestoreError, WorkError, LockHeldError, OSError) as exc:
            raise CheckpointError(f'checkpoint source capture failed: {exc}') from exc

    def _managed_boundary(self) -> tuple[tuple[int, int], ...] | None:
        return checkpoint_inventory.boundary(
            self.managed_root,
            home=self.home if self._default_managed_root else None,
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

                # Even an empty replacement is bound to its installation.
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
    def _build_stage(self, stage: Path, *, source, capture: Capture):
        copy = partial(
            backup_encrypted_store,
            owner_home=self.home,
            caller_verifies=True,
            on_copy=self._on_copy,
        )
        sealed = CheckpointStage(stage, self.master_key, copy).seal(source, capture)
        self._manifest_sealed()
        return sealed

    @staticmethod
    def _publish(stage: Path, target: Path) -> None:
        """Give the finished checkpoint its place, under the home lease."""
        def publish() -> None:
            # POSIX rename can still replace an empty folder that appears after this check.
            _refuse_existing_entry(target)
            os.rename(stage, target)

        try:
            while_busy(publish, seconds=LONG_WAIT_S)
        except OSError as exc:
            raise CheckpointError(f"checkpoint could not be published: {exc}") from exc
        sync_parent(target)

    def _verify_stage(self, stage, source, trigger):
        # Only creation before a change can reuse a source ledger proof.
        return _verify_checkpoint(
            stage,
            master_key=self.master_key,
            scratch_root=None,
            creation=CreationEvidence(
                ledger_proven=trigger in PRE_CHANGE_TRIGGERS,
                whole_digests={item.project_id: item.whole_sha256 for item in source.projects},
            ),
        )

    def _record_publication(self, resolved_id, manifest_digest, verification):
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

    def _seal_and_publish(self, stage, target, source, capture):
        from daecore.memory.publication import checked_handoff, exclusion_generation
        from daecore.testing.crashpoints import crashpoint

        def current_content():
            try:
                for project in source.projects:
                    exclusion_generation(
                        self.home, project.erasure_generation_floor, master_key=self.master_key
                    )
            except RuntimeError as exc:
                raise CheckpointError(
                    'memory exclusion state changed; create a new checkpoint from current state'
                ) from exc

        manifest, digest = self._build_stage(stage, source=source, capture=capture)
        verification = self._verify_stage(stage, source, capture.trigger)
        crashpoint('checkpoint-verified-pre-publish')
        with checked_handoff(current_content), self._home_lease():
            # An overlapping capture can make an older managed copy obsolete.
            if capture.trigger is CheckpointTrigger.MANAGED and not self._managed_due(
                capture.created_at,
                source.source_digest,
            ):
                return None
            self._publish(stage, target)
            crashpoint('checkpoint-published-pre-event')
            self._record_publication(capture.checkpoint_id, digest, verification)
        return CheckpointResult(
            path=target,
            checkpoint_id=capture.checkpoint_id,
            created_at=manifest['created_at'],
            manifest_digest=digest,
            source_digest=source.source_digest,
            meta_included=source.meta is not None,
            project_count=len(source.projects),
            record_count=source.record_count,
            key_envelope_count=len(source.envelopes),
            empty=not source.restorable,
        )

    def _create(
        self, target: Path, source: inspection._SourceState, capture: Capture
    ) -> CheckpointResult | None:
        target_parent = target.parent
        _refuse_existing_entry(target)
        if capture.expires_at is not None:
            require_aware(capture.expires_at, field="checkpoint expires_at")
        source_verified = False
        resolved_id = capture.checkpoint_id
        try:
            databases = tuple(
                item.source_path for item in (source.meta, *source.projects) if item is not None
            )
            files = (
                *source.envelopes,
                *((source.identity,) if source.identity is not None else ()),
            )
            self._require_copy_capacity(target_parent, databases, files)
            area = WorkArea.for_publication(self.home, target)
            with area.allocate(
                'checkpoint', reason='unpublished checkpoint creation files'
            ) as work:
                stage = work.payload
                source_verified = True
                return self._seal_and_publish(stage, target, source, capture)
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
        """Create and verify an immutable checkpoint at an unused destination."""
        if self.master_key is None:
            raise CheckpointError(
                'initialized key custody is required to create a checkpoint; run `daecore setup` first'
            )
        with domain_authority_scope(
            internal_operation_type=_CREATE_OPERATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            self.refresh_applicability()
            with self._source_snapshot() as source:
                destination = Path(target)
                destination.parent.mkdir(parents=True, exist_ok=True)
                capture = Capture(
                    self._now(), CheckpointTrigger.EXPLICIT, expires_at, source.source_digest
                )
                result = self._create(destination, source, capture)
                assert result is not None
                return result

    def artifact_census(
        self, *, seconds: float = _CLEANUP_SECONDS, max_entries: int | None = None
    ) -> checkpoint_inventory.CheckpointCensus:
        """One read-only inventory for operation owners and informational views."""
        return checkpoint_inventory.read_managed(
            self.managed_root,
            self.master_key,
            home=self.home if self._default_managed_root else None,
            seconds=seconds,
            max_entries=_MAX_CHECKPOINT_CENSUS if max_entries is None else max_entries,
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

    def _prune_managed(
        self, *, now: datetime, just_created: str | None = None
    ) -> tuple[WorkResult, ...]:
        """Release eligible artifacts; interrupted deletion stays retryable work."""
        # The update handoff can outlive its checkpoint. Preserve the ring until it releases.
        from daecore.daemon.update.artifacts import checkpoint_retention_blockers

        blockers = checkpoint_retention_blockers(self.home)
        if blockers:
            return blockers
        if self._breach_open():
            return (
                WorkResult(
                    self.managed_root,
                    'retained',
                    'an older checkpoint may be needed to clear a breach',
                ),
            )
        try:
            boundary = self._managed_boundary()
        except (OSError, CheckpointError) as exc:
            return (WorkResult(self.managed_root, 'failed', str(exc)),)
        census = self.artifact_census()
        retention = Retention(
            self.home,
            self.managed_root,
            self._managed_boundary,
            time.monotonic() + _CLEANUP_SECONDS,
        )
        return retention.release(census, boundary, now=now, just_created=just_created)

    def _newest_verified(self, now: datetime):
        """The newest recovery candidate the assurance ledger verified, or None."""
        inventory = checkpoint_inventory.recovery_candidates(self.managed_inventory(), now=now)
        if not inventory:
            return None
        store = open_meta_store(self.home, self.master_key, allow_provision=False, read_only=True)
        try:
            proof = store.assurance_ledger().checkpoint_status(
                {entry.checkpoint_id: entry.manifest_digest for entry in inventory}
            )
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

    def maybe_create_managed(self, *, idle: bool) -> CheckpointResult | None:
        """Capture changed state at the first idle opportunity after six hours."""
        with domain_authority_scope(
            internal_operation_type=_CREATE_OPERATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            applicable = self.refresh_applicability()
            if not applicable or not idle:
                return None
            if self._breach_open():
                return None
            with self._home_lease():
                now = self._now()
                newest = self._newest_verified(now)
                if not self._capture_due(newest, now):
                    return None
                token = source_change_token(inspection._source_files(self.home, self.master_key))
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
                capture = Capture(now, CheckpointTrigger.MANAGED, None, source.source_digest)
                target = self.managed_root / capture.checkpoint_id
                result = self._create(target, source, capture)
                if result is None:
                    return None
                with self._home_lease():
                    cleanup = self._prune_managed(now=now)
                report_cleanup(cleanup)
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
        from daecore.backup.checkpoint.contracts import validate_checkpoint_id
        from daecore.operations.context import require_operation_authority

        from .rollback import restore_pinned_store

        require_operation_authority(Authority.CANONICAL_STORE, Effect.REPLACE)
        checkpoint = self.managed_root / validate_checkpoint_id(checkpoint_id)
        with self._home_lease(), checkpoint_access(checkpoint):
            restore_pinned_store(self.home, checkpoint, self.master_key, manifest_digest)

    def _reuse_pre_mutation(self, target: Path, capture: Capture) -> CheckpointResult:
        manifest, digest = load_manifest(target)
        self._manifest_sealed()
        verification = _verify_checkpoint(
            target,
            master_key=self.master_key,
            scratch_root=None,
            expected_manifest_digest=digest,
        )
        capture.require_match(manifest)
        return CheckpointResult(
            path=target,
            checkpoint_id=capture.checkpoint_id,
            created_at=manifest['created_at'],
            manifest_digest=digest,
            source_digest=str(manifest["source_digest"]),
            meta_included=bool(manifest["canonical"]["meta"]["included"]),
            project_count=verification.project_count,
            record_count=verification.record_count,
            key_envelope_count=len(manifest["key_envelopes"]),
            empty=verification.empty,
        )

    def ensure_pre_mutation(
        self,
        *,
        trigger: CheckpointTrigger = CheckpointTrigger.PRE_MUTATION,
        expires_at: datetime | None = None,
        held_store: StoreRead | None = None,
    ) -> CheckpointResult | None:
        """Seal before mutation. A held store must still match its caller's inspected state."""
        from daecore.operations.context import checkpoint_preparation_scope

        with (
            checkpoint_preparation_scope(),
            domain_authority_scope(
                internal_operation_type=_CREATE_OPERATION,
                authority=Authority.CANONICAL_STORE,
                effect=Effect.MUTATE,
            ),
        ):
            self.refresh_applicability()
            with self._home_lease():
                now = self._now()
                source = inspection.inspect_source(
                    self.home, self.master_key, held_store=held_store
                )
                self.managed_root.mkdir(parents=True, exist_ok=True)
                capture = Capture(
                    now, trigger, expires_at, source.source_digest
                )
                target = self.managed_root / capture.checkpoint_id
                if file_probe.path_exists(target):
                    return self._reuse_pre_mutation(target, capture)
                result = self._create(target, source, capture)
                cleanup = self._prune_managed(
                    now=now, just_created=result.checkpoint_id if result else None
                )
                report_cleanup(cleanup)
                return result


__all__ = ["CanonicalCheckpointEngine"]
