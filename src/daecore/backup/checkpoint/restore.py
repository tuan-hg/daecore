"""Offline, rollback-protected restore for canonical-state checkpoints."""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore.backup import core as backup_core
from daecore.daemon.maintenance.records import MaintenancePhase
from daecore.file_hash import sha256_file
from daecore.operations.contract import Authority, Effect
from daecore.storage.database import is_database_interruption, open_encrypted_db
from daecore.storage.encrypted_snapshot import BackupRestoreError

from . import inspection
from .contracts import (
    CheckpointError,
    CheckpointRestoreResult,
    DamagedLiveStore,
    RestorePlan,
    digest_json,
)
from .restore_files import prepare_stage, publish_and_verify
from .restore_index import restore_index
from .restore_recovery import (
    clear_breach_after_trusted_restore,
    durable_bytes_sha256,
    keep_damaged_aside,
    roll_back,
)
from .verify import _verify_checkpoint, authenticate_manifest, checkpoint_access, load_manifest


def _canonical_state_exists(home: Path) -> bool:
    if file_probe.path_is_file(home / "meta.enc"):
        return True
    projects = home / "projects"
    if not file_probe.path_is_dir(projects):
        return False
    return any(
        file_probe.path_is_file(path) for path in file_probe.path_glob(projects, "*/store.enc")
    )


def _same_home_identity(home: Path, manifest: dict[str, Any]) -> None:
    declared = manifest["identity"]
    live = home / ".keystore" / "home-id.json"
    if not declared["included"]:
        raise CheckpointError(
            'checkpoint does not carry an installation identity and cannot '
            'be proved to belong to this installation'
        )
    if not file_probe.path_is_file(live):
        return
    try:
        payload = json.loads(live.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckpointError("current installation identity is unreadable") from exc
    if not isinstance(payload, dict) or payload.get("home_id") != declared["home_id"]:
        raise CheckpointError("checkpoint belongs to a different installation identity")


def _erasure_state(
    home: Path, master_key: bytes | None, *, generation_floor: int = 0
) -> tuple[int, int]:
    from daecore.memory.canonical.erasure_ledger import (
        ErasureAuthority,
        erasure_ledger_path,
    )

    if master_key is None:
        if generation_floor or file_probe.path_exists(erasure_ledger_path(home)):
            raise CheckpointError('the live erasure ledger exists but its key is unavailable')
        return 0, 0
    try:
        with ErasureAuthority.open(
            home,
            master_key=master_key,
            create=False,
            read_only=True,
        ) as authority:
            generation = authority.generation()
            if generation < generation_floor:
                raise CheckpointError(
                    'the live erasure authority is older than the canonical generation floor'
                )
            return generation, authority.marker_count()
    except Exception as exc:
        raise CheckpointError(f'the live erasure authority cannot be proved: {exc}') from exc


def _provider_record_digest(home: Path) -> str | None:
    from daecore.security.key_material._records import (
        provider_record_path,
        read_provider_record,
    )

    record = read_provider_record(home)
    if record is None:
        return None
    path = provider_record_path(home)
    try:
        return sha256_file(path)
    except OSError as exc:
        raise CheckpointError('live provider record is unreadable') from exc


def _verified_or_damaged(
    home: Path, path: Path, inspect, *args
) -> tuple[Any, DamagedLiveStore | None]:
    """Only disclose readable damage. Unreadable bytes cannot be kept aside."""
    try:
        return inspect(*args), None
    except Exception as exc:  # noqa: BLE001 - every content failure is shown before approval
        if isinstance(exc, MemoryError) or is_database_interruption(exc):
            # Contention, cancellation or exhausted memory says nothing about the content.
            raise
        reason = exception_text.reason(exc)
        try:
            durable_bytes_sha256(path)
        except OSError as read_exc:
            raise CheckpointError(
                f'live canonical state could not be verified: {reason}'
            ) from read_exc
        return None, DamagedLiveStore(path.relative_to(home).as_posix(), reason)


def _disclosed_floor(path: Path, project_id: str, master_key: bytes) -> int | None:
    """Even a damaged store may disclose an erasure floor that exposes a stale ledger."""
    from daecore.security.key_material import derive_project_key

    try:
        conn = open_encrypted_db(
            path, derive_project_key(master_key, project_id), mode='recovery-ro'
        )
        try:
            row = conn.execute(
                "SELECT value FROM daecore_meta WHERE key='erasure_generation_floor'"
            ).fetchone()
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - a floor that cannot be read is unknown
        if isinstance(exc, MemoryError) or is_database_interruption(exc):
            raise
        return None
    if row is None:
        return 0
    try:
        floor = int(row[0])
    except (TypeError, ValueError):
        return None
    return floor if floor >= 0 else None


def _live_projects(files, home, master_key, damaged):
    # An unreadable floor cannot remove the other stores' erasure requirements.
    projects: list[dict[str, Any]] = []
    floor = 0
    for project_id, path in files.projects:
        project, damage = _verified_or_damaged(
            home,
            path,
            inspection.inspect_project,
            path,
            project_id,
            master_key,
        )
        if damage is None:
            projects.append(
                {
                    'id': project_id,
                    'schema_version': project.schema_version,
                    'change_sha256': project.change_sha256,
                }
            )
            floor = max(floor, project.erasure_generation_floor)
        else:
            disclosed = _disclosed_floor(path, project_id, master_key)
            damage = replace(damage, erasure_floor_unknown=disclosed is None)
            # Whether the floor still reads decides what approval promises about erasure.
            projects.append(
                {
                    'id': project_id,
                    'damaged': True,
                    'erasure_floor_unknown': damage.erasure_floor_unknown,
                }
            )
            damaged.append(damage)
            floor = max(floor, disclosed or 0)
    return projects, floor


def _live_preimage(
    home: Path,
    master_key: bytes | None,
) -> tuple[str, int, int, tuple[DamagedLiveStore, ...]]:
    try:
        # Custody, key and trusted-file refusals stay refusals.
        files = inspection._source_files(home, master_key)
        damaged: list[DamagedLiveStore] = []
        meta_state = None
        if files.meta is not None:
            meta, damage = _verified_or_damaged(
                home, files.meta, inspection.inspect_meta, files.meta, master_key
            )
            # A damaged store is bound by path; a recovered or newly damaged one still changes the plan.
            meta_state = meta.change_sha256 if damage is None else 'damaged'
            if damage is not None:
                damaged.append(damage)
        projects, floor = _live_projects(files, home, master_key, damaged)
        generation, marker_count = _erasure_state(home, master_key, generation_floor=floor)
        return (
            digest_json(
                {
                    'canonical_and_custody': {
                        'meta': meta_state,
                        'projects': projects,
                        'key_envelopes': [
                            {'name': item.name, 'sha256': item.sha256} for item in files.envelopes
                        ],
                        'identity': None if files.identity is None else files.identity.sha256,
                    },
                    'provider_record': _provider_record_digest(home),
                    'erasure_generation': generation,
                    'erasure_marker_count': marker_count,
                }
            ),
            generation,
            marker_count,
            tuple(damaged),
        )
    except CheckpointError:
        raise
    except Exception as exc:
        # Custody, erasure-authority and provider proof may fail at any boundary.
        # Never turn that into an approvable plan.
        raise CheckpointError(f'live canonical state could not be verified: {exc}') from exc


def _checkpoint_master(
    checkpoint: Path,
    manifest: dict[str, Any],
    current_master: bytes | None,
) -> bytes | None:
    if current_master is not None:
        authenticate_manifest(manifest, current_master)
        return current_master

    identity = manifest['identity']
    if not identity['included']:
        raise CheckpointError(
            'checkpoint has no installation identity that can resolve its recovery key'
        )
    from daecore.security.key_material import recovery_master_candidates

    envelopes = tuple(checkpoint / str(item['path']) for item in manifest['key_envelopes'])
    accepted: list[bytes] = []
    for candidate in recovery_master_candidates(
        home_id=str(identity['home_id']),
        sealed_files=envelopes,
    ):
        try:
            authenticate_manifest(manifest, candidate.key)
        except CheckpointError:
            continue
        accepted.append(candidate.key)
    unique = set(accepted)
    if len(unique) != 1:
        raise CheckpointError(
            'checkpoint recovery key could not be proved uniquely against '
            'its authenticated manifest and canonical state'
        )
    return unique.pop()


def plan_restore(
    checkpoint: Path | str,
    *,
    home: Path | str,
    master_key: bytes | None,
) -> RestorePlan:
    """Resolve and prove the exact replacement before operator approval."""
    with checkpoint_access(checkpoint):
        root = Path(home)
        source = Path(checkpoint)
        manifest, manifest_digest = load_manifest(source)
        _same_home_identity(root, manifest)
        resolved_master = _checkpoint_master(source, manifest, master_key)
        verification = _verify_checkpoint(
            source,
            master_key=resolved_master,
            scratch_root=None,
            expected_manifest_digest=manifest_digest,
        )
        preimage, generation, marker_count, damaged = _live_preimage(root, master_key)
        identity = manifest['identity']
        return RestorePlan(
            path=source,
            checkpoint_id=str(manifest['checkpoint_id']),
            created_at=str(manifest['created_at']),
            manifest_digest=manifest_digest,
            destination_home=root,
            destination_home_id=(str(identity['home_id']) if identity['included'] else None),
            live_preimage_digest=preimage,
            erasure_generation=generation,
            erasure_marker_count=marker_count,
            meta_included=bool(manifest['canonical']['meta']['included']),
            project_count=verification.project_count,
            record_count=verification.record_count,
            key_envelope_count=len(manifest['key_envelopes']),
            custody_binding_required=(master_key is None and resolved_master is not None),
            master_key=resolved_master,
            damaged_live_stores=damaged,
        )


def _revalidate_plan(plan: RestorePlan) -> dict[str, Any]:
    manifest, digest = load_manifest(plan.path)
    if digest != plan.manifest_digest:
        raise CheckpointError('checkpoint changed after the restore plan was approved')
    _verify_checkpoint(
        plan.path,
        master_key=plan.master_key,
        scratch_root=None,
        expected_manifest_digest=plan.manifest_digest,
    )
    _same_home_identity(plan.destination_home, manifest)
    preimage, generation, marker_count, _damaged = _live_preimage(
        plan.destination_home,
        plan.master_key,
    )
    if (preimage, generation, marker_count) != (
        plan.live_preimage_digest,
        plan.erasure_generation,
        plan.erasure_marker_count,
    ):
        raise CheckpointError('the live installation changed after the restore plan was approved')
    return manifest


def _cutover(fence, plan: RestorePlan) -> None:
    from daecore.daemon.maintenance.completion import settle_retained_imports
    from daecore.operation_files.results import WorkError

    home = plan.destination_home
    fence.mark_cutover()
    try:
        settle_retained_imports(home)
    except (OSError, WorkError) as exc:
        raise CheckpointError(
            f'the previous import still needs its completion proof: {exc}'
        ) from exc
    fence.operation_context.require(
        Authority.CANONICAL_STORE,
        Effect.REPLACE,
    )
    fence.operation_context.require(Authority.KEY_MATERIAL, Effect.MUTATE)
    _erasure_state(home, plan.master_key, generation_floor=plan.erasure_generation)


@dataclass(frozen=True)
class _RestoreTransaction:
    config: Any
    plan: RestorePlan
    fence: Any
    journal_id: str

    def replace(self, manifest, rollback_work, stage):
        plan, config = self.plan, self.config
        fence, journal_id = self.fence, self.journal_id
        home = plan.destination_home
        rollback_dir = rollback_work.payload
        kept_aside = None
        try:
            backup_core.snapshot_restore_targets(config, rollback_dir, journal_id=journal_id)
            rollback_work.retain(
                'resumable', reason='maintenance journal may require rollback', reference=journal_id
            )
            prepare_stage(plan, stage, manifest)
            _cutover(fence, plan)
            record_count = publish_and_verify(config, plan, stage, manifest)
            chunks, refused = restore_index(config, plan, journal_id, record_count)
            # Only clear the breach gate after all checks. A rollback would not restore it.
            fence.operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
            kept_aside = keep_damaged_aside(
                home, rollback_dir, plan.damaged_live_stores, journal_id
            )
            clear_breach_after_trusted_restore(home, plan.master_key)
            return record_count - refused, chunks, refused, kept_aside
        except BaseException as exc:
            roll_back(fence, config, rollback_dir, journal_id, exc)
            if kept_aside is not None:
                # The rollback put the damaged store itself back.
                shutil.rmtree(kept_aside, ignore_errors=True)
            if not isinstance(exc, Exception):
                raise
            if isinstance(exc, CheckpointError):
                raise
            raise CheckpointError(f"checkpoint restore failed and rolled back: {exc}") from exc


def _restore_checkpoint_owned(
    config: Any,
    plan: RestorePlan,
    *,
    journal_id: str,
    fence: Any,
) -> CheckpointRestoreResult:
    with checkpoint_access(plan.path):
        from daecore.memory.publication import exclusive_publication
        from daecore.operation_files.work_area import WorkArea
        from daecore.storage.database import ensure_active_store_fs, read_virtualization_ack

        home = plan.destination_home
        manifest = _revalidate_plan(plan)
        replaced_existing = _canonical_state_exists(home)
        ensure_active_store_fs(home, ack_present=read_virtualization_ack() is not None)

        with (
            exclusive_publication(),
            backup_core.RESTORE_ROLLBACK_FAMILY.allocate(home, journal_id) as rollback_work,
            WorkArea(home).allocate(
                'restore-stage', work_id=journal_id, reason='restore stage is no longer in use'
            ) as stage_work,
            backup_core._store_access_for(config, operation="memory restore"),
        ):
            transaction = _RestoreTransaction(config, plan, fence, journal_id)
            record_count, index_chunk_count, erasure_refused_count, kept_aside = (
                transaction.replace(
                    manifest,
                    rollback_work,
                    stage_work.payload,
                )
            )

        return CheckpointRestoreResult(
            path=plan.path,
            checkpoint_id=str(manifest["checkpoint_id"]),
            manifest_digest=plan.manifest_digest,
            meta_restored=bool(manifest["canonical"]["meta"]["included"]),
            project_count=len(manifest["canonical"]["projects"]),
            record_count=record_count,
            key_envelope_count=len(manifest["key_envelopes"]),
            replaced_existing=replaced_existing,
            index_rebuilt=index_chunk_count is not None,
            index_chunk_count=index_chunk_count or 0,
            erasure_refused_count=erasure_refused_count,
            kept_aside=kept_aside,
        )


def _reopen_after_failure(fence, operation_type, journal_id, exc):
    if fence.manifest.phase in {
        MaintenancePhase.FENCED,
        MaintenancePhase.ROLLBACK,
    } and not isinstance(exc, backup_core._RestoreRecoveryRequired):
        evidence = {
            "schema_version": 1,
            "operation_type": operation_type,
            "journal_id": journal_id,
            "outcome": (
                "preflight-refused"
                if fence.manifest.phase is MaintenancePhase.FENCED
                else "rolled-back"
            ),
            "error_type": exception_text.type_name(exc),
        }
        reopen = (
            fence.verify_current_and_reopen
            if fence.manifest.phase is MaintenancePhase.FENCED
            else fence.verify_frozen_and_reopen
        )
        reopen(
            evidence=evidence,
        )


def _require_destination(config, home, plan):
    from daecore.assurance.access import resolve_assurance_home

    root = Path(home)
    configured_home = resolve_assurance_home(config_override=config)
    if root.resolve(strict=False) != configured_home.resolve(strict=False):
        raise CheckpointError("checkpoint restore home differs from configuration")
    if root.resolve(strict=False) != plan.destination_home.resolve(strict=False):
        raise CheckpointError('restore plan targets a different Daecore home')


def restore_checkpoint(
    config: Any,
    plan: RestorePlan,
    *,
    home: Path | str,
) -> CheckpointRestoreResult:
    """Restore one checkpoint through the installation's offline fence."""
    from daecore.daemon.fence import (
        MaintenanceFenceError,
        enter_offline_maintenance,
    )
    from daecore.operations.errors import OperationAuthorityError, OperationRefusedError
    from daecore.operations.runtime import domain_operation_scope

    _require_destination(config, home, plan)
    operation_type = "daecore.cli.store.restore"
    journal_id = uuid.uuid4().hex
    try:
        with domain_operation_scope(operation_type) as operation:
            fence = enter_offline_maintenance(
                config,
                operation_context=operation,
                operation_journal_kind="store-restore-v1",
                operation_journal_id=journal_id,
            )
            with fence:
                try:
                    result = _restore_checkpoint_owned(
                        config,
                        plan,
                        journal_id=journal_id,
                        fence=fence,
                    )
                except BaseException as exc:
                    _reopen_after_failure(fence, operation_type, journal_id, exc)
                    raise
                fence.verify_current_and_reopen(
                    evidence={
                        "schema_version": 1,
                        "operation_type": operation_type,
                        "journal_id": journal_id,
                        "outcome": "restored",
                        "checkpoint_id": result.checkpoint_id,
                        "manifest_digest": result.manifest_digest,
                        "project_count": result.project_count,
                        "record_count": result.record_count,
                    },
                )
                return result
    except (MaintenanceFenceError, OperationAuthorityError, OperationRefusedError) as exc:
        raise CheckpointError(str(exc)) from exc
    except BackupRestoreError as exc:
        raise CheckpointError(str(exc)) from exc


__all__ = ["plan_restore", "restore_checkpoint"]
