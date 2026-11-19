"""Authenticate an export file, stage its records and publish an approved import."""
from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from daecore import disk_capacity, term
from daecore.file_read import open_checked_regular
from daecore.operation_files import WorkError
from daecore.transfer.completion import finish_job, publication_completion, result_path
from daecore.transfer.contracts import ImportOutcome, TransferRecoveryRequired, TransferRefusal
from daecore.transfer.export_file import CodeEntryError, ExportFileReader, parse_code
from daecore.transfer.export_payload import ExportManifest
from daecore.transfer.import_job import ImportJob, has_retained_job, import_owner
from daecore.transfer.members import REPAIR_DOCTOR
from daecore.transfer.publication import (
    SourceClockSkewRefusal,
    plan_publication,
    validate_publication_source,
)
from daecore.transfer.publish import (
    destination_admission,
    publish_import,
)
from daecore.transfer.recovery import import_storage_requirements


@dataclass(frozen=True)
class ImportPreview:
    manifest: ExportManifest
    withheld_records: int


def _unlock(reader, enter_code):
    reason = None
    for attempt in range(1, 4):
        entry = enter_code(attempt, reason)
        if entry is None:
            raise TransferRefusal('declined', 'Opening the export file was cancelled')
        try:
            reader.unlock(parse_code(entry))
            return
        except CodeEntryError as exc:
            reason = str(exc)
        except TransferRefusal as exc:
            if exc.code != 'export_code_wrong':
                raise
            reason = exc.reason
    raise TransferRefusal('export_code_wrong', 'The export file could not be opened in three attempts')


def _check_space(config, home, total_bytes) -> None:
    from daecore.artifact_cleanup import prepare_capacity

    def inspect():
        try:
            requirements = import_storage_requirements(config, home, total_bytes)
        except OSError as exc:
            raise TransferRefusal(
                'destination_not_ready',
                f'this device’s rollback storage cannot be measured ({term.error_kind(exc)})',
                repair=REPAIR_DOCTOR,
            ) from exc
        return disk_capacity.assess_capacity(requirements)

    result = prepare_capacity(home, inspect=inspect, fits=lambda plan: plan.sufficient,
                              index_path=Path(config.index_path))
    capacity = result.after.shortfall
    if capacity is not None:
        raise TransferRefusal(
            'insufficient_space',
            f'{term.format_bytes(capacity.required_bytes)} is needed on the volume containing {capacity.path} and '
            f'{term.format_bytes(capacity.free_bytes)} is free',
        )
    if not result.allowed:
        error = result.after.error
        raise TransferRefusal(
            'destination_not_ready',
            (f'free space on this device cannot be measured at {error.path} ({term.error_kind(error.cause)})'
             if error is not None else 'the space needed to add these memories on this device could not be determined'),
            repair=REPAIR_DOCTOR,
        ) from (error.cause if error is not None else None)


def import_memories(config: Any, *, file: Path, enter_code: Callable[[int, str | None], str | None],
                    approve: Callable[[ImportPreview], bool], progress: Callable[[str, str], None] | None = None,
                    show_time: Callable[[datetime], str] | None = None) -> ImportOutcome:
    from daecore._exclusive_lock import lock_fault
    from daecore.daemon.automatic_recovery import attempt_automatic_maintenance_recovery
    from daecore.daemon.maintenance.completion import (
        collect_completed_operation_work,
        release_completed_work,
    )
    from daecore.memory.canonical.access_lock import shown_message
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.security.key_material import (
        KeyMaterialUnavailableError,
        bootstrap_master,
        derive_transfer_key,
    )
    from daecore.storage.database import (
        DB_DATABASE_ERRORS,
        EncryptedDbUnavailable,
        StoreFsUnsafeError,
        ensure_active_store_fs,
        read_virtualization_ack,
    )
    from daecore.testing.crashpoints import crashpoint
    from daecore.time_utils import calendar, utc_now

    home = resolve_memory_store_location(config).home
    try:
        with import_owner(home) as area, ExitStack() as terminal:
            attempt_automatic_maintenance_recovery()
            with ExitStack() as staging:
                with open_checked_regular(file) as fd, os.fdopen(fd, 'rb', closefd=False) as stream:
                    reader = ExportFileReader(stream)
                    ensure_active_store_fs(home, ack_present=read_virtualization_ack(daecore_home=home) is not None)
                    master = None
                    try:
                        _, master = destination_admission(config, master)
                    except TransferRefusal:
                        # Reopening a verified job completes an earlier publication. Its export id
                        # is encrypted, so only the authenticated file can establish that exception.
                        if not has_retained_job(area):
                            collect_completed_operation_work(home)
                            raise
                    _unlock(reader, enter_code)
                    if master is None:
                        master = bytes(bootstrap_master(config=config, home=home).key)
                    job = staging.enter_context(ImportJob.stage(
                        area, derive_transfer_key(master), reader, check_space=lambda size: _check_space(config, home, size),
                    ))
                sealed = job.verified_publication()
                if sealed is None:
                    floor, _ = destination_admission(config, master)
                    plan = plan_publication(config, home=home, state=job, master_key=master,
                                            source=validate_publication_source(job), at=utc_now(), floor=floor)
                    if not approve(ImportPreview(job.manifest, len(plan.refused))):
                        raise TransferRefusal('declined', 'Adding memories was cancelled')
                    crashpoint('import-validated-pre-publish')
                    result = publish_import(config, state=job, master_key=master, progress=progress)
                else:
                    result = sealed.result
                group, proof = terminal.enter_context(publication_completion(home, job))
                disposition = finish_job(home, job, proof)
            crashpoint('import-released-pre-cleanup')
            cleanup = tuple(str(item.path) for item in release_completed_work(home, group)
                            if item.status not in {'absent', 'removed'})
            terminal.close()
            if group.cleanup is not None and group.cleanup.status not in {'absent', 'removed'}:
                cleanup = tuple(dict.fromkeys((*cleanup, str(group.path))))
            if disposition == 'rolled_back':
                raise TransferRefusal('publication_rolled_back', 'The previous import was rolled back. Open the file again.')
            return ImportOutcome(True, 'Saved memories added', path=result_path(home, job.manifest.export_id),
                                 export_id=job.manifest.export_id, exporting_device=job.manifest.device_label,
                                 offered_counts=job.manifest.counts,
                                 manifest_digest=job.manifest_digest, counts=result['publication_identity']['counts'],
                                 verified=True, index_chunk_count=result['index_chunk_count'],
                                 erasure_withheld=result['erasure_withheld'], cleanup_incomplete=cleanup)
    except TransferRefusal as exc:
        if lock_fault(exc) is not None:
            raise
        show = show_time if show_time is not None else calendar().show
        reason = exc.describe(show) if isinstance(exc, SourceClockSkewRefusal) else shown_message(exc, show)
        return ImportOutcome(False, reason, refusal_code=exc.code, recovery_command=exc.repair)
    except KeyMaterialUnavailableError as exc:
        return ImportOutcome(False, str(exc), refusal_code='key_material_unavailable', recovery_command=REPAIR_DOCTOR)
    except TransferRecoveryRequired as exc:
        return ImportOutcome(False, str(exc), refusal_code='recovery_required', recovery_command=REPAIR_DOCTOR)
    except (EncryptedDbUnavailable, *DB_DATABASE_ERRORS) as exc:
        return ImportOutcome(False, f'The encrypted import job could not be opened ({term.error_kind(exc)})',
                             refusal_code='import_job_unavailable', recovery_command=REPAIR_DOCTOR)
    except (OSError, WorkError, StoreFsUnsafeError) as exc:
        if lock_fault(exc) is not None:
            raise
        return ImportOutcome(False, str(exc), refusal_code='import_failed', recovery_command=REPAIR_DOCTOR)
