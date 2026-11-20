"""Authenticate an export file, stage its records and publish an approved import."""
from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import disk_capacity, file_probe, term
from daecore.file_read import open_checked_regular
from daecore.operation_files import WorkError
from daecore.transfer.capacity import check_import_space
from daecore.transfer.completion import (
    check_result_binding,
    finish_job,
    publication_completion,
    result_path,
)
from daecore.transfer.contracts import (
    PUBLICATION_COUNT_KEYS,
    ImportOutcome,
    Progress,
    TransferRecoveryRequired,
    TransferRefusal,
    silent_progress,
)
from daecore.transfer.export_file import CodeEntryError, ExportFileReader, parse_code
from daecore.transfer.export_payload import ExportManifest
from daecore.transfer.import_job import ImportJob, import_owner
from daecore.transfer.members import REPAIR_DOCTOR
from daecore.transfer.publication import (
    SourceClockSkewRefusal,
    plan_publication,
)
from daecore.transfer.publish import publish_import

if TYPE_CHECKING:
    from daecore.workspace.project_links import ProjectOffer


@dataclass(frozen=True)
class ImportPreview:
    manifest: ExportManifest
    new_records: int
    already_here: int
    skipped_records: int
    withheld_records: int
    removed_links: int
    space: tuple[disk_capacity.VolumeCapacity, ...] = ()
    project_offers: tuple[ProjectOffer, ...] = ()


def _unlock(reader, enter_code, report):
    reason = None
    for attempt in range(1, 4):
        entry = enter_code(attempt, reason)
        if entry is None:
            raise TransferRefusal('declined', 'Opening the export file was cancelled')
        try:
            report('Checking the export file', None)
            reader.unlock(parse_code(entry))
            return
        except CodeEntryError as exc:
            reason = str(exc)
        except TransferRefusal as exc:
            if exc.code != 'export_code_wrong':
                raise
            reason = exc.reason
    raise TransferRefusal('export_code_wrong', 'The export file could not be opened in three attempts')


def _link_replay(config, job, master, plan, pairs):
    from contextlib import closing

    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope, yield_operation_admission
    from daecore.security.key_material import derive_memory_key
    from daecore.workspace.config_transaction import (
        config_transaction_path,
        configuration_writer_locks,
    )
    from daecore.workspace.registry import load_registry

    with yield_operation_admission(), operation_scope(INTERNAL_OPERATION_TYPES['import-project-links'],
                                                     initiator=Initiator.INTERNAL), configuration_writer_locks():
        if file_probe.path_exists(config_transaction_path()):
            raise TransferRefusal('destination_not_ready', 'finish the pending project change before adding links',
                                  repair=REPAIR_DOCTOR)
        try:
            existing = MemoryStore(config, create=False, encryption_key=derive_memory_key(master))
        except StoreNotProvisionedError:
            return False
        with closing(existing) as store:
            return store.link_replayed_projects(load_registry(), job.manifest, job.manifest_digest,
                                                plan.projects.observation, pairs)


def _publish_staged(config, home, job, master, space, approve, approve_link, progress, terminal):
    from daecore.testing.crashpoints import crashpoint
    from daecore.time_utils import utc_now

    report = progress or silent_progress
    manifest = job.manifest
    common = dict(path=result_path(home, manifest.export_id), export_id=manifest.export_id,
                  exporting_device=manifest.device_label, offered_counts=manifest.counts,
                  manifest_digest=job.manifest_digest, verified=True, file_disposition='kept')
    sealed = job.verified_publication()
    if sealed is not None:
        result = sealed.result
    else:
        while True:
            report('Comparing with this device’s memories', None)
            plan = plan_publication(config, home=home, state=job, master_key=master, at=utc_now())
            decisions = plan.decisions
            adjustments = decisions.adjustments()
            if decisions.already_applied:
                # The canonical binding is restored with the store. A result file alone
                # cannot suppress a new publication after restoring an earlier checkpoint.
                if check_result_binding(home, manifest.export_id, job.manifest_digest) is None:
                    raise TransferRefusal('completion_missing', 'the result of the previous import is missing',
                                          repair=REPAIR_DOCTOR)
            preview_space = space
            if plan.projects and plan.projects.citation_bytes:
                report('Checking free space', None)
                preview_space = check_import_space(config, home, manifest, master, citation_bytes=plan.projects.citation_bytes,
                                                   staged=True)
            preview = ImportPreview(manifest=manifest, new_records=len(plan.accepted), withheld_records=len(plan.refused),
                                    space=preview_space, project_offers=plan.project_offers, **adjustments)
            if (not decisions.already_applied or plan.project_offers) and not approve(preview):
                raise TransferRefusal('declined', 'Adding memories was cancelled')
            pairs = tuple((o.original_id, o.targets[0].workspace_id) for o in plan.project_offers
                          if len(o.targets) == 1 and approve_link is not None and approve_link(o))
            if decisions.already_applied:
                if pairs:
                    report('Linking projects', None)
                    if not _link_replay(config, job, master, plan, pairs):
                        continue
                return ImportOutcome(True, 'Project links updated' if pairs else 'Nothing new to add',
                                     **common, counts=dict.fromkeys(PUBLICATION_COUNT_KEYS, 0),
                                     erasure_withheld=len(plan.refused), **adjustments), None
            crashpoint('import-validated-pre-publish')
            try:
                result = publish_import(config, state=job, master_key=master,
                                        approved_digest=plan.approval_digest(pairs), pairs=pairs, progress=progress)
                break
            except TransferRefusal as exc:
                if exc.code != 'preview_changed':
                    raise
    report('Saving the import result', None)
    group, proof = terminal.enter_context(publication_completion(home, job))
    finish_job(home, job, proof)
    return ImportOutcome(True, 'Saved memories added', **common, counts=result['publication_identity']['counts'],
                         index_chunk_count=result['index_chunk_count'], erasure_withheld=result['erasure_withheld'],
                         already_here=result['already_here'], skipped_records=result['skipped_records'],
                         removed_links=result['removed_links']), group


def import_memories(config: Any, *, file: Path, enter_code: Callable[[int, str | None], str | None],
                    approve: Callable[[ImportPreview], bool], approve_link: Callable[[ProjectOffer], bool] | None = None,
                    progress: Progress | None = None,
                    offer_delete: Callable[[ImportOutcome, Path], bool] | None = None,
                    show_time: Callable[[datetime], str] | None = None) -> ImportOutcome:
    from daecore._exclusive_lock import lock_fault
    from daecore.config import authority_config_path
    from daecore.daemon.automatic_recovery import (
        AutomaticRecoveryState,
        attempt_automatic_maintenance_recovery,
    )
    from daecore.daemon.maintenance.completion import (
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
    from daecore.time_utils import calendar

    home = resolve_memory_store_location(config).home
    file = Path(file).absolute()
    report = progress or silent_progress
    try:
        report('Opening the export file', None)
        with import_owner(home) as area, ExitStack() as terminal:
            recovery = attempt_automatic_maintenance_recovery()
            if recovery.state is AutomaticRecoveryState.BLOCKED:
                raise TransferRefusal('recovery_required', recovery.reason or 'the previous import needs recovery',
                                      repair=REPAIR_DOCTOR)
            with ExitStack() as staging:
                with open_checked_regular(file) as fd, os.fdopen(fd, 'rb', closefd=False) as stream:
                    original = os.fstat(fd)

                    def staged_bytes(done):
                        report('Reading and checking memories', (done, original.st_size))
                        if done == original.st_size:
                            report('Checking memory history', None)

                    reader = ExportFileReader(stream, on_bytes=staged_bytes if progress else None)
                    ensure_active_store_fs(home, ack_present=read_virtualization_ack(daecore_home=home) is not None)
                    if not file_probe.path_is_file(authority_config_path()):
                        raise TransferRefusal('destination_not_ready', 'set up Daecore on this device before adding memories',
                                              repair='daecore setup')
                    _unlock(reader, enter_code, report)
                    master = bytes(bootstrap_master(config=config, home=home).key)
                    space = ()

                    def check_space(manifest):
                        nonlocal space
                        report('Checking free space', None)
                        space = check_import_space(config, home, manifest, master)
                        staged_bytes(reader.checked_bytes)

                    staged_bytes(reader.checked_bytes)
                    job = staging.enter_context(ImportJob.stage(
                        area, derive_transfer_key(master), reader, check_space=check_space,
                    ))
                outcome, group = _publish_staged(config, home, job, master, space, approve, approve_link, progress, terminal)
                report('Finishing the import', None)
            if group is not None:
                crashpoint('import-released-pre-cleanup')
                cleanup = tuple(str(item.path) for item in release_completed_work(home, group)
                                if item.status not in {'absent', 'removed'})
                terminal.close()
                if group.cleanup is not None and group.cleanup.status not in {'absent', 'removed'}:
                    cleanup = tuple(dict.fromkeys((*cleanup, str(group.path))))
                outcome = replace(outcome, cleanup_incomplete=cleanup)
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

    # File disposal is optional and follows completion, outside both the job and its lock.
    if offer_delete is None:
        return outcome
    try:
        if not offer_delete(outcome, file):
            return outcome
    except (EOFError, KeyboardInterrupt, OSError):
        return outcome
    try:
        if reader.file_sha256 is None:
            raise RuntimeError('completed import has no authenticated file digest')
        report('Checking the file before deletion', None)
        removed = area.withdraw_if_unchanged(
            file, original, sha256=reader.file_sha256,
            on_bytes=(lambda done, total: report('Checking the file before deletion', (done, total))) if progress else None,
        )
    except (OSError, WorkError, RuntimeError) as exc:
        return replace(outcome, file_disposition='unavailable', file_detail=str(exc))
    return replace(outcome, file_disposition='deleted' if removed else 'changed')
