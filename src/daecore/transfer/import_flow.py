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
from daecore.operation_files.publication import withdraw_if_unchanged
from daecore.operation_files.results import WorkError
from daecore.transfer.capacity import check_import_space
from daecore.transfer.completion import (
    finish_job,
    publication_completion,
    release_import_work,
    result_path,
    save_report,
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


@dataclass
class _Attempt:
    config: Any
    home: Path
    file: Path
    enter_code: Callable
    approve: Callable
    approve_link: Callable | None
    progress: Progress | None
    offer_delete: Callable | None
    application: str = 'not_applied'

    @property
    def report(self):
        return self.progress or silent_progress

    def stage(self, area, staging):
        from daecore.config import authority_config_path
        from daecore.security.key_material import bootstrap_master, derive_transfer_key
        from daecore.storage.database import ensure_active_store_fs, read_virtualization_ack

        file, home, config = self.file, self.home, self.config
        enter_code, report, progress = self.enter_code, self.report, self.progress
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
        return job, master, space, original, reader.file_sha256

    def run(self):
        from daecore.daemon.automatic_recovery import (
            AutomaticRecoveryState,
            attempt_automatic_maintenance_recovery,
        )

        self.report('Opening the export file', None)
        with import_owner(self.home) as area, ExitStack() as terminal:
            recovery = attempt_automatic_maintenance_recovery()
            if recovery.state is AutomaticRecoveryState.BLOCKED:
                self.application = 'unknown'
                raise TransferRefusal('recovery_required', recovery.reason or 'Inspect pending maintenance.',
                                      repair='daecore status -v')
            with ExitStack() as staging:
                job, master, space, original, digest = self.stage(area, staging)
                session = _Publication(self, job, master, space)
                outcome, group = session.finish(terminal)
                self.report('Finishing the import', None)
            if group is not None:
                outcome = _cleanup(self.home, group, terminal, outcome)
        if not outcome.verified or outcome.cleanup_incomplete:
            return outcome
        return _dispose(self, (original, digest), outcome)

    def failure(self, reason, code, repair=None):
        if code == 'reopen_failed':
            self.application = 'applied'
        if self.application in {'applied', 'already_applied'}:
            return ImportOutcome(False, reason, refusal_code=code, application=self.application,
                                 report='blocked', file_disposition='kept', recovery_command=repair)
        return ImportOutcome(False, reason, refusal_code=code, recovery_command=repair, application=self.application)


@dataclass
class _Publication:
    attempt: _Attempt
    job: ImportJob
    master: bytes
    space: tuple

    def outcome(self, detail, **fields):
        manifest = self.job.manifest
        return ImportOutcome(True, detail, path=result_path(self.attempt.home, manifest.export_id),
                             export_id=manifest.export_id, exporting_device=manifest.device_label,
                             offered_counts=manifest.counts, manifest_digest=self.job.manifest_digest,
                             application=self.attempt.application, file_disposition='kept', **fields)

    def preview(self, plan):
        attempt = self.attempt
        space = self.space
        if plan.projects and plan.projects.citation_bytes:
            attempt.report('Checking free space', None)
            space = check_import_space(attempt.config, attempt.home, self.job.manifest, self.master,
                                       citation_bytes=plan.projects.citation_bytes, staged=True)
        return ImportPreview(manifest=self.job.manifest, new_records=len(plan.accepted), withheld_records=len(plan.refused),
                             space=space, project_offers=plan.project_offers, **plan.decisions.adjustments())

    def approved_pairs(self, plan):
        if not self.attempt.approve(self.preview(plan)):
            raise TransferRefusal('declined', 'Adding memories was cancelled')
        link = self.attempt.approve_link
        return tuple((o.original_id, o.targets[0].workspace_id) for o in plan.project_offers
                     if len(o.targets) == 1 and link is not None and link(o))

    def link_replay(self, plan, pairs):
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

        config, job, master = self.attempt.config, self.job, self.master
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

    def replay(self, plan):
        from daecore.memory.store import ImportHistory
        from daecore.transfer.history import load_result

        attempt = self.attempt
        attempt.application = 'already_applied'
        history = load_result(ImportHistory(attempt.config, self.master), self.job)
        counts = dict.fromkeys(PUBLICATION_COUNT_KEYS, 0)
        if history is None:
            return self.outcome('This export was already imported. The original report cannot be verified. '
                                'Nothing changed this time. You do not need to import it again. Keep the file and code.',
                                counts=counts, verified=False, report='history_unavailable')
        status = save_report(attempt.home, self.job, history['result'])
        pairs = self.approved_pairs(plan) if plan.project_offers else ()
        if pairs:
            attempt.report('Linking projects', None)
            if not self.link_replay(plan, pairs):
                raise TransferRefusal('preview_changed', 'Project links changed during review.')
        return self.outcome('Project links updated' if pairs else 'Nothing new to add', verified=True, report=status,
                            counts=counts, erasure_withheld=len(plan.refused), **plan.decisions.adjustments())

    def publish(self):
        from daecore.testing.crashpoints import crashpoint
        from daecore.time_utils import utc_now

        attempt = self.attempt
        for _ in range(2):
            attempt.report('Comparing with this device’s memories', None)
            plan = plan_publication(attempt.config, home=attempt.home, state=self.job, master_key=self.master, at=utc_now())
            try:
                if plan.decisions.already_applied:
                    return self.replay(plan)
                pairs = self.approved_pairs(plan)
                crashpoint('import-validated-pre-publish')
                return publish_import(attempt.config, state=self.job, master_key=self.master,
                                      approved_digest=plan.approval_digest(pairs), pairs=pairs, progress=attempt.progress)
            except TransferRefusal as exc:
                if exc.code != 'preview_changed':
                    raise
        raise TransferRefusal('preview_changed', 'Memories changed again during review. Retry when other saves finish.')

    def finish(self, terminal):
        sealed = self.job.verified_publication()
        result = sealed.result if sealed else self.publish()
        if isinstance(result, ImportOutcome):
            return result, None
        self.attempt.application = 'applied'
        self.attempt.report('Saving the import result', None)
        group, proof = terminal.enter_context(publication_completion(self.attempt.home, self.job))
        finish_job(self.attempt.home, self.job, proof)
        return self.outcome('Saved memories added', verified=True, report='intact',
                            counts=result['publication_identity']['counts'], index_chunk_count=result['index_chunk_count'],
                            erasure_withheld=result['erasure_withheld'], already_here=result['already_here'],
                            skipped_records=result['skipped_records'], removed_links=result['removed_links']), group


def _cleanup(home, group, terminal, outcome):
    from daecore.testing.crashpoints import crashpoint

    crashpoint('import-released-pre-cleanup')
    cleanup = tuple(str(item.path) for item in release_import_work(home, group)
                    if item.status not in {'absent', 'removed'})
    terminal.close()
    if group.cleanup is not None and group.cleanup.status not in {'absent', 'removed'}:
        cleanup = tuple(dict.fromkeys((*cleanup, str(group.path))))
    return replace(outcome, cleanup_incomplete=cleanup)


def _dispose(attempt, authenticated, outcome):
    original, file_sha256 = authenticated
    offer_delete, file, report, progress = attempt.offer_delete, attempt.file, attempt.report, attempt.progress
    try:
        if offer_delete is None or not offer_delete(outcome, file):
            return outcome
    except (EOFError, KeyboardInterrupt, OSError):
        return outcome
    try:
        if file_sha256 is None:
            raise RuntimeError('completed import has no authenticated file digest')
        report('Checking the file before deletion', None)
        removed = withdraw_if_unchanged(
            attempt.home, file, original, sha256=file_sha256,
            on_bytes=(lambda done, total: report('Checking the file before deletion', (done, total))) if progress else None,
        )
    except (OSError, WorkError, RuntimeError) as exc:
        return replace(outcome, file_disposition='unavailable', file_detail=str(exc))
    return replace(outcome, file_disposition='deleted' if removed else 'changed')


def import_memories(config: Any, *, file: Path, enter_code: Callable[[int, str | None], str | None],
                    approve: Callable[[ImportPreview], bool], approve_link: Callable[[ProjectOffer], bool] | None = None,
                    progress: Progress | None = None,
                    offer_delete: Callable[[ImportOutcome, Path], bool] | None = None,
                    show_time: Callable[[datetime], str] | None = None) -> ImportOutcome:
    from daecore._exclusive_lock import lock_fault
    from daecore.memory.canonical.access_lock import shown_message
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.security.key_material import KeyMaterialUnavailableError
    from daecore.storage.database import (
        DB_DATABASE_ERRORS,
        EncryptedDbUnavailable,
        StoreFsUnsafeError,
    )
    from daecore.time_utils import calendar

    attempt = _Attempt(config, resolve_memory_store_location(config).home, Path(file).absolute(), enter_code,
                       approve, approve_link, progress, offer_delete)
    try:
        return attempt.run()
    except TransferRefusal as exc:
        if lock_fault(exc) is not None:
            raise
        show = show_time if show_time is not None else calendar().show
        reason = exc.describe(show) if isinstance(exc, SourceClockSkewRefusal) else shown_message(exc, show)
        return attempt.failure(reason, code=exc.code, repair=exc.repair)
    except KeyMaterialUnavailableError as exc:
        return attempt.failure(str(exc), code='key_material_unavailable', repair=REPAIR_DOCTOR)
    except TransferRecoveryRequired as exc:
        attempt.application = 'unknown'
        return attempt.failure(str(exc), code='recovery_required', repair=REPAIR_DOCTOR)
    except (EncryptedDbUnavailable, *DB_DATABASE_ERRORS) as exc:
        return attempt.failure(f'The encrypted import job could not be opened ({term.error_kind(exc)})',
                             code='import_job_unavailable', repair=REPAIR_DOCTOR)
    except (OSError, WorkError, StoreFsUnsafeError) as exc:
        if lock_fault(exc) is not None:
            raise
        if attempt.application in {'applied', 'already_applied'}:
            return attempt.failure(f'Memories were saved. The import report could not be finished ({term.error_kind(exc)}). '
                                   'Check free space and write access, then retry the same file and code.',
                                   'import_failed')
        return attempt.failure(str(exc), code='import_failed', repair=REPAIR_DOCTOR)
