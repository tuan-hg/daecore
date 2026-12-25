"""Create an encrypted export file from a snapshot of this device’s memories."""
from __future__ import annotations

import os
import secrets
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import disk_capacity, file_probe, term
from daecore._exclusive_lock import LockHeldError
from daecore.operation_files import collection
from daecore.operation_files.publication import PublicationUnsupportedError, staged_file
from daecore.operation_files.results import WorkError
from daecore.operation_files.work_area import WorkArea
from daecore.transfer.contracts import (
    DISK_SAFETY_MARGIN_BYTES,
    ExportOutcome,
    Progress,
    TransferRefusal,
    silent_progress,
)
from daecore.transfer.export_file import (
    CHUNK_BYTES,
    DEFAULT_KDF_COST,
    HEADER_BYTES,
    ExportCode,
    ExportFileWriter,
    KdfCost,
)
from daecore.transfer.export_payload import (
    ExportManifest,
    export_destinations,
    write_export_payload,
)

if TYPE_CHECKING:
    from daecore.memory.forget import ForgetRequest


@dataclass(frozen=True)
class ExportPreview:
    folder: Path
    manifest: ExportManifest
    withheld_native_records: int
    converted_kinds: tuple[str, ...] = ()


def _require_folder_space(folder: Path, file_bytes: int) -> None:
    capacity = disk_capacity.assess_capacity([(folder, file_bytes + DISK_SAFETY_MARGIN_BYTES)])
    if capacity.error is not None or capacity.sufficient is None:
        raise TransferRefusal('export_folder_invalid', f'free space could not be measured in {folder}')
    if not capacity.sufficient:
        raise TransferRefusal('insufficient_space', f'the export folder needs more free space: {folder}')


def export_memories(config: Any, *, folder: Path, approve: Callable[[ExportPreview], bool],
                    show_code: Callable[[ExportCode, ExportOutcome], None], progress: Progress | None = None,
                    approve_forget: Callable[[ForgetRequest], bool] | None = None,
                    kdf_cost: KdfCost = DEFAULT_KDF_COST) -> ExportOutcome:
    from daecore.memory.canonical.erasure_ledger import ErasureAuthorityError
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.memory.forget import ForgetError, ForgetStillPending, offer_outstanding_forgets
    from daecore.memory.publication import checked_handoff
    from daecore.security.key_material import (
        KeyMaterialUnavailableError,
        derive_transfer_key,
        resolve_master,
    )
    from daecore.time_utils import utc_now
    from daecore.transfer.snapshot import (
        capture_source_snapshot,
        pending_forget_refusal,
        refuse_erasure_after_snapshot,
    )
    from daecore.workspace.project_links import device_label

    home = resolve_memory_store_location(config).home.resolve()
    work = None
    path = None
    report = progress or silent_progress
    try:
        report('Checking forget requests' if approve_forget is not None else 'Preparing saved memories', None)
        folder = Path(folder).resolve()
        if folder.is_relative_to(home) or not file_probe.path_is_dir(folder) or not os.access(folder, os.W_OK):
            raise TransferRefusal('export_folder_invalid', 'choose a writable folder outside the Daecore home')
        # Reclaim this folder's abandoned streams before measuring space or offering
        # erasure. The published filename uses the date of the eventual snapshot.
        candidate = next(export_destinations(folder, utc_now().astimezone().date()))
        area = WorkArea.for_publication(home, candidate, in_destination=True)
        if file_probe.path_exists(area.root):
            for registered in WorkArea(home).external_areas():
                if registered.root == area.root:
                    collection.collect_area(registered)
                    break
        _require_folder_space(folder, 0)
        try:
            key = bytes(resolve_master(config=config, home=home).key)
        except KeyMaterialUnavailableError as exc:
            raise TransferRefusal('key_material_unavailable', str(exc), repair='daecore doctor') from exc
        if approve_forget is not None:
            try:
                offer_outstanding_forgets(config, master_key=key, ask=approve_forget,
                                          progress=lambda done, total: report('Running forget requests', (done, total)))
            except ForgetStillPending as exc:
                raise pending_forget_refusal(exc.count) from exc
            except (ForgetError, ErasureAuthorityError) as exc:
                raise TransferRefusal('source_state_inconsistent', str(exc), repair='daecore forget status') from exc
            report('Preparing saved memories', None)
        at = utc_now()
        names = export_destinations(folder, at.astimezone().date())
        first = next(names)
        export_id = secrets.token_hex(16)
        with WorkArea(home).allocate('export', reference=export_id, reason='export snapshot') as work:
            work.payload.mkdir(mode=0o700)
            snapshot = capture_source_snapshot(config, export_id=export_id, created_at=at,
                                               staging_path=work.payload / 'snapshot.enc',
                                               transfer_key=derive_transfer_key(key), master_key=key)
            with closing(snapshot.staging):
                manifest = ExportManifest.for_snapshot(snapshot, device_label=device_label(), progress=report)
                plaintext = len(manifest.line()) + snapshot.total_bytes
                size = HEADER_BYTES + plaintext + 16 * ((plaintext + CHUNK_BYTES - 1) // CHUNK_BYTES)
                _require_folder_space(folder, size)
                if not approve(ExportPreview(folder, manifest, snapshot.withheld_native_records, snapshot.converted_kinds)):
                    raise TransferRefusal('declined', 'export cancelled')
                code = ExportCode.generate()

                def wrote(done):
                    report('Writing the export file', (done, size))

                wrote(0)
                with staged_file(area) as staged:
                    writer = ExportFileWriter(staged.handle, code, cost=kdf_cost, on_bytes=wrote if progress else None)
                    file_sha256 = write_export_payload(writer, manifest, snapshot.member_lines())
                    report('Saving the export file', None)
                    with checked_handoff(lambda: refuse_erasure_after_snapshot(config, snapshot, master_key=key)):
                        path = staged.publish_new(chain((first,), names))
                    if path is None:
                        raise TransferRefusal('export_failed', 'the export file could not be named')
                    outcome = ExportOutcome(True, 'Export file saved', path=path, export_id=export_id,
                                            offered_counts=dict(manifest.counts), total_bytes=size,
                                            withheld_native_records=snapshot.withheld_native_records)
                    try:
                        show_code(code, outcome)
                    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - report no secret from a display fault
                        reason = f'The terminal could not show the code ({term.error_kind(exc)}).'
                        try:
                            removed = staged.withdraw_published(sha256=file_sha256)
                        except (OSError, WorkError, LockHeldError) as removal:
                            return ExportOutcome(False, f'{reason} Check the export file at {path}. '
                                                 f'Cleanup could not finish ({term.error_kind(removal)}).',
                                                 refusal_code='code_display_failed', path=path)
                        if not removed:
                            return ExportOutcome(False, f'{reason} The file changed or moved. Check {path} and export again.',
                                                 refusal_code='code_display_failed', path=path)
                        return ExportOutcome(False, f'{reason} No export file was saved.',
                                             refusal_code='code_display_failed')
                    report('Finishing the export', None)
    except TransferRefusal as exc:
        return ExportOutcome(False, exc.reason, refusal_code=exc.code, recovery_command=exc.repair)
    except PublicationUnsupportedError:
        return ExportOutcome(False, 'Daecore could not save a new file here without risking an overwrite. '
                             'Export to a local folder, then copy the encrypted file to this destination.',
                             refusal_code='export_failed')
    except (OSError, WorkError) as exc:
        return ExportOutcome(False, f'Cannot write the export file ({term.error_kind(exc)})',
                             refusal_code='export_failed', path=path)
    if work.cleanup and work.cleanup.status not in {'absent', 'removed'}:
        outcome = replace(outcome, cleanup_incomplete=(str(work.path),))
    return outcome
