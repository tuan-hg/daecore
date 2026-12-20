"""Publication evidence and durable results that outlive transfer staging."""
from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from daecore._exclusive_lock import LockHeldError
from daecore.file_read import read_bounded_regular
from daecore.operation_files import WorkError
from daecore.private_files import control_directory
from daecore.transfer.contracts import (
    PUBLICATION_JOURNAL_KIND,
    PUBLICATION_OPERATION_TYPE,
    TransferRefusal,
)
from daecore.transfer.members import REPAIR_DOCTOR
from daecore.transfer.receipt import result_identity_sha256

if TYPE_CHECKING:
    from daecore.transfer.import_job import ImportJob, VerifiedPublication


def _sealed(state: ImportJob):
    sealed = state.verified_publication()
    if sealed is None:
        raise TransferRefusal('completion_missing', 'the import has no verified publication')
    return sealed


def rollback_completed(completion) -> bool:
    """A verified return to the entry identity permits staged input to retry."""
    from daecore.daemon.maintenance.records import RecoveryDisposition
    from daecore.daemon.maintenance.verification import installation_identity_sha256

    _require_transfer_completion(completion)
    return bool(
        completion.frozen_identity is not None
        and installation_identity_sha256(completion.selected_identity)
        == installation_identity_sha256(completion.frozen_identity)
        and (not completion.recovery_lineage
             or completion.recovery_lineage[-1].disposition is RecoveryDisposition.ROLL_BACK)
    )


def _require_transfer_completion(completion) -> None:
    from daecore.daemon.maintenance.records import MaintenancePhase

    if (completion.operation_type != PUBLICATION_OPERATION_TYPE
            or completion.operation_journal_kind != PUBLICATION_JOURNAL_KIND
            or completion.phase is not MaintenancePhase.REOPENING
            or completion.selected_identity is None or completion.reopen_verification_sha256 is None):
        raise TransferRefusal('completion_missing', 'the recorded operation has no verified import completion')


def _require_sealed_completion(home: Path, sealed: VerifiedPublication, completion) -> None:
    """Check the historical seal against terminal proof, independently of later store writes."""
    from daecore import file_probe
    from daecore.daemon.maintenance.verification import (
        installation_identity_sha256,
        verification_digest,
    )
    from daecore.operations.recovery_contracts import operation_evidence_sha256
    from daecore.transfer.journal import ROLLBACK_FAMILY

    _require_transfer_completion(completion)
    if (completion.operation_id, completion.operation_journal_id) != (sealed.operation_id, sealed.journal_id):
        raise TransferRefusal('completion_missing', 'the completion proof belongs to another publication')
    selected = installation_identity_sha256(completion.selected_identity)
    evidence = operation_evidence_sha256(sealed.evidence())
    if verification_digest(selected, evidence) == completion.reopen_verification_sha256:
        path = ROLLBACK_FAMILY.rollback_dir_path(home, sealed.journal_id)
        # An authenticated retry can finish from the terminal proof if the journal
        # is already gone. An extant journal must still match the sealed original.
        if file_probe.path_exists(path) and ROLLBACK_FAMILY.snapshot_sha256(path) != sealed.journal_sha256:
            raise TransferRefusal('completion_missing', 'the import journal differs from the verified publication')
        return
    raise TransferRefusal('completion_missing', 'the completion proof does not bind the recorded publication')


@contextmanager
def publication_completion(home: Path, state: ImportJob):
    """Keep exact terminal proof alive through import completion and cleanup."""
    from daecore.daemon.maintenance.completion import open_completed_work

    sealed = _sealed(state)
    operation_id, journal_id = sealed.operation_id, sealed.journal_id
    with ExitStack() as held:
        try:
            group, completion = held.enter_context(open_completed_work(
                home, operation_id=operation_id, journal_id=journal_id,
            ))
        except (OSError, WorkError, LockHeldError) as exc:
            raise TransferRefusal(
                'completion_missing', f'the publication completion proof is unavailable: {exc}', repair=REPAIR_DOCTOR,
            ) from exc
        yield group, completion


def result_path(home: Path, export_id: str) -> Path:
    from daecore.relay_support.protocol import is_lower_hex

    if not is_lower_hex(export_id, 32):
        raise TransferRefusal('import_binding_invalid', 'the export identity is invalid')
    return home / 'imports' / f'{export_id}.json'


def _existing_result(path: Path) -> bytes | None:
    with control_directory(path.parent, create=True, trusted=True):
        try:
            info = path.lstat()
        except FileNotFoundError:
            return None
        if info.st_nlink != 1:
            raise WorkError('the import record is shared with another file')
        return read_bounded_regular(path, max_bytes=16 * 1024, root=path.parent)


def _result_document(raw: bytes) -> dict:
    try:
        result = json.loads(raw)
    except (ValueError, RecursionError):
        return {}
    return result if isinstance(result, dict) else {}


def require_replay_result(home: Path, state: ImportJob) -> None:
    raw = _existing_result(result_path(home, state.manifest.export_id))
    if raw is None:
        raise TransferRefusal('completion_missing', 'the result of the previous import is missing', repair=REPAIR_DOCTOR)
    try:
        result_identity_sha256(_result_document(raw), state.manifest, state.manifest_digest)
    except TransferRefusal as exc:
        raise TransferRefusal('import_binding_invalid', 'the previous import record is incomplete or invalid. '
                              'Keep the export file and its code.', repair=REPAIR_DOCTOR) from exc


def check_result_binding(home: Path, export_id: str, digest: str, *, sealed: bool = False) -> bytes | None:
    """A retained seal can repair a damaged result, but cannot replace a different export."""
    raw = _existing_result(result_path(home, export_id))
    if raw is not None:
        result = _result_document(raw)
        try:
            if result['export_id'] != export_id or result['manifest_digest'] != digest:
                raise TransferRefusal('import_binding_invalid', 'the saved result belongs to a different export')
        except KeyError as exc:
            if not sealed:
                raise TransferRefusal('import_binding_invalid', 'the saved import record is unreadable') from exc
    return raw


def finish_job(home: Path, state: ImportJob, completion) -> None:
    """Persist the verified historical result before releasing the bound encrypted job."""
    from daecore._atomic_file import publish_bytes
    from daecore.testing.crashpoints import crashpoint
    from daecore.transfer.contracts import canonical_json

    sealed = state.verified_publication()
    if sealed is None:
        if not rollback_completed(completion):
            raise TransferRefusal('completion_missing', 'the unfinished import has no verified rollback')
    else:
        _require_sealed_completion(home, sealed, completion)
        crashpoint('import-reopened-pre-result')
        path = result_path(home, state.manifest.export_id)
        raw = check_result_binding(home, state.manifest.export_id, state.manifest_digest, sealed=True)
        encoded = canonical_json(sealed.result) + b'\n'
        if raw != encoded:
            publish_bytes(path, encoded, owner_home=home, overwrite=raw is not None,
                          replaces=hashlib.sha256(raw).hexdigest() if raw is not None else None)
        if _existing_result(path) != encoded:
            raise TransferRefusal('result_unsealed', 'the verified import record could not be saved')
        crashpoint('transfer-reopened-pre-consume')
    state.release(operation_id=completion.operation_id, journal_id=completion.operation_journal_id)
