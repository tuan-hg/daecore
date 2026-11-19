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
from daecore.transfer.receipt import publication_identity_sha256

if TYPE_CHECKING:
    from daecore.transfer.import_job import ImportJob


def _sealed(state: ImportJob):
    sealed = state.verified_publication()
    if sealed is None:
        raise TransferRefusal('completion_missing', 'the import has no verified publication')
    return sealed


def publication_evidence(journal_id: str, result: dict) -> dict:
    """The historical publication facts bound by maintenance verification."""
    return {
        'schema_version': 1,
        'operation_type': PUBLICATION_OPERATION_TYPE,
        'journal_id': journal_id,
        'outcome': 'published',
        'export_id': result['export_id'],
        'manifest_digest': result['manifest_digest'],
        'publication_identity_sha256': publication_identity_sha256(result['publication_identity']),
        'record_count': result['publication_identity']['counts']['records'],
    }


def recovery_publication_evidence(journal_id: str, plan_sha256: str, identity_sha256: str) -> dict:
    return {
        'schema_version': 1,
        'journal_id': journal_id,
        'plan_sha256': plan_sha256,
        'outcome': 'transfer-publication-sealed',
        'identity_sha256': identity_sha256,
    }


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


def completion_disposition(state: ImportJob, completion) -> str:
    """Interpret proved history without comparing it with today's live stores."""
    from daecore.daemon.maintenance.records import MaintenancePhase, RecoveryDisposition
    from daecore.daemon.maintenance.verification import (
        installation_identity_sha256,
        verification_digest,
    )
    from daecore.operations.recovery_contracts import operation_evidence_sha256

    _require_transfer_completion(completion)
    sealed = _sealed(state)
    operation_id, journal_id = sealed.operation_id, sealed.journal_id
    if completion.operation_id != operation_id or completion.operation_journal_id != journal_id:
        raise TransferRefusal('completion_missing', 'the completion proof belongs to another publication')
    selected = installation_identity_sha256(completion.selected_identity)
    evidence = operation_evidence_sha256(publication_evidence(journal_id, sealed.result))
    if completion.recovery_lineage:
        adopted = completion.recovery_lineage[-1]
        if adopted.disposition is RecoveryDisposition.ROLL_BACK:
            if rollback_completed(completion):
                return 'rolled_back'
            raise TransferRefusal('completion_missing', 'the recorded rollback did not restore the entry identity')
        if adopted.disposition is not RecoveryDisposition.ROLL_FORWARD:
            raise TransferRefusal('completion_missing', 'the completion disposition is unsupported')
        if adopted.resume_phase in {MaintenancePhase.VERIFYING, MaintenancePhase.REOPENING}:
            evidence = adopted.evidence_sha256
        elif adopted.resume_phase is MaintenancePhase.CUTOVER:
            evidence = operation_evidence_sha256(recovery_publication_evidence(
                journal_id, adopted.evidence_sha256, selected,
            ))
        else:
            raise TransferRefusal('completion_missing', 'the completed recovery phase is unsupported')
    if verification_digest(selected, evidence) == completion.reopen_verification_sha256:
        return 'published'
    if not completion.recovery_lineage and rollback_completed(completion):
        return 'rolled_back'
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


def check_result_binding(home: Path, export_id: str, digest: str, *, sealed: bool = False) -> bytes | None:
    raw = _existing_result(result_path(home, export_id))
    if raw is not None:
        try:
            result = json.loads(raw)
            if result['export_id'] != export_id or result['manifest_digest'] != digest:
                raise TransferRefusal('import_binding_invalid', 'the saved result belongs to a different export')
        except (ValueError, TypeError, KeyError) as exc:
            if not sealed:
                raise TransferRefusal('import_binding_invalid', 'the saved import record is unreadable') from exc
    return raw


def finish_job(home: Path, state: ImportJob, completion) -> str:
    """Persist the verified historical result before releasing the bound encrypted job."""
    from daecore._atomic_file import publish_bytes
    from daecore.testing.crashpoints import crashpoint
    from daecore.transfer.contracts import canonical_json

    sealed = state.verified_publication()
    if sealed is None:
        if not rollback_completed(completion):
            raise TransferRefusal('completion_missing', 'the unfinished import has no verified rollback')
        disposition = 'rolled_back'
    else:
        disposition = completion_disposition(state, completion)
    if disposition == 'published':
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
    return disposition
