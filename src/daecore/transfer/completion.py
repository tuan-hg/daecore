"""Publication evidence and durable results that outlive transfer staging."""
from __future__ import annotations

import json
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import file_probe, term
from daecore._exclusive_lock import LockHeldError
from daecore.file_read import read_bounded_regular
from daecore.operation_files import WorkError, WorkResult
from daecore.private_files import control_directory
from daecore.transfer.contracts import (
    PUBLICATION_JOURNAL_KIND,
    PUBLICATION_OPERATION_TYPE,
    TransferError,
    TransferRefusal,
)
from daecore.transfer.members import REPAIR_DOCTOR
from daecore.transfer.receipt import (
    PublicationReceipt,
    parse_receipt_document,
    publication_identity_sha256,
)
from daecore.transfer.request import (
    ReceiveRequestState,
    RequestCleanupPending,
    receipt_path,
    receipt_payload,
    remove_request_state,
    request_dir,
)


def recorded_receipt(state: ReceiveRequestState) -> tuple[dict[str, Any], PublicationReceipt]:
    try:
        document = state.published_receipt()
        if document is None:
            raise KeyError('published_receipt')
        request = state.request()
        _manifest, manifest_digest = state.bound_manifest()
        if manifest_digest is None:
            raise KeyError('bound_manifest_digest')
        receipt = parse_receipt_document(
            document,
            request_id=request.request_id,
            manifest_digest=manifest_digest,
        )
    except (TransferError, TransferRefusal, ValueError, KeyError, TypeError) as exc:
        raise TransferRefusal(
            'receipt_missing',
            f'the request state records a publication without a usable typed '
            f'result: {term.error_kind(exc)}',
            repair=REPAIR_DOCTOR,
        ) from exc
    if (
        publication_identity_sha256(receipt.publication_identity)
        != state.published_identity_sha256()
    ):
        raise TransferRefusal(
            'receipt_missing',
            'the request state records inconsistent publication identities',
            repair=REPAIR_DOCTOR,
        )
    return document, receipt


def publication_evidence(journal_id: str, receipt: PublicationReceipt) -> dict:
    """The historical publication facts bound by maintenance verification."""
    return {
        'schema_version': 1,
        'operation_type': PUBLICATION_OPERATION_TYPE,
        'journal_id': journal_id,
        'outcome': 'published',
        'request_id': receipt.request_id,
        'manifest_digest': receipt.manifest_digest,
        'publication_identity_sha256': publication_identity_sha256(receipt.publication_identity),
        'record_count': receipt.counts['records'],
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
        raise TransferRefusal('completion_missing', 'the recorded operation has no verified transfer completion')


def completion_disposition(state: ReceiveRequestState, completion) -> str:
    """Interpret proved history without comparing it with today's live stores."""
    from daecore.daemon.maintenance.records import MaintenancePhase, RecoveryDisposition
    from daecore.daemon.maintenance.verification import (
        installation_identity_sha256,
        verification_digest,
    )
    from daecore.operations.recovery_contracts import operation_evidence_sha256

    _require_transfer_completion(completion)
    operation_id, journal_id = state.published_operation()
    if completion.operation_id != operation_id or completion.operation_journal_id != journal_id:
        raise TransferRefusal('completion_missing', 'the completion proof belongs to another publication')
    _document, receipt = recorded_receipt(state)
    selected = installation_identity_sha256(completion.selected_identity)
    evidence = operation_evidence_sha256(publication_evidence(journal_id, receipt))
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
def publication_completion(home: Path, state: ReceiveRequestState):
    """Keep exact terminal proof alive through request progress and cleanup."""
    from daecore.daemon.maintenance.completion import open_completed_work

    operation_id, journal_id = state.published_operation()
    with ExitStack() as held:
        try:
            group, completion = held.enter_context(open_completed_work(
                home, operation_id=operation_id, journal_id=journal_id,
            ))
        except (OSError, WorkError, LockHeldError) as exc:
            raise TransferRefusal(
                'completion_missing', f'the publication completion proof is unavailable: {exc}', repair=REPAIR_DOCTOR,
            ) from exc
        yield group, completion_disposition(state, completion)


def ensure_receipt_file(home: Path, state: ReceiveRequestState) -> bool:
    """Seal (or re-seal) the plaintext receipt from the request state.

    The file is the durable typed result that outlives the request, so a
    failure to write it keeps the request for the next run instead of
    consuming a result nobody can read back.
    """
    request = state.request()
    document, _receipt = recorded_receipt(state)
    path = receipt_path(home, request.request_id)
    try:
        try:
            on_disk = _read_receipt_file(path)
        except (FileNotFoundError, ValueError):
            on_disk = None
        if on_disk == document:
            return False
        write_receipt_file(home, request.request_id, document)
        if _read_receipt_file(path) != document:
            raise TransferError('the durable typed result differs from the recorded publication')
    except (TransferError, WorkError, OSError, ValueError) as exc:
        raise TransferRefusal(
            'receipt_unsealed',
            f'the typed result could not be written under {path.parent} '
            f'({term.error_kind(exc)}); run memory receive again to finish',
            repair=REPAIR_DOCTOR,
        ) from exc
    return on_disk is not None


def _read_receipt_file(path: Path):
    with control_directory(path.parent, trusted=True):
        if path.lstat().st_nlink != 1:
            raise WorkError('the transfer receipt is shared with another file')
        return json.loads(read_bounded_regular(path, max_bytes=16 * 1024, root=path.parent))


@dataclass(frozen=True)
class RequestConsumption:
    consumed: bool
    incomplete: tuple[str, ...]
    outcomes: tuple[WorkResult, ...]
    receipt_rewritten: bool


def consume_request(home: Path, state: ReceiveRequestState) -> RequestConsumption:
    """Seal the historical result before releasing private input and its invitation.

    The caller holds the receive lock and has established terminal publication.
    WorkArea owns every physical deletion and retries a partial release.
    """
    from daecore.testing.crashpoints import crashpoint
    from daecore.transfer.invitation_cleanup import (
        collect_invitation_cleanup,
        retain_invitation_cleanup,
    )

    request = state.request()
    receive_file, expected_sha256 = state.receive_file_record()
    rewritten = ensure_receipt_file(home, state)
    crashpoint('transfer-reopened-pre-consume')
    directory = request_dir(home, request.request_id)
    operation_id, journal_id = state.published_operation()
    try:
        retain_invitation_cleanup(
            home, request_id=request.request_id, operation_id=operation_id, journal_id=journal_id,
            receive_file=receive_file, receive_file_sha256=expected_sha256,
        )
    except (OSError, WorkError, LockHeldError) as exc:
        state.close()
        return RequestConsumption(False, (str(directory), str(receive_file)), (
            WorkResult(directory, 'retained', f'invitation cleanup could not be recorded; input stays protected: {exc}'),
        ), rewritten)
    crashpoint('transfer-invitation-retained-pre-input-release')
    state.close()
    results = []
    incomplete = []
    try:
        results.append(remove_request_state(home, request.request_id, timeout=0))
    except RequestCleanupPending as exc:
        results.append(exc.outcome)
    except OSError as exc:
        results.append(WorkResult(directory, 'failed', f'receive cleanup: {exc}'))
    consumed = not file_probe.path_exists(directory)
    if not consumed:
        incomplete.append(str(directory))
    results.extend(collect_invitation_cleanup(home, request.request_id))
    incomplete.extend(str(item.path) for item in results if item.status not in {'removed', 'absent'})
    if consumed:
        crashpoint('transfer-consumed-pre-cleanup')
    return RequestConsumption(consumed, tuple(dict.fromkeys(incomplete)), tuple(results), rewritten)


def write_receipt_file(home: Path, request_id: str, document: dict[str, Any]) -> None:
    """Write (or rewrite) the plaintext receipt derived from the request state."""
    from daecore._atomic_file import atomic_write_bytes

    path = receipt_path(home, request_id)
    with control_directory(path.parent, create=True, trusted=True):
        if not atomic_write_bytes(path, receipt_payload(document)):
            raise TransferError('transfer receipt could not be sealed')


__all__ = [
    'RequestConsumption', 'completion_disposition', 'consume_request', 'ensure_receipt_file',
    'publication_completion', 'publication_evidence', 'recorded_receipt',
    'recovery_publication_evidence', 'rollback_completed', 'write_receipt_file',
]
