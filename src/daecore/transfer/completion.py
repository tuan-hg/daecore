"""Publication evidence and durable results that outlive transfer staging."""
from __future__ import annotations

import hashlib
import json
import time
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

if TYPE_CHECKING:
    from daecore.transfer.import_job import ImportJob, VerifiedPublication

# The service starts by cleaning up, so it may be using a finished import's files. One pass can take a few seconds.
_COMPLETION_WAIT_SEC = 10.0


def _pauses():
    """Pause between tries, yielding after each, until the wait is over."""
    deadline = time.monotonic() + _COMPLETION_WAIT_SEC
    delay = 0.01
    while (remaining := deadline - time.monotonic()) > 0:
        time.sleep(min(delay, remaining))
        delay = min(delay * 2, 0.1)
        yield True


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


def hold_completion(leases: ExitStack, home: Path, state: ImportJob):
    """Join the import's terminal proof, waiting while background cleanup reads it."""
    from daecore.daemon.maintenance.completion import open_completed_work

    operation, journal = state.publication_binding()
    pauses = _pauses()
    while True:
        try:
            return leases.enter_context(open_completed_work(home, operation_id=operation, journal_id=journal))
        except LockHeldError as exc:
            if not next(pauses, False):
                raise TransferRefusal(
                    'import_job_pending', f'The completion record for export {state.manifest.export_id} is in use. '
                    'Keep the export and code. Wait for cleanup to finish, then retry the same file.',
                    repair='daecore status -v',
                ) from exc
        except (OSError, WorkError) as exc:
            raise TransferRefusal(
                'completion_missing', 'Daecore cannot verify how maintenance ended for export '
                f'{state.manifest.export_id}. Keep the file and code. Check the interrupted operation '
                'and report its ID to support if recovery cannot finish.', repair='daecore status -v',
            ) from exc


@contextmanager
def publication_completion(home: Path, state: ImportJob):
    """Keep exact terminal proof alive through import completion and cleanup."""
    _sealed(state)
    with ExitStack() as held:
        yield hold_completion(held, home, state)


def release_import_work(home: Path, group):
    """Release a finished import's working files, waiting while background cleanup uses them."""
    from daecore.daemon.maintenance.completion import release_completed_work

    results = release_completed_work(home, group)
    pauses = _pauses()
    while any(item.status == 'deferred' for item in results) and next(pauses, False):
        results = release_completed_work(home, group)
    return results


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


def check_result_binding(home: Path, export_id: str, digest: str, *, sealed: bool = False) -> bytes | None:
    """A damaged report can be rebuilt, but a conflicting identity must never be overwritten."""
    raw = _existing_result(result_path(home, export_id))
    if raw is None:
        return None
    result = _result_document(raw)
    if result.get('export_id', export_id) != export_id or result.get('manifest_digest', digest) != digest:
        raise TransferRefusal('import_binding_invalid', 'The existing report belongs to another export. '
                              'Both files were kept. Check the export you selected.')
    return raw


def save_report(home, state, result):
    from daecore._atomic_file import publish_bytes
    from daecore.transfer.contracts import canonical_json

    path = result_path(home, state.manifest.export_id)
    raw = check_result_binding(home, state.manifest.export_id, state.manifest_digest)
    encoded = canonical_json(result) + b'\n'
    if raw == encoded:
        return 'intact'
    publish_bytes(path, encoded, owner_home=home, overwrite=raw is not None,
                  replaces=hashlib.sha256(raw).hexdigest() if raw is not None else None)
    if _existing_result(path) != encoded:
        raise TransferRefusal('result_unsealed', 'Memories were saved, but the report could not be verified. '
                              'Retry the same file and code to finish the report.')
    return 'repaired'


def finish_job(home: Path, state: ImportJob, completion) -> None:
    """Persist the verified historical result before releasing the bound encrypted job."""
    from daecore.testing.crashpoints import crashpoint

    sealed = state.verified_publication()
    if sealed is None:
        if not rollback_completed(completion):
            raise TransferRefusal('completion_missing', 'the unfinished import has no verified rollback')
    else:
        _require_sealed_completion(home, sealed, completion)
        crashpoint('import-reopened-pre-result')
        save_report(home, state, sealed.result)
        crashpoint('transfer-reopened-pre-consume')
    state.release(operation_id=completion.operation_id, journal_id=completion.operation_journal_id)
