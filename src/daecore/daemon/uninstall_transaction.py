"""The durable record of one uninstall: what was approved, which steps are done and how it ended.

It lives in the user's control directory, outside the Daecore home that the uninstall removes. It holds
paths and content hashes, never the content of an agent file, which can hold secrets.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore._atomic_file import atomic_write_bytes
from daecore.file_replace import sync_parent
from daecore.lifecycle_gate import lifecycle_state_dir
from daecore.private_files import control_directory
from daecore.relay_support import protocol, uninstall_record
from daecore.relay_support.uninstall_record import (
    UNINSTALL_JOURNAL_SCHEMA_VERSION as JOURNAL_SCHEMA_VERSION,
)
from daecore.time_utils import utc_now


class UninstallTransactionError(RuntimeError):
    """The uninstall record cannot be written or changed as asked."""


class TransactionIntegrityError(UninstallTransactionError):
    """The record is damaged or written in a form this version does not know."""


class RecordUnreadableError(TransactionIntegrityError):
    """The record may be sound, but this account cannot read it. The cause carries the refusal."""


@dataclass(frozen=True)
class UninstallTransaction:
    schema_version: int
    transaction_id: str
    plan_hash: str
    phase: str
    intent: dict[str, Any]
    completed_steps: tuple[str, ...]
    created_at: str
    updated_at: str
    disposition: str | None = None
    last_error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), 'completed_steps': list(self.completed_steps)}

    @property
    def purge(self) -> bool:
        return self.intent['purge']

    @property
    def home(self) -> Path:
        """The Daecore home it takes apart."""
        return Path(self.intent['system_home'])

    @property
    def unfinished(self) -> bool:
        """Whether it may have removed something and did not end. A prepared one never reached its first change."""
        return self.phase in uninstall_record.UNINSTALL_RECOVERABLE_PHASES


def uninstall_journal_path() -> Path:
    """Return the external per-user uninstall transaction journal."""
    return lifecycle_state_dir() / uninstall_record.UNINSTALL_JOURNAL_NAME


def _write_transaction(record: UninstallTransaction) -> None:
    path = uninstall_journal_path()
    payload = protocol.canonical_json_bytes(record.as_dict()) + b'\n'
    try:
        with control_directory(path.parent, create=True, trusted=True):
            if not atomic_write_bytes(path, payload):
                raise OSError('private journal publication failed')
            sync_parent(path)
    except OSError as exc:
        raise UninstallTransactionError(
            f'could not durably publish uninstall transaction {path}',
        ) from exc


def _record_from_dict(value: Any) -> UninstallTransaction:
    reason = uninstall_record.validate_uninstall_journal(value)
    if reason is not None:
        raise TransactionIntegrityError(reason)
    return UninstallTransaction(
        schema_version=value['schema_version'],
        transaction_id=value['transaction_id'],
        plan_hash=value['plan_hash'],
        phase=value['phase'],
        intent=value['intent'],
        completed_steps=tuple(value['completed_steps']),
        created_at=value['created_at'],
        updated_at=value['updated_at'],
        disposition=value.get('disposition'),
        last_error=value.get('last_error'),
    )


def read_uninstall_transaction() -> UninstallTransaction | None:
    """Read and integrity-check the external transaction journal."""
    from daecore.private_files import read_control_bytes

    try:
        raw = read_control_bytes(uninstall_journal_path(), max_bytes=4 * 1024 * 1024)
    except FileNotFoundError:
        return None
    except Exception as exc:  # noqa: BLE001 - an unsafe control folder fails closed as well
        raise RecordUnreadableError(f'cannot read uninstall journal: {exception_text.reason(exc)}') from exc
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise TransactionIntegrityError('uninstall journal is not valid JSON') from exc
    return _record_from_dict(value)


def begin_uninstall_transaction(intent: dict[str, Any]) -> UninstallTransaction:
    """Durably stage a transaction without applying mutations. It takes the place of any earlier record."""
    # Canonical encoding doubles as a strict serialisability check.
    protocol.canonical_json_bytes(intent)
    now = utc_now().isoformat()
    record = UninstallTransaction(
        schema_version=JOURNAL_SCHEMA_VERSION,
        transaction_id=uuid.uuid4().hex,
        plan_hash=protocol.canonical_sha256(intent),
        phase='prepared',
        intent=intent,
        completed_steps=(),
        created_at=now,
        updated_at=now,
        disposition='staged',
    )
    # A record that its next reader refuses would block every command, so refuse it before it is written.
    reason = uninstall_record.validate_uninstall_journal(record.as_dict())
    if reason is not None:
        raise TransactionIntegrityError(reason)
    _write_transaction(record)
    return record


def _load_matching(transaction_id: str) -> UninstallTransaction:
    current = read_uninstall_transaction()
    if current is None:
        raise UninstallTransactionError('uninstall transaction journal disappeared')
    if current.transaction_id != transaction_id:
        raise UninstallTransactionError(
            'another uninstall transaction replaced the active journal',
        )
    return current


def _publish_transition(transaction_id: str, **changes: Any) -> UninstallTransaction:
    current = _load_matching(transaction_id)
    if current.phase == 'complete':
        # A verified terminal disposition is final; a late report cannot reopen it.
        raise UninstallTransactionError('a finished uninstall transaction cannot change')
    updated = replace(current, **{'last_error': None, **changes}, updated_at=utc_now().isoformat())
    _write_transaction(updated)
    return updated


def commit_uninstall_transaction(
    transaction: UninstallTransaction,
) -> UninstallTransaction:
    """Fsync the irreversible commit marker before the first mutation."""
    current = _load_matching(transaction.transaction_id)
    if current.phase != 'prepared':
        raise UninstallTransactionError(
            f'cannot commit uninstall transaction from phase {current.phase!r}',
        )
    return _publish_transition(
        transaction.transaction_id,
        phase='committed',
        disposition='recovery_required',
    )


def mark_uninstall_step(transaction_id: str, step: str) -> UninstallTransaction:
    """Durably record one completed idempotent mutation boundary."""
    if not step.strip():
        raise ValueError('transaction step must be non-empty')
    completed = _load_matching(transaction_id).completed_steps
    return _publish_transition(
        transaction_id,
        phase='applying',
        disposition='recovery_required',
        completed_steps=completed if step in completed else (*completed, step),
    )


def complete_uninstall_transaction(transaction_id: str) -> UninstallTransaction:
    """Publish the verified end of the approved uninstall. It blocks startup until setup rebuilds the home."""
    purge = _load_matching(transaction_id).purge
    return _publish_transition(transaction_id, phase='complete', disposition='purged' if purge else 'uninstalled')


def undo_uninstall_transaction(transaction_id: str) -> UninstallTransaction:
    """Publish that the approved uninstall ended before it removed anything, so nothing stays blocked."""
    if _load_matching(transaction_id).completed_steps:
        raise UninstallTransactionError('an uninstall that finished a step cannot be undone')
    return _publish_transition(transaction_id, phase='complete', disposition='rolled_back')


def fail_uninstall_transaction(
    transaction_id: str,
    *,
    reason: str,
) -> UninstallTransaction:
    """Leave a stopped uninstall for the next one to take over."""
    return _publish_transition(
        transaction_id,
        phase='recovery_failed',
        disposition='recovery_required',
        last_error=reason[:2048],
    )


__all__ = [
    'JOURNAL_SCHEMA_VERSION',
    'RecordUnreadableError',
    'TransactionIntegrityError',
    'UninstallTransaction',
    'UninstallTransactionError',
    'begin_uninstall_transaction',
    'commit_uninstall_transaction',
    'complete_uninstall_transaction',
    'fail_uninstall_transaction',
    'mark_uninstall_step',
    'read_uninstall_transaction',
    'undo_uninstall_transaction',
    'uninstall_journal_path',
]
