"""The durable record of one uninstall: what was approved, how far it came and how it ended.

It lives in the user's control directory, outside the Daecore home that the uninstall removes. It holds
paths, content hashes and finished steps, never the content of an agent file, which can hold secrets.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore._atomic_file import atomic_write_bytes
from daecore.file_replace import sync_parent
from daecore.lifecycle_gate import lifecycle_state_dir
from daecore.private_files import control_directory
from daecore.relay_support import protocol
from daecore.relay_support.protocol import (
    UNINSTALL_JOURNAL_SCHEMA_VERSION as JOURNAL_SCHEMA_VERSION,
)
from daecore.time_utils import utc_now

_TERMINAL_DISPOSITIONS = {
    'rolled_back',
    'uninstalled',
    'purged',
}


class UninstallTransactionError(RuntimeError):
    """Base durable-uninstall transaction failure."""


class TransactionIntegrityError(UninstallTransactionError):
    """The journal cannot be trusted or no longer matches its intent hash."""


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
        return {
            'schema_version': self.schema_version,
            'transaction_id': self.transaction_id,
            'plan_hash': self.plan_hash,
            'phase': self.phase,
            'intent': self.intent,
            'completed_steps': list(self.completed_steps),
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'disposition': self.disposition,
            'last_error': self.last_error,
        }


def uninstall_journal_path() -> Path:
    """Return the external per-user uninstall transaction journal."""
    return lifecycle_state_dir() / protocol.UNINSTALL_JOURNAL_NAME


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
    reason = protocol.validate_uninstall_journal(value)
    if reason is not None:
        raise TransactionIntegrityError(reason)
    record = UninstallTransaction(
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
    _validate_record_semantics(record)
    return record


def _expected_terminal_dispositions(record: UninstallTransaction) -> set[str]:
    completed = 'purged' if bool(record.intent.get('purge')) else 'uninstalled'
    return {'rolled_back', completed}


def _validate_record_semantics(record: UninstallTransaction) -> None:
    """Product-side checks the relay's structural validator cannot make.

    A purge journal's frozen key-deletion plan must parse against this home
    and name its identity; a non-purge journal's bundle proof must belong to
    this home and account for every store it preserves. A freshly built record
    passes through the shared structural validator first, so a malformed plan
    is refused before publication with the same wording a reader would use.
    """
    reason = protocol.validate_uninstall_journal(record.as_dict())
    if reason is not None:
        raise TransactionIntegrityError(reason)
    system_home = Path(record.intent['system_home'])
    key_plan = record.intent.get('key_deletion')
    bundle_proof = record.intent.get('bundle_proof')
    if record.intent['purge']:
        try:
            from daecore.security.key_material import key_deletion_plan_from_dict

            parsed_key_plan = key_deletion_plan_from_dict(
                key_plan, home=system_home,
            )
        except (TypeError, ValueError) as exc:
            raise TransactionIntegrityError(
                f'purge key-deletion plan is invalid: {exc}'
            ) from exc
        if parsed_key_plan.home_id != record.intent.get('home_id'):
            raise TransactionIntegrityError(
                'purge key-deletion plan home identity is inconsistent'
            )
    else:
        expected_keys = {
            'home', 'home_id', 'provider', 'stores', 'erasure_present',
            'erasure_marker_count', 'record_count',
        }
        if set(bundle_proof) != expected_keys:
            raise TransactionIntegrityError(
                'uninstall bundle proof fields are invalid'
            )
        if bundle_proof.get('home') != str(system_home.resolve(strict=False)):
            raise TransactionIntegrityError(
                'uninstall bundle proof belongs to another home'
            )
        if (
            bundle_proof.get('home_id') is not None
            and not isinstance(bundle_proof.get('home_id'), str)
        ):
            raise TransactionIntegrityError(
                'uninstall bundle proof home identity is invalid'
            )
        if (
            bundle_proof.get('provider') is not None
            and not isinstance(bundle_proof.get('provider'), str)
        ):
            raise TransactionIntegrityError(
                'uninstall bundle proof provider is invalid'
            )
        stores = bundle_proof.get('stores')
        if not isinstance(stores, list):
            raise TransactionIntegrityError(
                'uninstall bundle store proof is invalid'
            )
        counted = 0
        for store in stores:
            if not isinstance(store, dict) or set(store) != {
                'relative_path', 'physical_path', 'identity', 'record_count',
            }:
                raise TransactionIntegrityError(
                    'uninstall bundle store proof is invalid'
                )
            relative = store.get('relative_path')
            physical = store.get('physical_path')
            identity = store.get('identity')
            count = store.get('record_count')
            if (
                not isinstance(relative, str)
                or not relative
                or Path(relative).is_absolute()
                or '..' in Path(relative).parts
                or not isinstance(physical, str)
                or not Path(physical).is_absolute()
                or not isinstance(identity, list)
                or len(identity) != 4
                or not all(isinstance(part, int) for part in identity)
                or not isinstance(count, int)
                or isinstance(count, bool)
                or count < 0
            ):
                raise TransactionIntegrityError(
                    'uninstall bundle store proof is invalid'
                )
            if Path(physical).resolve(strict=False) != (
                system_home / relative
            ).resolve(strict=False):
                raise TransactionIntegrityError(
                    'uninstall bundle store proof lies outside this home'
                )
            counted += count
        marker_count = bundle_proof.get('erasure_marker_count')
        declared_count = bundle_proof.get('record_count')
        if (
            not isinstance(bundle_proof.get('erasure_present'), bool)
            or not isinstance(marker_count, int)
            or isinstance(marker_count, bool)
            or marker_count < 0
            or declared_count != counted
        ):
            raise TransactionIntegrityError(
                'uninstall bundle proof counts are invalid'
            )
        manifest = record.intent.get('manifest')
        if (
            not isinstance(manifest, dict)
            or manifest.get('record_count') != declared_count
        ):
            raise TransactionIntegrityError(
                'uninstall manifest count disagrees with the bundle proof'
            )


def read_uninstall_transaction() -> UninstallTransaction | None:
    """Read and integrity-check the external transaction journal."""
    try:
        path = uninstall_journal_path()
    except Exception as exc:  # noqa: BLE001 - unsafe control roots fail closed
        raise TransactionIntegrityError(
            f'cannot resolve uninstall journal: {exception_text.reason(exc)}',
        ) from exc
    try:
        from daecore.private_files import read_control_bytes

        raw = read_control_bytes(path, max_bytes=4 * 1024 * 1024)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise TransactionIntegrityError(
            f'cannot read uninstall journal: {exception_text.reason(exc)}',
        ) from exc
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise TransactionIntegrityError('uninstall journal is not valid JSON') from exc
    return _record_from_dict(value)


def begin_uninstall_transaction(intent: dict[str, Any]) -> UninstallTransaction:
    """Durably stage a prepared transaction without applying mutations."""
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
    # Reject an incomplete current intent before it becomes the durable
    # admission barrier. Writing first and discovering the defect on the next
    # read strands every command behind a journal no product path can resume.
    _validate_record_semantics(record)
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


def _publish_transition(
    transaction_id: str,
    *,
    phase: str | None = None,
    disposition: str | None = None,
    last_error: str | None = None,
    completed_steps: tuple[str, ...] | None = None,
) -> UninstallTransaction:
    current = _load_matching(transaction_id)
    if current.phase == 'complete':
        # A verified terminal disposition is final; a late report cannot reopen it.
        raise UninstallTransactionError('a finished uninstall transaction cannot change')
    updated = replace(
        current,
        phase=phase if phase is not None else current.phase,
        disposition=(
            disposition if disposition is not None else current.disposition
        ),
        last_error=last_error,
        completed_steps=(
            completed_steps
            if completed_steps is not None
            else current.completed_steps
        ),
        updated_at=utc_now().isoformat(),
    )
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
    current = _load_matching(transaction_id)
    completed = current.completed_steps
    if step not in completed:
        completed = (*completed, step)
    return _publish_transition(
        transaction_id,
        phase='applying',
        disposition='recovery_required',
        completed_steps=completed,
    )


def complete_uninstall_transaction(
    transaction_id: str,
    *,
    disposition: str,
) -> UninstallTransaction:
    """Publish a terminal verified disposition."""
    if disposition not in _TERMINAL_DISPOSITIONS:
        raise ValueError(f'invalid uninstall disposition {disposition!r}')
    current = _load_matching(transaction_id)
    if disposition not in _expected_terminal_dispositions(current):
        raise ValueError(
            f'uninstall disposition {disposition!r} does not match the committed intent',
        )
    return _publish_transition(
        transaction_id,
        phase='complete',
        disposition=disposition,
        last_error=None,
    )


def fail_uninstall_transaction(
    transaction_id: str,
    *,
    reason: str,
) -> UninstallTransaction:
    """Keep a committed transaction recoverable after a failed attempt."""
    return _publish_transition(
        transaction_id,
        phase='recovery_failed',
        disposition='recovery_required',
        last_error=reason[:2048],
    )


__all__ = [
    'JOURNAL_SCHEMA_VERSION',
    'TransactionIntegrityError',
    'UninstallTransaction',
    'UninstallTransactionError',
    'begin_uninstall_transaction',
    'commit_uninstall_transaction',
    'complete_uninstall_transaction',
    'fail_uninstall_transaction',
    'mark_uninstall_step',
    'read_uninstall_transaction',
    'uninstall_journal_path',
]
