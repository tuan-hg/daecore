"""Durable crash recovery for uninstall and purge.

The journal lives in durable external lifecycle state, never inside a
removable Daecore home or a reboot-cleared runtime directory. It stores the approved intent, content hashes, and
idempotent completion markers, but never stores host-file payloads: those may
contain unrelated operator configuration or secrets.  Recovery recomputes a
host removal only while its current bytes still match the frozen preimage and
accepts the already-applied postimage; any third state fails closed.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any

from daecore._atomic_file import atomic_write_bytes
from daecore.daemon.lifecycle_gate import (
    LifecycleMode,
    acquire_host_config_lease,
    acquire_lifecycle_lease,
    lifecycle_state_dir,
)
from daecore.time_utils import utc_now

JOURNAL_SCHEMA_VERSION = 2
"""Schema written today. Uninstall is installation-wide, so the intent no
longer carries a scope or a system-removal flag."""
INSTALL_TRANSACTION_ENV_VAR = 'DAECORE_INSTALL_TRANSACTION_ID'
_RECOVERABLE_PHASES = {'committed', 'applying', 'verifying', 'recovery_failed'}
_TERMINAL_DISPOSITIONS = {
    'rolled_back',
    'uninstalled',
    'purged',
}


class UninstallTransactionError(RuntimeError):
    """Base durable-uninstall transaction failure."""


class TransactionIntegrityError(UninstallTransactionError):
    """The journal cannot be trusted or no longer matches its intent hash."""


class RecoveryStatus(str, Enum):
    NONE = 'none'
    PENDING = 'pending'
    ROLLED_BACK = 'rolled_back'
    UNINSTALLED = 'uninstalled'
    FAILED = 'failed'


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


@dataclass(frozen=True)
class RecoveryResult:
    status: RecoveryStatus
    spawn_allowed: bool
    reason: str
    transaction_id: str | None = None
    disposition: str | None = None
    applied: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            'kind': 'daecore.lifecycle.uninstall-recovery',
            'status': self.status.value,
            'spawn_allowed': self.spawn_allowed,
            'reason': self.reason,
            'transaction_id': self.transaction_id,
            'disposition': self.disposition,
            'applied': self.applied,
        }


RecoveryExecutor = Callable[
    [UninstallTransaction, Callable[[str], None]],
    tuple[int, str],
]


def uninstall_journal_path() -> Path:
    """Return the external per-user uninstall transaction journal."""
    return lifecycle_state_dir() / 'uninstall-transaction.json'


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
    ).encode('utf-8')


def _intent_hash(intent: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_bytes(intent)).hexdigest()


def _fsync_parent(path: Path) -> None:
    """Best-effort directory sync after replace/unlink.

    Windows does not expose a portable directory-fsync handle through the
    stdlib, while POSIX does.  File content is always fsynced by
    ``atomic_write_bytes``; this final durability step is attempted wherever
    the platform permits it.
    """
    flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0)
    try:
        fd = os.open(path.parent, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _write_transaction(record: UninstallTransaction) -> None:
    path = uninstall_journal_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical_bytes(record.as_dict()) + b'\n'
    if not atomic_write_bytes(path, payload):
        raise UninstallTransactionError(
            f'could not durably publish uninstall transaction {path}',
        )
    _fsync_parent(path)


def _record_from_dict(value: Any) -> UninstallTransaction:
    if not isinstance(value, dict):
        raise TransactionIntegrityError('uninstall journal root is not an object')
    schema_version = value.get('schema_version')
    if schema_version != JOURNAL_SCHEMA_VERSION:
        raise TransactionIntegrityError('unsupported uninstall journal schema')
    intent = value.get('intent')
    if not isinstance(intent, dict):
        raise TransactionIntegrityError('uninstall journal intent is missing')
    plan_hash = value.get('plan_hash')
    if not isinstance(plan_hash, str) or plan_hash != _intent_hash(intent):
        raise TransactionIntegrityError('uninstall journal plan hash mismatch')
    transaction_id = value.get('transaction_id')
    phase = value.get('phase')
    created_at = value.get('created_at')
    updated_at = value.get('updated_at')
    completed = value.get('completed_steps')
    if not isinstance(transaction_id, str) or not transaction_id:
        raise TransactionIntegrityError('uninstall transaction id is invalid')
    if phase not in {'prepared', *_RECOVERABLE_PHASES, 'complete'}:
        raise TransactionIntegrityError('uninstall transaction phase is invalid')
    if not isinstance(created_at, str) or not isinstance(updated_at, str):
        raise TransactionIntegrityError('uninstall transaction timestamps are invalid')
    if not isinstance(completed, list) or not all(
        isinstance(step, str) and step for step in completed
    ):
        raise TransactionIntegrityError('uninstall completed-step ledger is invalid')
    disposition = value.get('disposition')
    last_error = value.get('last_error')
    if disposition is not None and not isinstance(disposition, str):
        raise TransactionIntegrityError('uninstall disposition is invalid')
    if last_error is not None and not isinstance(last_error, str):
        raise TransactionIntegrityError('uninstall recovery error is invalid')
    record = UninstallTransaction(
        schema_version=schema_version,
        transaction_id=transaction_id,
        plan_hash=plan_hash,
        phase=phase,
        intent=intent,
        completed_steps=tuple(completed),
        created_at=created_at,
        updated_at=updated_at,
        disposition=disposition,
        last_error=last_error,
    )
    _validate_record_semantics(record)
    return record


def _expected_terminal_dispositions(record: UninstallTransaction) -> set[str]:
    completed = 'purged' if bool(record.intent.get('purge')) else 'uninstalled'
    return {'rolled_back', completed}


def _validate_record_semantics(record: UninstallTransaction) -> None:
    """Reject phase/disposition combinations that could reopen startup."""
    purge = record.intent.get('purge')
    if not isinstance(purge, bool):
        raise TransactionIntegrityError('uninstall journal purge intent is invalid')
    if 'scope' in record.intent or 'system_removal' in record.intent:
        raise TransactionIntegrityError(
            'current uninstall journal contains retired scope fields'
        )
    store_targets = record.intent.get('store_targets')
    if not isinstance(store_targets, list):
        raise TransactionIntegrityError('uninstall journal store targets are invalid')
    for target in store_targets:
        if not isinstance(target, dict):
            raise TransactionIntegrityError('uninstall journal store target is invalid')
        logical = target.get('logical_path')
        physical = target.get('physical_path')
        terminal = target.get('terminal_state')
        if (
            not isinstance(logical, str)
            or not logical
            or not isinstance(physical, str)
            or not physical
            or terminal != 'absent'
            or not Path(physical).is_absolute()
        ):
            raise TransactionIntegrityError('uninstall journal store target is invalid')
    if not purge and store_targets:
        raise TransactionIntegrityError(
            'non-purge uninstall journal contains destructive store targets'
        )
    system_home_raw = record.intent.get('system_home')
    if not isinstance(system_home_raw, str) or not Path(system_home_raw).is_absolute():
        raise TransactionIntegrityError('uninstall journal system home is invalid')
    system_home = Path(system_home_raw)
    key_plan = record.intent.get('key_deletion')
    bundle_proof = record.intent.get('bundle_proof')
    if purge:
        if not isinstance(key_plan, dict):
            raise TransactionIntegrityError(
                'purge journal lacks its frozen key-deletion plan'
            )
        if bundle_proof is not None:
            raise TransactionIntegrityError(
                'purge journal carries a memory-preservation proof'
            )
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
        if key_plan is not None:
            raise TransactionIntegrityError(
                'non-purge journal contains a key-deletion plan'
            )
        if not isinstance(bundle_proof, dict):
            raise TransactionIntegrityError(
                'uninstall journal lacks its bundle-adoption proof'
            )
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
    if record.phase == 'prepared':
        if record.disposition != 'staged' or record.completed_steps:
            raise TransactionIntegrityError(
                'prepared uninstall journal disposition is invalid',
            )
        return
    if record.phase in _RECOVERABLE_PHASES:
        if record.disposition != 'recovery_required':
            raise TransactionIntegrityError(
                'recoverable uninstall journal disposition is invalid',
            )
        return
    if record.disposition not in _expected_terminal_dispositions(record):
        raise TransactionIntegrityError(
            'completed uninstall journal disposition is inconsistent with intent',
        )


def read_uninstall_transaction() -> UninstallTransaction | None:
    """Read and integrity-check the external transaction journal."""
    try:
        path = uninstall_journal_path()
    except Exception as exc:  # noqa: BLE001 - unsafe control roots fail closed
        raise TransactionIntegrityError(
            f'cannot resolve uninstall journal: {type(exc).__name__}: {exc}',
        ) from exc
    try:
        raw = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise TransactionIntegrityError(
            f'cannot read uninstall journal: {type(exc).__name__}: {exc}',
        ) from exc
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise TransactionIntegrityError('uninstall journal is not valid JSON') from exc
    return _record_from_dict(value)


def _host_descriptor(item: Any) -> dict[str, Any]:
    if item.planned_status in {'unresolved', 'error'}:
        raise ValueError(
            f'uninstall target {item.target_path} is not safely resolved',
        )
    if item.planned_status == 'removed':
        if item.kind == 'delete-file':
            postimage_exists = False
            postimage_hash = None
        else:
            if item.payload is None:
                raise ValueError(
                    f'resolved uninstall target {item.target_path} has no payload',
                )
            postimage_exists = True
            postimage_hash = hashlib.sha256(item.payload).hexdigest()
    else:
        postimage_exists = item.preimage_exists
        postimage_hash = item.preimage_hash
    return {
        'target_path': str(item.target_path.resolve(strict=False)),
        'kind': item.kind,
        'sentinels': list(item.sentinels),
        'json_paths': list(item.json_paths),
        'md_section': item.md_section,
        'sentinel_substring': item.sentinel_substring,
        'rationale': item.rationale,
        'planned_status': item.planned_status,
        'planned_detail': item.planned_detail,
        'preimage_exists': item.preimage_exists,
        'preimage_hash': item.preimage_hash,
        'postimage_exists': postimage_exists,
        'postimage_hash': postimage_hash,
    }


def build_uninstall_intent(
    *,
    items: list[Any],
    purge: bool,
    system_home: Path,
    home_id: str | None,
    manifest_version: str,
    manifest_created_at: str,
    record_count: int | None,
    key_deletion: dict[str, Any] | None = None,
    bundle_proof: dict[str, Any] | None = None,
    store_targets: tuple[tuple[Path, Path], ...] = (),
) -> dict[str, Any]:
    """Freeze one non-secret, recovery-sufficient uninstall intent."""
    if home_id is not None and not isinstance(home_id, str):
        raise ValueError('home_id must be a string or None')
    return {
        'purge': bool(purge),
        'system_home': str(system_home.resolve(strict=False)),
        'store_targets': [
            {
                'logical_path': str(Path(logical).resolve(strict=False)),
                'physical_path': str(Path(physical).resolve(strict=False)),
                'terminal_state': 'absent',
            }
            for logical, physical in store_targets
        ] if purge else [],
        'home_id': home_id,
        'key_deletion': key_deletion if purge else None,
        'bundle_proof': None if purge else bundle_proof,
        'manifest': {
            'version': str(manifest_version),
            'created_at': str(manifest_created_at),
            'record_count': record_count,
        },
        'host_items': [_host_descriptor(item) for item in items],
    }


def verify_store_terminal_states(intent: dict[str, Any]) -> tuple[bool, str]:
    """Verify every frozen physical store target reached its terminal state."""
    raw_targets = intent.get('store_targets')
    if not isinstance(raw_targets, list):
        return False, 'uninstall journal store targets are invalid'
    for target in raw_targets:
        if not isinstance(target, dict) or target.get('terminal_state') != 'absent':
            return False, 'uninstall journal store target is invalid'
        physical = target.get('physical_path')
        if not isinstance(physical, str) or not Path(physical).is_absolute():
            return False, 'uninstall journal store target is invalid'
        path = Path(physical)
        try:
            os.lstat(path)
        except FileNotFoundError:
            continue
        except OSError as exc:
            return False, (
                f'cannot verify physical store target {path}: '
                f'{type(exc).__name__}: {exc}'
            )
        return False, f'physical store target still exists: {path}'
    return True, 'physical store targets are absent'


def begin_uninstall_transaction(intent: dict[str, Any]) -> UninstallTransaction:
    """Durably stage a prepared transaction without applying mutations."""
    # Canonical encoding doubles as a strict serialisability check.
    _canonical_bytes(intent)
    now = utc_now().isoformat()
    record = UninstallTransaction(
        schema_version=JOURNAL_SCHEMA_VERSION,
        transaction_id=uuid.uuid4().hex,
        plan_hash=_intent_hash(intent),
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


def _descriptor_item(value: dict[str, Any]) -> Any:
    from daecore.setup.uninstall import UninstallItem

    try:
        return UninstallItem(
            target_path=Path(value['target_path']),
            kind=str(value['kind']),
            sentinels=list(value.get('sentinels') or ()),
            json_paths=list(value.get('json_paths') or ()),
            md_section=value.get('md_section'),
            sentinel_substring=value.get('sentinel_substring'),
            rationale=str(value.get('rationale') or ''),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise TransactionIntegrityError('invalid host item in uninstall journal') from exc


def _current_image(path: Path) -> tuple[bool, str | None]:
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return False, None
    except OSError as exc:
        raise UninstallTransactionError(
            f'cannot read recovery target {path}: {type(exc).__name__}: {exc}',
        ) from exc
    return True, hashlib.sha256(payload).hexdigest()


def _matches_image(
    exists: bool,
    digest: str | None,
    descriptor: dict[str, Any],
    prefix: str,
) -> bool:
    return (
        exists is descriptor.get(f'{prefix}_exists')
        and digest == descriptor.get(f'{prefix}_hash')
    )


def reconstruct_host_plan(intent: dict[str, Any]) -> list[Any]:
    """Rebuild the exact host plan by hash-only compare-and-swap.

    Preimage targets are deterministically replanned and their resulting
    postimage hash must equal the committed hash. Already-applied targets are
    represented as no-ops. A target in any other state is an operator edit or
    corruption and stops recovery without overwriting it.
    """
    from daecore.setup.uninstall import resolve_uninstall_plan

    raw_items = intent.get('host_items')
    if not isinstance(raw_items, list):
        raise TransactionIntegrityError('uninstall host intent is invalid')
    plan: list[Any] = []
    for value in raw_items:
        if not isinstance(value, dict):
            raise TransactionIntegrityError('uninstall host descriptor is invalid')
        item = _descriptor_item(value)
        exists, digest = _current_image(item.target_path)
        if _matches_image(exists, digest, value, 'postimage'):
            plan.append(replace(
                item,
                planned_status='noop',
                planned_detail='already matches committed uninstall postimage',
                preimage_exists=exists,
                preimage_hash=digest,
            ))
            continue
        if not _matches_image(exists, digest, value, 'preimage'):
            raise UninstallTransactionError(
                f'uninstall recovery target diverged: {item.target_path}',
            )
        resolved = resolve_uninstall_plan([item])[0]
        computed = _host_descriptor(resolved)
        if (
            computed['postimage_exists'] is not value.get('postimage_exists')
            or computed['postimage_hash'] != value.get('postimage_hash')
            or computed['planned_status'] != value.get('planned_status')
        ):
            raise TransactionIntegrityError(
                f'uninstall host action no longer reproduces committed intent: '
                f'{item.target_path}',
            )
        plan.append(resolved)
    return plan


def verify_host_postimages(intent: dict[str, Any]) -> tuple[bool, str]:
    """Verify every host target equals its frozen committed postimage."""
    raw_items = intent.get('host_items')
    if not isinstance(raw_items, list):
        return False, 'uninstall host intent is invalid'
    for value in raw_items:
        if not isinstance(value, dict):
            return False, 'uninstall host descriptor is invalid'
        path = Path(str(value.get('target_path') or ''))
        try:
            exists, digest = _current_image(path)
        except UninstallTransactionError as exc:
            return False, str(exc)
        if not _matches_image(exists, digest, value, 'postimage'):
            return False, f'uninstall host postcondition failed: {path}'
    return True, 'host postimages verified'


def _terminal_result(
    record: UninstallTransaction, *, applied: bool = False,
) -> RecoveryResult:
    if record.disposition in {'uninstalled', 'purged'}:
        return RecoveryResult(
            RecoveryStatus.UNINSTALLED,
            False,
            'Daecore is uninstalled; install must rebuild the home before startup',
            record.transaction_id,
            record.disposition,
            applied,
        )
    if record.disposition == 'rolled_back':
        return RecoveryResult(
            RecoveryStatus.ROLLED_BACK,
            True,
            'prepared uninstall staging was rolled back before mutation',
            record.transaction_id,
            record.disposition,
            applied,
        )
    raise TransactionIntegrityError(
        'completed uninstall journal has no current terminal disposition'
    )


def inspect_uninstall_transaction() -> RecoveryResult:
    """Return journal state without acquiring leases or changing anything."""
    try:
        record = read_uninstall_transaction()
    except TransactionIntegrityError as exc:
        return RecoveryResult(RecoveryStatus.FAILED, False, str(exc))
    if record is None:
        return RecoveryResult(
            RecoveryStatus.NONE,
            True,
            'no uninstall transaction is pending',
        )
    if record.phase == 'complete':
        return _terminal_result(record)
    if record.phase == 'prepared':
        return RecoveryResult(
            RecoveryStatus.PENDING,
            True,
            'uninstall staging is prepared but not committed',
            record.transaction_id,
            record.disposition,
        )
    return RecoveryResult(
        RecoveryStatus.PENDING,
        False,
        'a committed uninstall requires automatic recovery',
        record.transaction_id,
        record.disposition,
    )


def _default_executor(
    record: UninstallTransaction,
    checkpoint: Callable[[str], None],
) -> tuple[int, str]:
    # Local import prevents the daemon control module from importing the CLI
    # command graph until committed recovery actually needs to run.
    from daecore.cli.setup_commands import _recover_uninstall_transaction

    return _recover_uninstall_transaction(record, checkpoint)


def recover_uninstall_transaction(
    *,
    executor: RecoveryExecutor | None = None,
) -> RecoveryResult:
    """Rollback prepared staging or roll a committed plan forward.

    Recovery owns both the maintenance and host-writer leases and fences
    daemon startup. Every uninstall is installation-wide, so there is no
    lesser variant that could leave a daemon serving through convergence.
    """
    try:
        record = read_uninstall_transaction()
    except TransactionIntegrityError as exc:
        return RecoveryResult(
            RecoveryStatus.FAILED,
            False,
            str(exc),
        )
    if record is None:
        return RecoveryResult(
            RecoveryStatus.NONE,
            True,
            'no uninstall transaction is pending',
        )
    if record.phase == 'complete':
        return _terminal_result(record)

    lifecycle_lease = None
    host_lease = None
    operation_stack = None
    operation_context = None
    try:
        from contextlib import ExitStack

        from daecore.operations.contract import Initiator
        from daecore.operations.lease import acquire_operation_admission_lease
        from daecore.operations.runtime import operation_scope

        operation_stack = ExitStack()
        operation_context = operation_stack.enter_context(operation_scope(
            'daecore.cli.uninstall.system',
            initiator=Initiator.RECOVERY,
            trace_routine_lifecycle=False,
            trace_failures=False,
        ))
        lifecycle_attempt = acquire_lifecycle_lease(
            LifecycleMode.MAINTENANCE,
            operation='uninstall-recovery',
        )
        lifecycle_lease = lifecycle_attempt.lease
        if lifecycle_lease is None:
            return RecoveryResult(
                RecoveryStatus.PENDING,
                False,
                lifecycle_attempt.decision.reason,
                record.transaction_id,
                record.disposition,
            )
        host_attempt = acquire_host_config_lease(
            operation='uninstall-recovery',
        )
        host_lease = host_attempt.lease
        if host_lease is None:
            return RecoveryResult(
                RecoveryStatus.PENDING,
                False,
                host_attempt.decision.reason,
                record.transaction_id,
                record.disposition,
            )
        admission = acquire_operation_admission_lease(
            exclusive=True, timeout_sec=30.0,
        )
        if admission is None:
            return RecoveryResult(
                RecoveryStatus.PENDING,
                False,
                'active operations did not release admission for uninstall recovery',
                record.transaction_id,
                record.disposition,
            )
        operation_context.bind_admission_lease(admission)
        operation_context._set_offline_phase('cutover')

        # Another process may have completed the transaction while this one
        # waited for the lease. Re-read under authority before transitioning.
        record = _load_matching(record.transaction_id)
        if record.phase == 'complete':
            return _terminal_result(record)
        if record.phase == 'prepared':
            completed = complete_uninstall_transaction(
                record.transaction_id,
                disposition='rolled_back',
            )
            return _terminal_result(completed, applied=True)
        if record.phase not in _RECOVERABLE_PHASES:
            raise TransactionIntegrityError(
                f'cannot recover uninstall phase {record.phase!r}',
            )
        record = _publish_transition(
            record.transaction_id,
            phase='applying',
            disposition='recovery_required',
            last_error=None,
        )

        def checkpoint(step: str) -> None:
            mark_uninstall_step(record.transaction_id, step)

        run = executor or _default_executor
        rc, detail = run(record, checkpoint)
        if rc != 0:
            fail_uninstall_transaction(record.transaction_id, reason=detail)
            return RecoveryResult(
                RecoveryStatus.FAILED,
                False,
                detail,
                record.transaction_id,
                'recovery_required',
            )
        _publish_transition(
            record.transaction_id,
            phase='verifying',
            disposition='recovery_required',
        )
        disposition = 'purged' if bool(record.intent.get('purge')) else 'uninstalled'
        completed = complete_uninstall_transaction(
            record.transaction_id,
            disposition=disposition,
        )
        return _terminal_result(completed, applied=True)
    except Exception as exc:  # noqa: BLE001 - recovery must stay structured
        reason = f'{type(exc).__name__}: {exc}'
        try:
            if record.phase != 'prepared':
                fail_uninstall_transaction(record.transaction_id, reason=reason)
        except Exception:  # noqa: BLE001 - preserve the primary failure
            pass
        return RecoveryResult(
            RecoveryStatus.FAILED,
            False,
            reason,
            record.transaction_id,
            'recovery_required',
        )
    finally:
        if operation_stack is not None:
            operation_stack.close()
        if host_lease is not None:
            host_lease.release()
        if lifecycle_lease is not None:
            lifecycle_lease.release()


def completed_uninstall_allows_install_start(
    transaction_id: str | None,
    *,
    require_home: Path,
) -> bool:
    """True only for the rebuilt home and exact completed uninstall named.

    This is an install-scoped exception to the durable spawn fence, not a
    generic override.  The journal remains authoritative until live readiness
    succeeds; the child daemon receives only the matching transaction id and
    consumes it before entering its long-lived process environment.
    """
    if not transaction_id or not transaction_id.strip():
        return False
    try:
        record = read_uninstall_transaction()
    except TransactionIntegrityError:
        return False
    return bool(
        record is not None
        and record.transaction_id == transaction_id
        and record.phase == 'complete'
        and record.disposition in {'uninstalled', 'purged'}
        and require_home.is_dir()
    )


def clear_completed_uninstall(
    *,
    transaction_id: str,
    require_home: Path,
) -> bool:
    """Clear one exact tombstone after install has proved live readiness.

    Both external writer leases are acquired for the compare-and-unlink so a
    concurrent uninstall cannot replace the journal between validation and
    removal.
    """
    lifecycle_attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation='install-finalize',
    )
    lifecycle_lease = lifecycle_attempt.lease
    if lifecycle_lease is None:
        return False
    try:
        host_attempt = acquire_host_config_lease(operation='install-finalize')
        host_lease = host_attempt.lease
        if host_lease is None:
            return False
        try:
            if not completed_uninstall_allows_install_start(
                transaction_id,
                require_home=require_home,
            ):
                return False
            path = uninstall_journal_path()
            try:
                path.unlink()
            except OSError:
                return False
            _fsync_parent(path)
            return True
        finally:
            host_lease.release()
    finally:
        lifecycle_lease.release()


__all__ = [
    'JOURNAL_SCHEMA_VERSION',
    'INSTALL_TRANSACTION_ENV_VAR',
    'RecoveryResult',
    'RecoveryStatus',
    'TransactionIntegrityError',
    'UninstallTransaction',
    'UninstallTransactionError',
    'begin_uninstall_transaction',
    'build_uninstall_intent',
    'clear_completed_uninstall',
    'completed_uninstall_allows_install_start',
    'commit_uninstall_transaction',
    'complete_uninstall_transaction',
    'fail_uninstall_transaction',
    'inspect_uninstall_transaction',
    'mark_uninstall_step',
    'read_uninstall_transaction',
    'reconstruct_host_plan',
    'recover_uninstall_transaction',
    'uninstall_journal_path',
    'verify_store_terminal_states',
    'verify_host_postimages',
]
