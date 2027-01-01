"""Crash-safe workspace membership transaction over the configuration authority.

One intake performs two durable writes that must never diverge: the
workspace's stanza in ``<home>/daecore.toml`` and its entry in the
machine-owned registry. A journal (``<home>/config-transaction.json``)
brackets the pair so a crash at any byte boundary leaves a state recovery
can converge — either both writes complete or the authority reverts to its
exact preimage bytes. Recovery runs wherever an inconsistent pair would
otherwise be observed: at the next intake, at daemon boot, and under
doctor.

Lock order is fixed: the registry writer lock (outer) then the authority
config lock, both user-wide and outside the removable home, so concurrent
intakes serialize and neither file is read-modify-written against a torn
peer.
"""
from __future__ import annotations

import base64
import hashlib
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from daecore.workspace import registry as workspace_registry
from daecore.workspace.journals import JournalFormat, entry_from_payload, entry_payload

SCHEMA_VERSION = 4
_JOURNAL = JournalFormat('intake', SCHEMA_VERSION, frozenset({
    'schema_version',
    'transaction_id',
    'phase',
    'workspace_id',
    'entry',
    'descriptor',
    'authority_existed',
    'authority_preimage_sha256',
    'authority_preimage_b64',
    'authority_postimage_sha256',
    'authority_postimage_b64',
    'registry_preimage_signature',
}))
_LOCK_TIMEOUT_SECONDS = 10.0
_LOCK_POLL_SECONDS = 0.05


def config_transaction_path() -> Path:
    from daecore.paths import home

    return home() / 'config-transaction.json'


def authority_config_lock_path() -> Path:
    """User-wide authority writer lock, outside the removable home."""
    from daecore.lifecycle_gate import lifecycle_state_dir

    return lifecycle_state_dir() / 'authority-config.lock'


@contextmanager
def _authority_config_lock():
    from daecore.held_lock import acquire_held_lock

    deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
    lock = acquire_held_lock(authority_config_lock_path())
    while lock is None and time.monotonic() < deadline:
        time.sleep(_LOCK_POLL_SECONDS)
        lock = acquire_held_lock(authority_config_lock_path())
    if lock is None:
        raise TimeoutError(
            'timed out waiting for the configuration authority writer lock'
        )
    try:
        yield
    finally:
        lock.release()


@contextmanager
def configuration_writer_locks(*, recover: bool = False):
    """Hold the sole lock order for registry/authority coordinated writes."""
    with workspace_registry.registry_writer_lock(), _authority_config_lock():
        if recover:
            outcome = _recover_locked()
            if outcome.status == 'corrupt':
                raise ValueError(f'configuration recovery is required: {outcome.detail}')
        yield


@contextmanager
def configuration_change(*, recover: bool = False):
    """The writer locks, held with the authority to change the configuration."""
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ), configuration_writer_locks(recover=recover):
        yield


def require_no_journal() -> None:
    """Refuse a removal while an earlier change still has to finish."""
    from daecore import file_probe

    if file_probe.path_exists(config_transaction_path()):
        raise OSError('an earlier workspace change needs recovery before removal')


def settle_earlier_change(before: str) -> None:
    """Finish or undo an interrupted change, under the locks the next one already holds: releasing them between the
    two would let another process start a journal that this one then overwrites."""
    outcome = _recover_locked()
    if outcome.status == 'corrupt':
        raise OSError(
            f'{config_transaction_path()}: an earlier workspace change could not '
            f'be finished ({outcome.detail}); resolve it before {before}'
        )


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def keep_last_good(settings: bytes, registry) -> None:
    """Keep settings and a workspace list that fit together as the last good copy of each.

    Kept apart, a list that comes back could name a workspace whose section is gone, and the settings would not load.
    """
    from daecore.config import recovery_copy_path, update_recovery_copy

    update_recovery_copy(settings, recovery_copy_path())
    workspace_registry.keep_registry_copy(registry)


def read_if_present(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def run_intake_transaction(entry, *, expected_registry=None, compose_authority):
    """Append the workspace's stanza and register its entry as one unit.

    ``compose_authority(updated_registry)`` receives the registry as it will
    exist after registration and returns the complete new authority bytes,
    or ``None`` when no configuration write is needed (the stanza already
    exists). The callable must have validated the document it returns.

    Returns the updated registry. Crash windows between the two writes are
    journaled; :func:`recover_config_transaction` converges them.
    """
    with configuration_change():
        settle_earlier_change('absorbing')
        current = _expected(expected_registry)
        updated, entry = workspace_registry.project_registry_with_entry(current, entry)
        record = _publish(entry, current, updated, compose_authority)
        _finish_project(record, updated)
        return updated


def run_removal_transaction(entry, *, expected_registry, compose_authority, before_publish):
    """Remove one stanza/registration after its prepared corpus withdrawal commits.

    The caller's durable removing state owns retries before this pair starts.
    ``before_publish`` runs under configuration locks, after exact preimage
    validation and before either membership write. It must not perform model
    work or walk source trees.
    """
    with configuration_change():
        require_no_journal()
        current = _expected(expected_registry)
        if current.get(entry.workspace_id) != entry:
            raise ValueError('workspace changed before removal publication')
        updated = _without(current, entry.workspace_id)
        # Withdrawal still owns the generation lease. Its caller settles the
        # durable registry result as soon as it releases that lease.
        _publish(entry, current, updated, compose_authority, before_publish=before_publish)
        return updated


def _expected(expected_registry):
    current = workspace_registry.load_registry()
    if expected_registry is not None and current != expected_registry:
        raise ValueError(
            'workspace registry changed after action-plan resolution; '
            'refusing to overwrite concurrent operator state'
        )
    return current


def _without(registry, workspace_id: str):
    return replace(registry, workspaces=tuple(
        item for item in registry.workspaces if item.workspace_id != workspace_id
    ))


def _publish(entry, current, updated, compose_authority, *, before_publish=None) -> dict:
    """Write the settings and then the registry, journaled at every step. Returns the journal's last record."""
    from daecore._atomic_file import atomic_write_bytes
    from daecore.config import (
        authority_config_path,
        parse_authority_document,
        validate_authority_document,
    )
    from daecore.testing.crashpoints import crashpoint

    active_path = authority_config_path()
    preimage = read_if_present(active_path)
    composed = compose_authority(updated)
    new_payload = composed if composed is not None else preimage
    if new_payload is None:
        raise OSError(
            f'{active_path}: composer reported an existing stanza but '
            'the configuration authority is missing'
        )
    validate_authority_document(parse_authority_document(new_payload, source=active_path), updated)
    record = _prepared(entry, current, preimage, new_payload, removed=updated.get(entry.workspace_id) is None)
    _write_record(record)
    if before_publish is not None:
        before_publish()
    if composed is not None and not atomic_write_bytes(active_path, new_payload):
        config_transaction_path().unlink(missing_ok=True)
        raise OSError(f'could not write {active_path}')
    _write_record(record | {'phase': 'stanza_appended'})
    crashpoint('workspace-before-registry')
    workspace_registry.save_registry_unlocked(updated)
    crashpoint('workspace-registry-committed')
    record |= {'phase': 'registered'}
    _write_record(record)
    keep_last_good(new_payload, updated)
    return record


def _prepared(entry, current, preimage: bytes | None, postimage: bytes, *, removed: bool) -> dict:
    from daecore.workspace.project_links import ProjectDescriptor
    from daecore.workspace.project_membership import local_descriptor

    return {
        'descriptor': asdict(ProjectDescriptor.local(entry, None) if removed else local_descriptor(entry)),
        'schema_version': SCHEMA_VERSION,
        'transaction_id': uuid.uuid4().hex,
        'phase': 'prepared',
        'workspace_id': entry.workspace_id,
        # Null is a desired absence, not a malformed intake entry.
        'entry': None if removed else entry_payload(entry),
        'authority_existed': preimage is not None,
        'authority_preimage_sha256': None if preimage is None else _sha256(preimage),
        'authority_preimage_b64': None if preimage is None else base64.b64encode(preimage).decode('ascii'),
        'authority_postimage_sha256': _sha256(postimage),
        'authority_postimage_b64': base64.b64encode(postimage).decode('ascii'),
        'registry_preimage_signature': current.signature(),
    }


def _write_record(record: dict) -> None:
    _JOURNAL.write(config_transaction_path(), record)


def _finish_project(record: dict, registry) -> None:
    from daecore.config import (
        authority_config_path,
        config_from_authority,
        parse_authority_document,
    )
    from daecore.workspace.project_links import ProjectDescriptor
    from daecore.workspace.project_membership import apply_project

    descriptor = ProjectDescriptor(**record['descriptor'])
    if descriptor.original_id != record['workspace_id']:
        raise ValueError('workspace journal names a different project descriptor')
    payload = base64.b64decode(record['authority_postimage_b64'], validate=True)
    if _sha256(payload) != record['authority_postimage_sha256']:
        raise ValueError('the configuration journal postimage changed')
    config = config_from_authority(parse_authority_document(payload, source=authority_config_path()),
                                   registry=registry)
    apply_project(registry, descriptor, removed=record['entry'] is None, config=config)
    config_transaction_path().unlink(missing_ok=True)


@dataclass(frozen=True)
class RecoveryOutcome:
    status: str  # 'none' | 'completed' | 'reverted' | 'released' | 'corrupt'
    detail: str = ''


def recover_config_transaction() -> RecoveryOutcome:
    """Recover one transaction while holding both configuration writer locks."""
    with configuration_change():
        return _recover_locked()


def _recover_locked() -> RecoveryOutcome:
    """Converge a crashed intake so stanza and registry never diverge, or say why only a person can."""
    try:
        record = _JOURNAL.read(config_transaction_path())
    except (OSError, ValueError) as exc:
        return RecoveryOutcome('corrupt', str(exc))
    if record is None:
        return RecoveryOutcome('none')
    try:
        return _Interrupted.found(record).converge()
    except _Unresolved as exc:
        return RecoveryOutcome('corrupt', str(exc))


class _Unresolved(Exception):
    """What is on disk fits neither side of the change, so recovery leaves it alone."""


@contextmanager
def _unresolved(*causes: type[Exception], because: str = ''):
    try:
        yield
    except causes as exc:
        raise _Unresolved(f'{because}{exc}') from exc


@dataclass(frozen=True)
class _Interrupted:
    """A change whose journal is still there, beside the settings file as it is now."""

    record: dict
    active_path: Path
    settings: bytes | None

    @classmethod
    def found(cls, record: dict) -> _Interrupted:
        from daecore.config import authority_config_path

        active_path = authority_config_path()
        return cls(record, active_path, read_if_present(active_path))

    def converge(self) -> RecoveryOutcome:
        phase = self.record['phase']
        if phase == 'prepared':
            # The crash fell on one side of the settings write: adopt what landed, or drop the journal.
            return self._finish_membership() if self._settings_landed() else self._release_unwritten()
        if phase == 'stanza_appended':
            if not self._settings_landed():
                raise _Unresolved('configuration authority changed after the stanza write')
            return self._finish_membership()
        if phase == 'registered':
            return self._release_registered()
        raise _Unresolved(f'unknown intake journal phase {phase!r}')

    def _settings_landed(self) -> bool:
        return self.settings is not None and _sha256(self.settings) == self.record['authority_postimage_sha256']

    def _release_unwritten(self) -> RecoveryOutcome:
        """The settings write never landed, so nothing durable happened."""
        before = self.record['authority_preimage_sha256'] if self.record['authority_existed'] else None
        if (None if self.settings is None else _sha256(self.settings)) != before:
            raise _Unresolved('configuration authority differs from both transaction images')
        config_transaction_path().unlink(missing_ok=True)
        return RecoveryOutcome('released', 'authority write never landed')

    def _finish_membership(self) -> RecoveryOutcome:
        """The settings landed. Complete the registry unless someone else changed it, which reverts the settings."""
        with _unresolved(OSError, ValueError, because='registry unreadable: '):
            registry = workspace_registry.load_registry()
        entry, document = self._postimage()
        workspace_id = self.record['workspace_id']
        registered = registry.get(workspace_id)
        if (registered is None) == (entry is None):
            if entry is not None and not workspace_registry.workspace_entries_equivalent(registered, entry):
                raise _Unresolved('registry entry differs from the journaled intake entry')
            self._keep_as_recovery_copy(document, registry)
            _finish_project(self.record, registry)
            return RecoveryOutcome('completed', 'membership already published')
        if registry.signature() != self.record['registry_preimage_signature']:
            self._revert_settings(registry)
            return RecoveryOutcome('reverted', f'stanza reverted: {workspace_id}')
        updated = (_without(registry, workspace_id) if entry is None else
                   workspace_registry.project_registry_with_entry(registry, entry)[0])
        self._register(document, updated)
        _finish_project(self.record, updated)
        return RecoveryOutcome('completed', f'membership completed: {workspace_id}')

    def _postimage(self):
        """The entry the change registers, None for a removal, and the settings it wrote."""
        from daecore.config import parse_authority_document

        with _unresolved(KeyError, TypeError, ValueError, because='journal postimage is invalid: '):
            entry = self._entry()
            workspace_id = self.record['workspace_id']
            if not isinstance(workspace_id, str) or not workspace_id:
                raise ValueError('journal workspace identity is absent')
            if entry is not None and entry.workspace_id != workspace_id:
                raise ValueError('journal workspace identity differs from its entry')
            return entry, parse_authority_document(self.settings, source=self.active_path)

    def _entry(self):
        payload = self.record['entry']
        return None if payload is None else entry_from_payload(payload)

    def _keep_as_recovery_copy(self, document, registry) -> None:
        from daecore.config import AuthorityConfigError, validate_authority_document

        with _unresolved(AuthorityConfigError, OSError):
            validate_authority_document(document, registry)
            keep_last_good(self.settings, registry)

    def _register(self, document, updated) -> None:
        from daecore.config import validate_authority_document

        with _unresolved(OSError, ValueError):
            validate_authority_document(document, updated)
            workspace_registry.save_registry_unlocked(updated)
            _write_record(self.record | {'phase': 'registered'})
            keep_last_good(self.settings, updated)

    def _revert_settings(self, registry) -> None:
        """Someone else changed the registry and this entry is not in it: put back the settings' exact bytes."""
        from daecore._atomic_file import atomic_write_bytes
        from daecore.config import recovery_copy_path

        if self.record['authority_existed']:
            preimage = self._preimage(registry)
            if not atomic_write_bytes(self.active_path, preimage):
                raise _Unresolved(f'could not revert {self.active_path}')
            with _unresolved(OSError):
                keep_last_good(preimage, registry)
        else:
            self.active_path.unlink(missing_ok=True)
            recovery_copy_path().unlink(missing_ok=True)
        config_transaction_path().unlink(missing_ok=True)

    def _preimage(self, registry) -> bytes:
        from daecore.config import parse_authority_document, validate_authority_document

        with _unresolved(KeyError, TypeError, ValueError, because='cannot safely revert the authority: '):
            preimage = base64.b64decode(self.record['authority_preimage_b64'], validate=True)
            if _sha256(preimage) != self.record['authority_preimage_sha256']:
                raise ValueError('preimage hash mismatch')
            validate_authority_document(parse_authority_document(preimage, source=self.active_path), registry)
            return preimage

    def _release_registered(self) -> RecoveryOutcome:
        """Both writes landed; only the recovery copy and the project's membership can still be owed."""
        with _unresolved(KeyError, OSError, TypeError, ValueError):
            registry = workspace_registry.load_registry()
            entry, registered = self._entry(), registry.get(self.record['workspace_id'])
            if entry is None and registered is not None:
                raise ValueError('removed phase still has a registry entry')
            if entry is not None and (registered is None or
                                      not workspace_registry.workspace_entries_equivalent(registered, entry)):
                raise ValueError('registered phase entry differs from the journaled intake entry')
            self._refresh_recovery_copy(registry)
        _finish_project(self.record, registry)
        return RecoveryOutcome('released', 'project membership is durable')

    def _refresh_recovery_copy(self, registry) -> None:
        """An edit made after both writes landed is newer state, not a conflict. It becomes the recovery copy only
        when valid; a broken edit keeps the last good copy."""
        from daecore.config import parse_authority_document, validate_authority_document

        if self.settings is None:
            return
        try:
            validate_authority_document(
                parse_authority_document(self.settings, source=self.active_path), registry)
        except ValueError:
            if self._settings_landed():
                raise
            return
        keep_last_good(self.settings, registry)


__all__ = [
    'RecoveryOutcome',
    'authority_config_lock_path',
    'config_transaction_path',
    'configuration_change',
    'configuration_writer_locks',
    'keep_last_good',
    'read_if_present',
    'recover_config_transaction',
    'require_no_journal',
    'run_intake_transaction',
    'run_removal_transaction',
    'settle_earlier_change',
]
