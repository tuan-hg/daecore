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
import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from daecore.workspace import registry as workspace_registry

SCHEMA_VERSION = 4
_RECORD_KEYS = frozenset({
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
})
_ENTRY_KEYS = frozenset({
    'workspace_id',
    'display_name',
    'root_path',
    'git_remote',
    'added_at',
    'disabled',
    'source_ref',
})
_OBSERVATION_KEYS = frozenset({'availability', 'missing_since', 'root_identity', 'availability_revision'})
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
            outcome = _recover_config_transaction_unlocked()
            if outcome.status == 'corrupt':
                raise ValueError(f'configuration recovery is required: {outcome.detail}')
        yield


def accept_active_authority(setup_hash: str) -> bool:
    """Keep the settings file setup just applied as the last accepted copy.

    A daemon that later starts on an invalid file then falls back to what setup
    applied rather than to an older copy. A file that has since changed to
    other setup values, or become missing or invalid, is left to the observer
    and status. False means the copy could not be written.
    """
    from daecore.config import (
        authority_config_path,
        parse_authority_document,
        recovery_copy_path,
        semantic_group_identities,
        update_recovery_copy,
        validate_authority_document,
    )

    try:
        with configuration_writer_locks():
            active = authority_config_path()
            try:
                payload = active.read_bytes()
                doc = parse_authority_document(payload, source=active)
                registry = workspace_registry.load_registry()
                validate_authority_document(doc, registry)
                applied = semantic_group_identities(doc, registry)['setup'] == setup_hash
            except (OSError, ValueError):
                return True
            if applied:
                update_recovery_copy(payload, recovery_copy_path())
    except (OSError, TimeoutError):
        return False
    return True


def _record_sha256(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != 'record_sha256'}
    canonical = json.dumps(body, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def _write_journal_record(
    path: Path,
    record: dict,
    *,
    schema_version: int,
    label: str,
    record_keys: frozenset[str],
) -> None:
    """Durably write one integrity-stamped workspace transaction record."""
    from daecore._atomic_file import atomic_write_bytes

    record = dict(record)
    record.pop('record_sha256', None)
    if set(record) != record_keys:
        raise ValueError(f'{label} journal fields do not match the current schema')
    if record.get('schema_version') != schema_version:
        raise ValueError(f'{label} journal has the wrong schema version')
    record['record_sha256'] = _record_sha256(record)
    payload = json.dumps(
        record, sort_keys=True, separators=(',', ':')
    ).encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    if not atomic_write_bytes(path, payload):
        raise OSError(f'could not persist the {label} journal at {path}')


def _read_journal_record(
    path: Path,
    *,
    schema_version: int,
    label: str,
    record_keys: frozenset[str],
) -> dict | None:
    """Read and authenticate one workspace transaction record."""
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return None
    record = json.loads(payload.decode('utf-8'))
    if not isinstance(record, dict):
        raise ValueError(f'{path}: {label} journal is not a record')
    if set(record) != record_keys | {'record_sha256'}:
        raise ValueError(
            f'{path}: {label} journal fields do not match the current schema'
        )
    if type(record.get('schema_version')) is not int or record['schema_version'] != schema_version:
        raise ValueError(f'{path}: unsupported {label} journal schema')
    if record.get('record_sha256') != _record_sha256(record):
        raise ValueError(f'{path}: {label} journal integrity check failed')
    return record


def _write_record(record: dict) -> None:
    _write_journal_record(
        config_transaction_path(),
        record,
        schema_version=SCHEMA_VERSION,
        label='intake',
        record_keys=_RECORD_KEYS,
    )


def _read_record() -> dict | None:
    return _read_journal_record(
        config_transaction_path(),
        schema_version=SCHEMA_VERSION,
        label='intake',
        record_keys=_RECORD_KEYS,
    )


def _entry_payload(entry) -> dict:
    return asdict(entry)


def _entry_from_payload(payload: dict):
    if (not isinstance(payload, dict) or not _ENTRY_KEYS <= set(payload)
            or set(payload) - (_ENTRY_KEYS | _OBSERVATION_KEYS)):
        raise ValueError('workspace journal entry fields do not match the current schema')
    for field in ('workspace_id', 'display_name', 'root_path', 'source_ref'):
        if not isinstance(payload.get(field), str) or not payload[field]:
            raise ValueError(f'workspace journal entry requires a non-empty {field}')
    if not isinstance(payload.get('added_at'), str):
        raise ValueError('workspace journal entry requires a string added_at')
    if payload.get('git_remote') is not None and not isinstance(
        payload['git_remote'], str,
    ):
        raise ValueError('workspace journal entry git_remote must be a string or null')
    if type(payload.get('disabled')) is not bool:
        raise ValueError('workspace journal entry disabled must be true or false')
    return workspace_registry.WorkspaceEntry(
        workspace_id=payload['workspace_id'],
        display_name=payload['display_name'],
        root_path=payload['root_path'],
        git_remote=payload.get('git_remote'),
        added_at=payload['added_at'],
        disabled=payload['disabled'],
        source_ref=payload['source_ref'],
        availability=payload.get('availability', 'available'),
        missing_since=payload.get('missing_since', 0.0),
        root_identity=payload.get('root_identity', ''),
        availability_revision=payload.get('availability_revision', 0),
    )


def _finish_project(record, registry):
    from daecore.workspace.project_links import ProjectDescriptor
    from daecore.workspace.project_membership import apply_project

    descriptor = ProjectDescriptor(**record['descriptor'])
    if descriptor.original_id != record['workspace_id']:
        raise ValueError('workspace journal names a different project descriptor')
    from daecore.config import (
        authority_config_path,
        config_from_authority,
        parse_authority_document,
    )

    payload = base64.b64decode(record['authority_postimage_b64'], validate=True)
    if _sha256(payload) != record['authority_postimage_sha256']:
        raise ValueError('the configuration journal postimage changed')
    config = config_from_authority(parse_authority_document(payload, source=authority_config_path()),
                                   registry=registry)
    apply_project(registry, descriptor, removed=record['entry'] is None, config=config)
    config_transaction_path().unlink(missing_ok=True)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def run_intake_transaction(entry, *, expected_registry=None, compose_authority):
    """Append the workspace's stanza and register its entry as one unit.

    ``compose_authority(updated_registry)`` receives the registry as it will
    exist after registration and returns the complete new authority bytes,
    or ``None`` when no configuration write is needed (the stanza already
    exists). The callable must have validated the document it returns.

    Returns the updated registry. Crash windows between the two writes are
    journaled; :func:`recover_config_transaction` converges them.
    """
    return _run_membership_transaction(
        entry, expected_registry=expected_registry, compose_authority=compose_authority,
    )


def run_removal_transaction(entry, *, expected_registry, compose_authority, before_publish):
    """Remove one stanza/registration after its prepared corpus withdrawal commits.

    The caller's durable removing state owns retries before this pair starts.
    ``before_publish`` runs under configuration locks, after exact preimage
    validation and before either membership write. It must not perform model
    work or walk source trees.
    """
    return _run_membership_transaction(
        entry, expected_registry=expected_registry, compose_authority=compose_authority,
        remove=True, before_publish=before_publish,
    )


def finish_unlisted_removal(workspace_id, *, expected_registry, preimage, postimage, before_publish) -> None:
    """Drop the settings section of a workspace the registry no longer names, after its corpus withdrawal commits.

    ``before_publish`` commits that withdrawal under the configuration locks. No journal is needed: whatever a crash
    leaves is still a leftover, and removing it again finishes.
    """
    from daecore import file_probe
    from daecore._atomic_file import atomic_write_bytes
    from daecore.config import (
        AuthorityConfigError,
        authority_config_path,
        parse_authority_document,
        recovery_copy_path,
        update_recovery_copy,
        validate_authority_document,
    )
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION, effect=Effect.MUTATE,
    ), configuration_writer_locks():
        if file_probe.path_exists(config_transaction_path()):
            raise OSError('an earlier workspace change needs recovery before removal')
        path, registry = authority_config_path(), workspace_registry.load_registry()
        if registry.get(workspace_id) is not None or registry != expected_registry or path.read_bytes() != preimage:
            raise ValueError('configuration changed after removal approval; review a new plan')
        before_publish()
        if postimage == preimage:
            return
        if not atomic_write_bytes(path, postimage):
            raise OSError(f'could not write {path}')
        try:
            validate_authority_document(parse_authority_document(postimage, source=path), registry)
        except AuthorityConfigError:
            return  # Another leftover's section keeps the file from loading, so it is no copy to fall back on.
        update_recovery_copy(postimage, recovery_copy_path())


def _run_membership_transaction(
    entry, *, expected_registry, compose_authority, remove=False, before_publish=None,
):
    from daecore.config import (
        authority_config_path,
        parse_authority_document,
        recovery_copy_path,
        update_recovery_copy,
        validate_authority_document,
    )
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        with configuration_writer_locks():
            # Recovery and preparation of the next transaction are one locked
            # operation. Releasing these locks between the two would let a
            # concurrent intake create a fresh journal that this process could
            # then overwrite.
            if remove:
                from daecore import file_probe

                if file_probe.path_exists(config_transaction_path()):
                    raise OSError('an earlier workspace change needs recovery before removal')
            outcome = _recover_config_transaction_unlocked()
            if outcome.status == 'corrupt':
                raise OSError(
                    f'{config_transaction_path()}: an earlier workspace change could not '
                    f'be finished ({outcome.detail}); resolve it before absorbing'
                )
            current = workspace_registry.load_registry()
            if expected_registry is not None and current != expected_registry:
                raise ValueError(
                    'workspace registry changed after action-plan resolution; '
                    'refusing to overwrite concurrent operator state'
                )
            workspace_id = entry.workspace_id
            if remove:
                if current.get(workspace_id) != entry:
                    raise ValueError('workspace changed before removal publication')
                updated = replace(current, workspaces=tuple(
                    item for item in current.workspaces if item.workspace_id != workspace_id
                ))
            else:
                updated, entry = workspace_registry.project_registry_with_entry(current, entry)
            active_path = authority_config_path()
            try:
                preimage: bytes | None = active_path.read_bytes()
            except FileNotFoundError:
                preimage = None
            composed = compose_authority(updated)
            if composed is None and preimage is None:
                raise OSError(
                    f'{active_path}: composer reported an existing stanza but '
                    'the configuration authority is missing'
                )
            new_payload = composed if composed is not None else preimage
            assert new_payload is not None
            doc = parse_authority_document(new_payload, source=active_path)
            validate_authority_document(doc, updated)
            from daecore._atomic_file import atomic_write_bytes
            from daecore.workspace.project_links import ProjectDescriptor
            from daecore.workspace.project_membership import local_descriptor

            descriptor = ProjectDescriptor.local(entry, None) if remove else local_descriptor(entry)
            record = {
                'descriptor': asdict(descriptor),
                'schema_version': SCHEMA_VERSION,
                'transaction_id': uuid.uuid4().hex,
                'phase': 'prepared',
                'workspace_id': workspace_id,
                # Null is a desired absence, not a malformed intake entry.
                'entry': None if remove else _entry_payload(entry),
                'authority_existed': preimage is not None,
                'authority_preimage_sha256': (
                    _sha256(preimage) if preimage is not None else None
                ),
                'authority_preimage_b64': (
                    base64.b64encode(preimage).decode('ascii')
                    if preimage is not None
                    else None
                ),
                'authority_postimage_sha256': _sha256(new_payload),
                'authority_postimage_b64': base64.b64encode(new_payload).decode('ascii'),
                'registry_preimage_signature': current.signature(),
            }
            _write_record(record)
            if before_publish is not None:
                before_publish()
            if composed is not None and not atomic_write_bytes(active_path, new_payload):
                config_transaction_path().unlink(missing_ok=True)
                raise OSError(f'could not write {active_path}')
            record['phase'] = 'stanza_appended'
            _write_record(record)
            from daecore.testing.crashpoints import crashpoint

            crashpoint('workspace-before-registry')
            workspace_registry.save_registry_unlocked(updated)
            crashpoint('workspace-registry-committed')
            record['phase'] = 'registered'
            _write_record(record)
            update_recovery_copy(new_payload, recovery_copy_path())
            # Withdrawal still owns the generation lease. Its caller settles the
            # durable registry result as soon as it releases that lease.
            if not remove:
                _finish_project(record, updated)
            return updated


def provision_authority(payload: bytes) -> None:
    """Create a fresh installation authority under the canonical writer locks.

    This is the no-workspace companion to intake: one atomic authority write,
    validated against the registry while both writer locks are held. Existing
    authored bytes are never replaced by provisioning.
    """
    from daecore.config import (
        authority_config_path,
        parse_authority_document,
        recovery_copy_path,
        update_recovery_copy,
        validate_authority_document,
    )
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        with configuration_writer_locks():
            outcome = _recover_config_transaction_unlocked()
            if outcome.status == 'corrupt':
                raise OSError(
                    f'{config_transaction_path()}: an earlier workspace change could not '
                    f'be finished ({outcome.detail}); resolve it before installing'
                )
            active = authority_config_path()
            try:
                current = active.read_bytes()
            except FileNotFoundError:
                current = None
            if current is not None:
                if current != payload:
                    raise ValueError(
                        'configuration authority changed after install approval'
                    )
                update_recovery_copy(payload, recovery_copy_path())
                return
            doc = parse_authority_document(payload, source=active)
            validate_authority_document(doc, workspace_registry.load_registry())
            from daecore._atomic_file import atomic_write_bytes

            active.parent.mkdir(parents=True, exist_ok=True)
            if not atomic_write_bytes(active, payload):
                raise OSError(f'could not create {active}')
            update_recovery_copy(payload, recovery_copy_path())


@dataclass(frozen=True)
class RecoveryOutcome:
    status: str  # 'none' | 'completed' | 'reverted' | 'released' | 'corrupt'
    detail: str = ''


def recover_config_transaction() -> RecoveryOutcome:
    """Recover one transaction while holding both configuration writer locks."""
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope
    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        with configuration_writer_locks():
            return _recover_config_transaction_unlocked()


def _recover_config_transaction_unlocked() -> RecoveryOutcome:
    """Converge a crashed intake so stanza and registry never diverge.

    - ``stanza_appended`` with the registry unchanged completes the
      registration; a drifted registry counts as registered only when it
      carries the exact journaled entry.
    - ``stanza_appended`` with a drifted registry (without the entry)
      reverts the authority to its exact preimage bytes — including a
      created file, which is removed.
    - ``prepared`` inspects which side of the authority write the crash
      fell on and either adopts the landed write or drops the journal.
    - ``registered`` means both writes landed; the journal is released.
    """
    try:
        record = _read_record()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return RecoveryOutcome('corrupt', str(exc))
    if record is None:
        return RecoveryOutcome('none')

    from daecore.config import (
        AuthorityConfigError,
        authority_config_path,
        parse_authority_document,
        recovery_copy_path,
        update_recovery_copy,
        validate_authority_document,
    )

    active_path = authority_config_path()
    try:
        current_payload: bytes | None = active_path.read_bytes()
    except FileNotFoundError:
        current_payload = None
    current_sha = _sha256(current_payload) if current_payload is not None else None

    phase = record.get('phase')
    if phase == 'prepared':
        if current_sha == record.get('authority_postimage_sha256'):
            record = dict(record)
            record['phase'] = 'stanza_appended'
            phase = 'stanza_appended'
        else:
            preimage_matches = (
                current_sha == record.get('authority_preimage_sha256')
                if record.get('authority_existed')
                else current_payload is None
            )
            if not preimage_matches:
                return RecoveryOutcome(
                    'corrupt',
                    'configuration authority differs from both transaction images',
                )
            # The authority write never landed; nothing durable happened.
            config_transaction_path().unlink(missing_ok=True)
            return RecoveryOutcome('released', 'authority write never landed')

    if phase == 'stanza_appended':
        if current_sha != record.get('authority_postimage_sha256'):
            return RecoveryOutcome(
                'corrupt',
                'configuration authority changed after the stanza write',
            )
        try:
            registry = workspace_registry.load_registry()
        except (OSError, ValueError) as exc:
            return RecoveryOutcome('corrupt', f'registry unreadable: {exc}')
        try:
            entry = _entry_from_payload(record['entry']) if record.get('entry') is not None else None
            workspace_id = record['workspace_id']
            if not isinstance(workspace_id, str) or not workspace_id:
                raise ValueError('journal workspace identity is absent')
            if entry is not None and entry.workspace_id != workspace_id:
                raise ValueError('journal workspace identity differs from its entry')
            assert current_payload is not None
            doc = parse_authority_document(current_payload, source=active_path)
        except (AssertionError, AuthorityConfigError, KeyError, TypeError, ValueError) as exc:
            return RecoveryOutcome('corrupt', f'journal postimage is invalid: {exc}')
        registered = registry.get(workspace_id)
        postimage_matches = registered is None if entry is None else registered is not None
        if postimage_matches:
            if entry is not None and not workspace_registry.workspace_entries_equivalent(registered, entry):
                return RecoveryOutcome(
                    'corrupt',
                    'registry entry differs from the journaled intake entry',
                )
            try:
                validate_authority_document(doc, registry)
                update_recovery_copy(current_payload, recovery_copy_path())
            except (AuthorityConfigError, OSError) as exc:
                return RecoveryOutcome('corrupt', str(exc))
            _finish_project(record, registry)
            return RecoveryOutcome('completed', 'membership already published')
        if registry.signature() == record.get('registry_preimage_signature'):
            if entry is None:
                updated = replace(registry, workspaces=tuple(
                    item for item in registry.workspaces if item.workspace_id != workspace_id
                ))
            else:
                updated, _ = workspace_registry.project_registry_with_entry(registry, entry)
            try:
                validate_authority_document(doc, updated)
                workspace_registry.save_registry_unlocked(updated)
                record = dict(record)
                record['phase'] = 'registered'
                _write_record(record)
                update_recovery_copy(current_payload, recovery_copy_path())
            except (AuthorityConfigError, OSError, ValueError) as exc:
                return RecoveryOutcome('corrupt', str(exc))
            _finish_project(record, updated)
            return RecoveryOutcome(
                'completed', f'membership completed: {workspace_id}',
            )
        # The registry moved under someone else's hands and the entry is not
        # in it: revert the authority to its exact preimage bytes.
        from daecore._atomic_file import atomic_write_bytes

        if record.get('authority_existed'):
            try:
                preimage = base64.b64decode(
                    record['authority_preimage_b64'], validate=True
                )
                if _sha256(preimage) != record.get('authority_preimage_sha256'):
                    raise ValueError('preimage hash mismatch')
                pre_doc = parse_authority_document(preimage, source=active_path)
                validate_authority_document(pre_doc, registry)
            except (AuthorityConfigError, KeyError, TypeError, ValueError) as exc:
                return RecoveryOutcome(
                    'corrupt', f'cannot safely revert the authority: {exc}'
                )
            if not atomic_write_bytes(active_path, preimage):
                return RecoveryOutcome('corrupt', f'could not revert {active_path}')
            try:
                update_recovery_copy(preimage, recovery_copy_path())
            except OSError as exc:
                return RecoveryOutcome('corrupt', str(exc))
        else:
            active_path.unlink(missing_ok=True)
            recovery_copy_path().unlink(missing_ok=True)
        config_transaction_path().unlink(missing_ok=True)
        return RecoveryOutcome(
            'reverted', f'stanza reverted: {workspace_id}',
        )

    if phase == 'registered':
        try:
            registry = workspace_registry.load_registry()
            entry = _entry_from_payload(record['entry']) if record.get('entry') is not None else None
            registered = registry.get(record['workspace_id'])
            if entry is None and registered is not None:
                raise ValueError('removed phase still has a registry entry')
            if entry is not None and (registered is None or not workspace_registry.workspace_entries_equivalent(registered, entry)):
                raise ValueError(
                    'registered phase entry differs from the journaled intake entry'
                )
            if current_sha == record.get('authority_postimage_sha256'):
                assert current_payload is not None
                doc = parse_authority_document(current_payload, source=active_path)
                validate_authority_document(doc, registry)
                update_recovery_copy(current_payload, recovery_copy_path())
            elif current_payload is not None:
                # Both writes landed before the operator edited the authority, so
                # the edit is newer state, not a conflict. It becomes the recovery
                # copy only when valid; a broken edit keeps the last good copy.
                try:
                    validate_authority_document(
                        parse_authority_document(current_payload, source=active_path), registry,
                    )
                except (AuthorityConfigError, ValueError):
                    pass
                else:
                    update_recovery_copy(current_payload, recovery_copy_path())
        except (AssertionError, AuthorityConfigError, KeyError, OSError, TypeError, ValueError) as exc:
            return RecoveryOutcome('corrupt', str(exc))
        _finish_project(record, registry)
        return RecoveryOutcome('released', 'project membership is durable')

    return RecoveryOutcome('corrupt', f'unknown intake journal phase {phase!r}')


def refresh_registered(entry, descriptor, accepted=()):
    from daecore.workspace.project_membership import apply_project
    from daecore.workspace.registry import load_registry

    with configuration_writer_locks(recover=True):
        registry = load_registry()
        if registry.get(entry.workspace_id) != entry:
            raise ValueError('the registered folder changed; review it again')
        apply_project(registry, descriptor, accepted=accepted)


def set_workspace_disabled(workspace_id: str, disabled: bool) -> workspace_registry.WorkspaceEntry:
    """Flip one registered workspace's availability and persist the registry.

    Returns the updated entry. Raises ValueError for an unknown workspace id.
    The flag is outside `Registry.signature()`, so the toggle never reads as a
    membership change to index or config identity.
    """
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        with configuration_writer_locks(recover=True):
            current = workspace_registry.load_registry()
            existing = current.get(workspace_id)
            if existing is None:
                raise ValueError(
                    f'workspace {workspace_id!r} is not registered'
                )
            if existing.availability == 'removing' and not existing.missing_since:
                raise ValueError('workspace removal is already in progress')
            if existing.disabled == disabled:
                return existing
            # Disable cancels expiry; enable cannot revive an old deadline.
            updated_entry = replace(
                existing, disabled=disabled, missing_since=0.0,
                availability_revision=existing.availability_revision + 1,
                availability=(
                    'missing' if existing.availability == 'removing'
                    else 'catchup' if not disabled and existing.availability == 'available'
                    else existing.availability
                ),
            )
            updated = workspace_registry.Registry(
                workspaces=tuple(
                    updated_entry if p.workspace_id == workspace_id else p
                    for p in current.workspaces
                ),
                registry_version=current.registry_version,
            )
            workspace_registry.save_registry_unlocked(updated)
    return updated_entry


def replace_workspace_if_current(
    expected: workspace_registry.WorkspaceEntry,
    replacement: workspace_registry.WorkspaceEntry,
    *, recover: bool = True,
) -> bool:
    """Publish one observed transition without overwriting an operator or another probe."""
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    if replacement.workspace_id != expected.workspace_id:
        raise ValueError('a workspace transition cannot change identity')
    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION, effect=Effect.MUTATE,
    ):
        with configuration_writer_locks(recover=recover):
            if not recover:
                from daecore import file_probe

                if file_probe.path_exists(config_transaction_path()):
                    return False
            registry = workspace_registry.load_registry()
            if registry.get(expected.workspace_id) != expected:
                return False
            workspace_registry.save_registry_unlocked(replace(registry, workspaces=tuple(
                replacement if entry.workspace_id == expected.workspace_id else entry
                for entry in registry.workspaces
            )))
    return True


__all__ = [
    'RecoveryOutcome',
    'authority_config_lock_path',
    'configuration_writer_locks',
    'config_transaction_path',
    'finish_unlisted_removal',
    'provision_authority',
    'recover_config_transaction',
    'replace_workspace_if_current',
    'run_intake_transaction',
    'run_removal_transaction',
    'set_workspace_disabled',
]
