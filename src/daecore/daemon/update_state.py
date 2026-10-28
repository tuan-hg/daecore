"""The update state record.

Its paths, serialization, pending and restore helpers, and provenance comparison.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from daecore._atomic_file import atomic_write_bytes
from daecore.operation_files import sync_parent
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect

UPDATE_STATE_SCHEMA_VERSION = 1


class UpdateStateError(ValueError):
    """The sole persisted update-state record is malformed or unsupported."""


@dataclass(frozen=True)
class UpdateState:
    """Installed-source provenance plus passive notice timing.

    ``source_hash`` includes dirty local-tree bytes and is used only by an
    explicit update's exact no-op check. ``source_revision`` is the committed
    Git revision used by passive notices, so uncommitted edits are never
    advertised as a release.
    """

    source_kind: str
    installed_version: str
    runtime_target: str
    source_path: str | None = None
    source_hash: str | None = None
    source_revision: str | None = None
    checked_at: float | None = None
    latest_version: str | None = None
    latest_revision: str | None = None
    check_error: str | None = None
    human_notified_at: float | None = None
    human_notified_target: str | None = None


_UPDATE_STATE_FIELDS = frozenset({
    'schema_version',
    'source_kind',
    'installed_version',
    'runtime_target',
    'source_path',
    'source_hash',
    'source_revision',
    'checked_at',
    'latest_version',
    'latest_revision',
    'check_error',
    'human_notified_at',
    'human_notified_target',
})


def update_state_path(home: Path | None = None) -> Path:
    if home is None:
        from daecore.paths import home as daecore_home

        home = daecore_home()
    return home / 'update-state.json'


def pending_update_state_path(home: Path | None = None) -> Path:
    """Path of a staged candidate's uncommitted provenance.

    The update transaction captures it, restores it on rollback and clears it on commit.
    """
    if home is None:
        from daecore.paths import home as daecore_home

        home = daecore_home()
    return home / 'pending-update-state.json'


def relocation_state_change(source: Path, target: Path, runtimes: tuple[Path, ...]):
    """Rebind live runtime/source paths, preserving historical artifact evidence."""
    from daecore import file_probe
    from daecore.tree_copy import CopiedPathChange

    if file_probe.path_exists(pending_update_state_path(source), follow_symlinks=False):
        raise UpdateStateError('an unfinished update must finish before home relocation')
    state = read_update_state(update_state_path(source))
    if state is None:
        return None
    changes = {}
    runtime = Path(state.runtime_target)
    if runtime.is_relative_to(source):
        if runtime not in runtimes:
            raise UpdateStateError('update provenance names a runtime outside the verified relocation set')
        changes['runtime_target'] = str(target / runtime.relative_to(source))
    # Local origins are also the input to future updates and version polling.
    # Artifact origins are historical evidence and are never followed that way.
    if state.source_kind == 'local':
        local_source = Path(state.source_path)
        if local_source.is_relative_to(source):
            changes['source_path'] = str(target / local_source.relative_to(source))
    if not changes:
        return None
    moved = replace(state, **changes)
    return CopiedPathChange('update-state.json', contents=(
        json.dumps(update_state_payload(moved), sort_keys=True, indent=2) + '\n').encode('utf-8'))


def _optional_string(value: object, *, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise UpdateStateError(f'update state {field} must be a non-empty string or null')
    return value


def _optional_timestamp(value: object, *, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
        raise UpdateStateError(f'update state {field} must be a non-negative number or null')
    return float(value)


def _state_from_mapping(value: object) -> UpdateState:
    if not isinstance(value, dict) or set(value) != _UPDATE_STATE_FIELDS:
        raise UpdateStateError('update state has an unsupported shape')
    if value.get('schema_version') != UPDATE_STATE_SCHEMA_VERSION:
        raise UpdateStateError('update state schema is unsupported')
    source_kind = value.get('source_kind')
    if source_kind not in {'published', 'local', 'artifact'}:
        raise UpdateStateError('update state source_kind must be published, local or artifact')
    installed_version = _optional_string(
        value.get('installed_version'), field='installed_version',
    )
    runtime_target = _optional_string(value.get('runtime_target'), field='runtime_target')
    if installed_version is None or runtime_target is None:
        raise UpdateStateError(
            'update state installed_version and runtime_target are required'
        )
    state = UpdateState(
        source_kind=source_kind,
        installed_version=installed_version,
        runtime_target=runtime_target,
        source_path=_optional_string(value.get('source_path'), field='source_path'),
        source_hash=_optional_string(value.get('source_hash'), field='source_hash'),
        source_revision=_optional_string(
            value.get('source_revision'), field='source_revision',
        ),
        checked_at=_optional_timestamp(value.get('checked_at'), field='checked_at'),
        latest_version=_optional_string(
            value.get('latest_version'), field='latest_version',
        ),
        latest_revision=_optional_string(
            value.get('latest_revision'), field='latest_revision',
        ),
        check_error=_optional_string(value.get('check_error'), field='check_error'),
        human_notified_at=_optional_timestamp(
            value.get('human_notified_at'), field='human_notified_at',
        ),
        human_notified_target=_optional_string(
            value.get('human_notified_target'), field='human_notified_target',
        ),
    )
    if source_kind in {'local', 'artifact'}:
        if state.source_path is None or state.source_hash is None:
            raise UpdateStateError(f'{source_kind} update state requires source_path and source_hash')
        if state.latest_version is not None:
            raise UpdateStateError(f'{source_kind} update state cannot carry latest_version')
        if source_kind == 'artifact' and (state.source_revision or state.latest_revision):
            raise UpdateStateError('artifact update state cannot carry source revisions')
    elif any((state.source_path, state.source_hash, state.source_revision, state.latest_revision)):
        raise UpdateStateError('published update state cannot carry local-source fields')
    return state


def _state_mapping(state: UpdateState) -> dict[str, object]:
    return {
        'schema_version': UPDATE_STATE_SCHEMA_VERSION,
        'source_kind': state.source_kind,
        'installed_version': state.installed_version,
        'runtime_target': state.runtime_target,
        'source_path': state.source_path,
        'source_hash': state.source_hash,
        'source_revision': state.source_revision,
        'checked_at': state.checked_at,
        'latest_version': state.latest_version,
        'latest_revision': state.latest_revision,
        'check_error': state.check_error,
        'human_notified_at': state.human_notified_at,
        'human_notified_target': state.human_notified_target,
    }


def update_state_payload(state: UpdateState) -> dict[str, object]:
    """Validated journal-safe representation of one update-state record."""
    payload = _state_mapping(state)
    _state_from_mapping(payload)
    return payload


def update_state_from_payload(payload: object) -> UpdateState:
    """Validate a journal/pending payload through the canonical state parser."""
    return _state_from_mapping(payload)


def read_update_state(path: Path | None = None) -> UpdateState | None:
    target = path or update_state_path()
    try:
        raw = target.read_text(encoding='utf-8')
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise UpdateStateError(f'update state is unreadable: {exc}') from exc
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise UpdateStateError(f'update state is invalid JSON: {exc}') from exc
    return _state_from_mapping(value)


def write_update_state(state: UpdateState, path: Path | None = None) -> None:
    """Atomically publish the one update-state record under config authority."""
    # Validate caller-constructed values through the same strict reader path.
    payload = _state_mapping(state)
    _state_from_mapping(payload)
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
        target = path or update_state_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded = (
            json.dumps(payload, sort_keys=True, separators=(',', ':')) + '\n'
        ).encode('utf-8')
        if not atomic_write_bytes(target, encoded):
            raise OSError(f'could not atomically publish {target}')


def read_pending_update_state(home: Path | None = None) -> UpdateState | None:
    return read_update_state(pending_update_state_path(home))


def write_pending_update_state(
    state: UpdateState, home: Path | None = None,
) -> None:
    write_update_state(state, pending_update_state_path(home))


def clear_pending_update_state(home: Path | None = None) -> None:
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        target = pending_update_state_path(home)
        try:
            target.unlink()
        except FileNotFoundError:
            return
        sync_parent(target)


def restore_update_state(
    state: UpdateState | None, home: Path | None = None,
) -> None:
    """Restore active update provenance during journal-led compensation."""
    if state is not None:
        write_update_state(state, update_state_path(home))
        return
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        target = update_state_path(home)
        try:
            target.unlink()
        except FileNotFoundError:
            return
        sync_parent(target)


def _provenance_key(state: UpdateState | None) -> tuple[object, ...] | None:
    if state is None:
        return None
    return (
        state.source_kind,
        state.installed_version,
        state.runtime_target,
        state.source_path,
        state.source_hash,
        state.source_revision,
    )


def same_update_provenance(
    left: UpdateState | None, right: UpdateState | None,
) -> bool:
    """Whether two receipts identify the same installed artifact and source."""
    return _provenance_key(left) == _provenance_key(right)


__all__ = [
    "UPDATE_STATE_SCHEMA_VERSION",
    "UpdateState",
    "UpdateStateError",
    "clear_pending_update_state",
    "pending_update_state_path",
    "read_pending_update_state",
    "read_update_state",
    "restore_update_state",
    "same_update_provenance",
    "update_state_from_payload",
    "update_state_path",
    "update_state_payload",
    "write_pending_update_state",
    "write_update_state",
]
