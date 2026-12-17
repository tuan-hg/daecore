"""When a connected memory folder counts as gone, by the workspace rule.

An agent app's memory folder can vanish for good, and that must not fail every
sync, yet an unplugged drive must never cost anyone their memory. So a confirmed
absence starts the workspace countdown, an outage neither starts nor clears it,
and a folder leaves only when a fresh look still proves it absent after the
wait. Losing this record only restarts a countdown, so a damaged one reads as
empty instead of refusing.
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from daecore.paths import home
from daecore.workspace.identity import root_key

FOLDERS_FILENAME = 'native-folders.json'
FOLDERS_SCHEMA_VERSION = 1

_FOLDERS_WRITE_LOCK = threading.RLock()


@dataclass(frozen=True)
class FolderAbsence:
    """A folder proved absent while the storage that held it is still there."""

    leaves_at: float
    # The wait is over and this pass proved the absence again.
    expired: bool = False
    # Where the folder really lived, when a link led there: its records name
    # that place, and the link no longer resolves to it.
    root: str = ''


@dataclass(frozen=True)
class FolderState:
    identity: str = ''
    missing_since: float = 0.0
    root: str = ''


@dataclass(frozen=True)
class _FolderProbe:
    workspace_id: str
    root_path: str
    root_identity: str


def folders_path() -> Path:
    return home() / FOLDERS_FILENAME


def read_folder_states() -> dict[str, FolderState]:
    try:
        payload = json.loads(folders_path().read_bytes())
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict) or payload.get('schema_version') != FOLDERS_SCHEMA_VERSION:
        return {}
    folders = payload.get('folders')
    if not isinstance(folders, dict):
        return {}
    states = {}
    for key, row in folders.items():
        identity = row.get('identity') if isinstance(row, dict) else None
        missing_since = row.get('missing_since') if isinstance(row, dict) else None
        root = row.get('root') if isinstance(row, dict) else None
        if (not isinstance(identity, str) or not isinstance(root, str)
                or type(missing_since) not in {int, float} or missing_since < 0):
            return {}
        states[key] = FolderState(identity, float(missing_since), root)
    return states


def _save_folder_states(states: dict[str, FolderState]) -> None:
    from daecore._atomic_file import atomic_write_bytes
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    payload = {
        'schema_version': FOLDERS_SCHEMA_VERSION,
        'folders': {
            key: {'identity': state.identity, 'missing_since': state.missing_since, 'root': state.root}
            for key, state in states.items()
        },
    }
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + '\n').encode('utf-8')
    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
        if not atomic_write_bytes(folders_path(), encoded):
            raise OSError(f'could not atomically publish native-memory folders at {folders_path()}')


def _seen(route: Any) -> Any:
    from daecore.workspace.filesystem import RootObservation, root_identity

    try:
        return RootObservation('present', str(route.path.resolve(strict=True)), root_identity(route.path))
    except OSError as exc:
        return RootObservation('inaccessible', str(route.path), detail=str(exc))


def settle_folders(routes: Sequence[Any], consents: dict[str, dict[str, Any]]) -> list[Any]:
    """One source's folders, each carrying what its absence now means.

    A folder that cannot be proved absent comes back untouched, so it stays an
    ordinary outage. An expired one comes back readable and empty, which is the
    fresh proof that lets reconciliation withdraw its records.
    """
    from daecore.memory.consent import state_write_guard
    from daecore.workspace.availability import (
        MISSING_GRACE_SECONDS,
        absence_expired,
        next_missing_since,
    )
    from daecore.workspace.filesystem import RootObservation, inspect_folder
    from daecore.workspace.probes import probe_workspaces

    known = read_folder_states()
    unread = [
        _FolderProbe(root_key(route.path), str(route.path), known.get(root_key(route.path), FolderState()).identity)
        for route in routes if not route.readable
    ]
    try:
        observed = probe_workspaces(unread, probe=inspect_folder) if unread else {}
    except Exception as exc:  # noqa: BLE001 - a failed probe is an outage, never absence
        observed = {
            probe.workspace_id: RootObservation('inaccessible', probe.root_path, detail=str(exc))
            for probe in unread
        }
    observed.update({root_key(route.path): _seen(route) for route in routes if route.readable})

    now = time.time()
    settled = []
    with state_write_guard(folders_path(), _FOLDERS_WRITE_LOCK):
        saved = read_folder_states()
        listed = {
            root_key(path)
            for entry in consents.values()
            if entry.get('enabled') is True
            for path in entry.get('source_paths') or ()
        }
        states = {key: state for key, state in saved.items() if key in listed}
        for route in routes:
            key = root_key(route.path)
            observation = observed[key]
            state = saved.get(key, FolderState())
            missing_since = next_missing_since(state.missing_since, observation, now=now)
            root = observation.path if observation.state == 'present' else state.root
            states[key] = FolderState(observation.identity or state.identity, missing_since, root)
            leaves_at = missing_since + MISSING_GRACE_SECONDS
            if absence_expired(missing_since, observation, now=now):
                route = replace(
                    route, absence=FolderAbsence(leaves_at, expired=True, root=root), files=(), blocked_files=(),
                    outside_links=(), readable=True, scan_complete=True, withdrawal_safe=True,
                )
            elif observation.state == 'missing':
                route = replace(route, absence=FolderAbsence(leaves_at, root=root), blocked_files=(), outside_links=())
            settled.append(route)
        if states != saved:
            _save_folder_states(states)
    return settled


def waiting_folders(paths: Iterable[str]) -> dict[str, float]:
    """When each of these folders leaves, for those counting down. Reads only."""
    from daecore.workspace.availability import MISSING_GRACE_SECONDS

    states = read_folder_states()
    since = {path: states.get(root_key(path), FolderState()).missing_since for path in paths}
    return {path: start + MISSING_GRACE_SECONDS for path, start in since.items() if start}


def leaving_note(path: object, leaves_at: float, *, exact: bool = False) -> str:
    """The one sentence every surface shows for a folder counting down: with the time as people
    read dates on a screen, or ``exact`` for --json."""
    from daecore import term
    from daecore.time_utils import calendar, shown_epoch

    when = shown_epoch(leaves_at, calendar()) if exact else term.format_when(leaves_at)
    return f'folder missing: {path}; its memory leaves after {when}'


__all__ = [
    'FOLDERS_FILENAME',
    'FOLDERS_SCHEMA_VERSION',
    'FolderAbsence',
    'FolderState',
    'folders_path',
    'leaving_note',
    'read_folder_states',
    'settle_folders',
    'waiting_folders',
]
