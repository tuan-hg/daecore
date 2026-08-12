"""Durable operator policy for automatic local synchronization.

The daemon, native-memory importer, status, and CLI all read this one file.
Missing state is default-on without creating a home directory. Corrupt state
fails closed so an unreadable switch never starts background writes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from daecore._atomic_file import atomic_write_bytes
from daecore.paths import home

SYNC_POLICY_SCHEMA_VERSION = 1


class SyncPolicyError(RuntimeError):
    """The persisted automatic-sync policy cannot be trusted."""


@dataclass(frozen=True)
class SyncPolicy:
    automatic: bool
    source: str
    updated_at: str | None = None


def sync_policy_path() -> Path:
    return home() / 'sync-policy.json'


def read_sync_policy() -> SyncPolicy:
    """Read the sole persisted policy; missing state defaults to automatic."""
    path = sync_policy_path()
    try:
        raw = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return SyncPolicy(automatic=True, source='default')
    except OSError as exc:
        raise SyncPolicyError(
            f'automatic-sync policy is unreadable at {path}: '
            f'{type(exc).__name__}: {exc}'
        ) from exc
    try:
        payload = json.loads(raw)
        if payload.get('schema_version') != SYNC_POLICY_SCHEMA_VERSION:
            raise ValueError('unsupported schema version')
        automatic = payload['automatic']
        if type(automatic) is not bool:
            raise TypeError('automatic must be true or false')
        updated_at = payload.get('updated_at')
        if updated_at is not None and not isinstance(updated_at, str):
            raise TypeError('updated_at must be a string')
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SyncPolicyError(
            f'automatic-sync policy is unreadable at {path}: {exc}'
        ) from exc
    return SyncPolicy(
        automatic=automatic,
        source='operator',
        updated_at=updated_at,
    )


def write_sync_policy(*, automatic: bool) -> SyncPolicy:
    """Atomically persist the operator's automatic-sync choice."""
    if type(automatic) is not bool:
        raise TypeError('automatic must be true or false')
    path = sync_policy_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SyncPolicyError(
            f'could not create automatic-sync policy directory {path.parent}: '
            f'{type(exc).__name__}: {exc}'
        ) from exc
    updated_at = datetime.now(UTC).isoformat()
    payload = {
        'schema_version': SYNC_POLICY_SCHEMA_VERSION,
        'automatic': automatic,
        'updated_at': updated_at,
    }
    encoded = (
        json.dumps(payload, sort_keys=True, separators=(',', ':')) + '\n'
    ).encode('utf-8')
    if not atomic_write_bytes(path, encoded):
        raise SyncPolicyError(f'could not persist automatic-sync policy at {path}')
    return SyncPolicy(
        automatic=automatic,
        source='operator',
        updated_at=updated_at,
    )


__all__ = [
    'SYNC_POLICY_SCHEMA_VERSION',
    'SyncPolicy',
    'SyncPolicyError',
    'read_sync_policy',
    'sync_policy_path',
    'write_sync_policy',
]
