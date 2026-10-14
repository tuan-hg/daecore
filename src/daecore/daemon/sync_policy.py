"""Durable operator policy for automatic local synchronization.

The daemon, native-memory importer, status, and CLI all read this one file.
Missing state is default-on without creating a home directory. Corrupt state
fails closed so an unreadable switch never starts background writes.
"""
from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from daecore import exception_text
from daecore._atomic_file import atomic_write_bytes
from daecore.paths import home

SYNC_POLICY_SCHEMA_VERSION = 1
_SYNC_POLICY_LOCK_TIMEOUT_SECONDS = 5.0
_SYNC_POLICY_WRITE_LOCK = threading.RLock()


class SyncPolicyError(RuntimeError):
    """The persisted automatic-sync policy cannot be trusted."""


@dataclass(frozen=True)
class SyncPolicy:
    automatic: bool
    source: str
    updated_at: str | None = None


@dataclass(frozen=True)
class SyncPolicyWrite:
    """One locked policy replacement and the exact state it replaced."""

    policy: SyncPolicy
    preimage: bytes | None
    previous: SyncPolicy | None
    previous_readable: bool


def sync_policy_path() -> Path:
    return home() / 'sync-policy.json'


def read_sync_policy() -> SyncPolicy:
    """Read the sole persisted policy; missing state defaults to automatic."""
    path = sync_policy_path()
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return SyncPolicy(automatic=True, source='default')
    except OSError as exc:
        raise SyncPolicyError(
            f'automatic-sync policy is unreadable at {path}: '
            f'{exception_text.reason(exc)}'
        ) from exc
    return _parse_policy_bytes(raw, path=path)


def replace_sync_policy(*, automatic: bool) -> SyncPolicyWrite:
    """Replace the policy and capture its exact preimage under one lock."""

    if type(automatic) is not bool:
        raise TypeError('automatic must be true or false')
    updated_at = datetime.now(UTC).isoformat()
    policy = SyncPolicy(
        automatic=automatic,
        source='operator',
        updated_at=updated_at,
    )
    path = sync_policy_path()
    with _sync_policy_write_guard():
        try:
            preimage = path.read_bytes()
        except FileNotFoundError:
            preimage = None
        except OSError as exc:
            raise SyncPolicyError(
                f'automatic-sync policy cannot be captured at {path}: '
                f'{exception_text.reason(exc)}'
            ) from exc
        if preimage is None:
            previous = SyncPolicy(automatic=True, source='default')
            previous_readable = True
        else:
            try:
                previous = _parse_policy_bytes(preimage, path=path)
                previous_readable = True
            except SyncPolicyError:
                previous = None
                previous_readable = False
        _publish_sync_policy_bytes(_policy_bytes(policy))
    return SyncPolicyWrite(
        policy=policy,
        preimage=preimage,
        previous=previous,
        previous_readable=previous_readable,
    )


def restore_sync_policy_preimage(
    preimage: bytes | None,
    *,
    expected_current: SyncPolicy | None = None,
) -> None:
    """Restore the exact policy bytes captured before an activation attempt."""
    path = sync_policy_path()
    with _sync_policy_write_guard():
        if expected_current is not None:
            try:
                current = path.read_bytes()
            except OSError as exc:
                raise SyncPolicyError(
                    'automatic-sync policy changed before rollback; '
                    'the newer operator choice was left unchanged'
                ) from exc
            if current != _policy_bytes(expected_current):
                raise SyncPolicyError(
                    'automatic-sync policy changed before rollback; '
                    'the newer operator choice was left unchanged'
                )
        if preimage is not None:
            _publish_sync_policy_bytes(preimage)
            return
        from daecore.operations.context import require_operation_authority
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.registry import INTERNAL_OPERATION_TYPES
        from daecore.operations.runtime import domain_authority_scope

        with domain_authority_scope(
            internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
            authority=Authority.CONFIGURATION,
            effect=Effect.MUTATE,
        ):
            require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                raise SyncPolicyError(
                    f'could not restore the absent automatic-sync policy at {path}: '
                    f'{exception_text.reason(exc)}'
                ) from exc


def _policy_bytes(policy: SyncPolicy) -> bytes:
    payload = {
        'schema_version': SYNC_POLICY_SCHEMA_VERSION,
        'automatic': policy.automatic,
        'updated_at': policy.updated_at,
    }
    return (
        json.dumps(payload, sort_keys=True, separators=(',', ':')) + '\n'
    ).encode('utf-8')


def _parse_policy_bytes(raw: bytes, *, path: Path) -> SyncPolicy:
    try:
        payload = json.loads(raw.decode('utf-8'))
        if not isinstance(payload, dict):
            raise TypeError('policy must be an object')
        if type(payload.get('schema_version')) is not int or payload['schema_version'] != SYNC_POLICY_SCHEMA_VERSION:
            raise ValueError('unsupported schema version')
        automatic = payload['automatic']
        if type(automatic) is not bool:
            raise TypeError('automatic must be true or false')
        updated_at = payload.get('updated_at')
        if updated_at is not None and not isinstance(updated_at, str):
            raise TypeError('updated_at must be a string or null')
    except (
        KeyError,
        TypeError,
        ValueError,
        RecursionError,
    ) as exc:
        raise SyncPolicyError(
            f'automatic-sync policy is unreadable at {path}: {exc}'
        ) from exc
    return SyncPolicy(
        automatic=automatic,
        source='operator',
        updated_at=updated_at,
    )


@contextmanager
def _sync_policy_write_guard():
    from daecore.held_lock import acquire_held_lock

    path = sync_policy_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SyncPolicyError(
            f'could not create automatic-sync policy directory {path.parent}: '
            f'{exception_text.reason(exc)}'
        ) from exc
    lock_path = path.with_suffix('.lock')
    with _SYNC_POLICY_WRITE_LOCK:
        deadline = time.monotonic() + _SYNC_POLICY_LOCK_TIMEOUT_SECONDS
        held = acquire_held_lock(lock_path)
        while held is None and time.monotonic() < deadline:
            time.sleep(0.01)
            held = acquire_held_lock(lock_path)
        if held is None:
            raise SyncPolicyError(
                f'timed out waiting for automatic-sync policy lock {lock_path}'
            )
        with held:
            yield


def _publish_sync_policy_bytes(encoded: bytes) -> None:
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    path = sync_policy_path()
    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SyncPolicyError(
                f'could not create automatic-sync policy directory {path.parent}: '
                f'{exception_text.reason(exc)}'
            ) from exc
        if not atomic_write_bytes(path, encoded):
            raise SyncPolicyError(f'could not persist automatic-sync policy at {path}')


__all__ = [
    'SYNC_POLICY_SCHEMA_VERSION',
    'SyncPolicy',
    'SyncPolicyError',
    'SyncPolicyWrite',
    'read_sync_policy',
    'replace_sync_policy',
    'restore_sync_policy_preimage',
    'sync_policy_path',
]
