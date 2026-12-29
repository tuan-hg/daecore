"""What one uninstall was approved to do, as its record keeps it, and whether that was done."""
from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore.relay_support import protocol
from daecore.setup.uninstall_types import UninstallItem


def _host_descriptor(item: Any) -> dict[str, Any]:
    if item.planned_status in {'unresolved', 'error'}:
        raise ValueError(
            f'uninstall target {item.target_path} is not safely resolved',
        )
    if item.planned_status == 'removed':
        if item.unlink:
            if item.payload is not None:
                raise ValueError(
                    f'resolved uninstall target {item.target_path} has two outcomes',
                )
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
        'rationale': item.rationale,
        'planned_status': item.planned_status,
        'planned_detail': item.planned_detail,
        'preimage_exists': item.preimage_exists,
        'preimage_hash': item.preimage_hash,
        'reviewed_entry': item.reviewed_entry,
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
                f'{exception_text.reason(exc)}'
            )
        return False, f'physical store target still exists: {path}'
    return True, 'physical store targets are absent'


def _descriptor_item(value: dict[str, Any]) -> Any:
    from daecore.daemon.uninstall_transaction import TransactionIntegrityError

    if 'reviewed_entry' not in value:
        raise TransactionIntegrityError('uninstall journal lacks the reviewed entry')
    reviewed = value['reviewed_entry']
    if reviewed is not None and (
        not protocol.is_lower_hex(reviewed, 64) or value.get('planned_status') != 'removed'
    ):
        raise TransactionIntegrityError('invalid reviewed entry in uninstall journal')
    try:
        return UninstallItem(
            target_path=Path(value['target_path']),
            kind=str(value['kind']),
            sentinels=list(value.get('sentinels') or ()),
            json_paths=list(value.get('json_paths') or ()),
            md_section=value.get('md_section'),
            rationale=str(value.get('rationale') or ''),
            reviewed_entry=reviewed,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise TransactionIntegrityError('invalid host item in uninstall journal') from exc


def _current_bytes(path: Path) -> bytes | None:
    from daecore.daemon.uninstall_transaction import UninstallTransactionError

    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise UninstallTransactionError(
            f'cannot read recovery target {path}: {exception_text.reason(exc)}',
        ) from exc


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
    represented as no-ops. A changed file other programs also write must
    still hold the approved entry or have nothing left to remove.
    """
    from daecore.daemon.uninstall_transaction import (
        TransactionIntegrityError,
        UninstallTransactionError,
    )
    from daecore.setup.hosts import shares_file
    from daecore.setup.uninstall import resolve_removal, resolve_uninstall_plan

    raw_items = intent.get('host_items')
    if not isinstance(raw_items, list):
        raise TransactionIntegrityError('uninstall host intent is invalid')
    plan: list[Any] = []
    for value in raw_items:
        if not isinstance(value, dict):
            raise TransactionIntegrityError('uninstall host descriptor is invalid')
        item = _descriptor_item(value)
        current = _current_bytes(item.target_path)
        exists, digest = current is not None, None if current is None else hashlib.sha256(current).hexdigest()
        if _matches_image(exists, digest, value, 'postimage'):
            plan.append(replace(
                item,
                planned_status='noop',
                planned_detail='already matches committed uninstall postimage',
                preimage_exists=exists,
                preimage_hash=digest,
                reviewed_entry=None,
            ))
            continue
        if not _matches_image(exists, digest, value, 'preimage'):
            latest = _latest_shared_removal(item, current)
            if latest is None:
                raise UninstallTransactionError(
                    f'uninstall recovery target diverged: {item.target_path}',
                )
            plan.append(latest)
            continue
        # An app can save a shared file again at any moment, so its removal is planned from the bytes just
        # compared with the journal; a second read could see that save and look like a broken journal.
        resolved = (resolve_removal(item, current) if current is not None and shares_file(item.kind)
                    else resolve_uninstall_plan([item])[0])
        computed = _host_descriptor(resolved)
        if (
            computed['postimage_exists'] is not value.get('postimage_exists')
            or computed['postimage_hash'] != value.get('postimage_hash')
            or computed['planned_status'] != value.get('planned_status')
            or computed['reviewed_entry'] != item.reviewed_entry
        ):
            raise TransactionIntegrityError(
                f'uninstall host action no longer reproduces committed intent: '
                f'{item.target_path}',
            )
        plan.append(resolved)
    return plan


def verify_host_postimages(intent: dict[str, Any]) -> tuple[bool, str]:
    """Verify every host target equals its frozen committed postimage, or holds none of Daecore's entry
    when other programs also write it."""
    from daecore.daemon.uninstall_transaction import UninstallTransactionError

    raw_items = intent.get('host_items')
    if not isinstance(raw_items, list):
        return False, 'uninstall host intent is invalid'
    for value in raw_items:
        if not isinstance(value, dict):
            return False, 'uninstall host descriptor is invalid'
        try:
            item = _descriptor_item(value)
            current = _current_bytes(item.target_path)
        except UninstallTransactionError as exc:
            return False, str(exc)
        digest = None if current is None else hashlib.sha256(current).hexdigest()
        if _matches_image(current is not None, digest, value, 'postimage'):
            continue
        latest = _latest_shared_removal(item, current)
        if latest is None or latest.planned_status != 'noop':
            return False, f'uninstall host postcondition failed: {item.target_path}'
    return True, 'host postimages verified'


def _latest_shared_removal(item: Any, current: bytes | None) -> Any | None:
    """Accept an already removed entry or the exact removal authorized by the journal."""
    from daecore.setup.hosts import shares_file
    from daecore.setup.merge.types import SetupError
    from daecore.setup.uninstall import recheck_removal

    if not shares_file(item.kind):
        return None
    try:
        return recheck_removal(item, current)
    except SetupError:
        return None


__all__ = [
    'build_uninstall_intent',
    'reconstruct_host_plan',
    'verify_host_postimages',
    'verify_store_terminal_states',
]
