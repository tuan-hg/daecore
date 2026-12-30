"""What one uninstall was approved to do, as its record keeps it, and whether that was done."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from daecore import exception_text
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
    """Everything one uninstall approves, without the content of any file."""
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


def recorded_item(value: dict[str, Any]) -> UninstallItem:
    """One agent file as a record names it, without the outcome that was planned for it."""
    return UninstallItem(
        target_path=Path(value['target_path']),
        kind=value['kind'],
        sentinels=list(value['sentinels']),
        json_paths=list(value['json_paths']),
        md_section=value['md_section'],
        rationale=value['rationale'],
        reviewed_entry=value.get('reviewed_entry'),
    )


def _current_bytes(path: Path) -> bytes | None:
    from daecore.daemon.uninstall_transaction import UninstallTransactionError

    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise UninstallTransactionError(
            f'cannot read uninstall target {path}: {exception_text.reason(exc)}',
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
            item = recorded_item(value)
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
    'recorded_item',
    'verify_host_postimages',
    'verify_store_terminal_states',
]
