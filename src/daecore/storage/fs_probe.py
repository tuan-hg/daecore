"""Install-time guard for virtualized Daecore homes."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore.paths import home

ACK_FILENAME = 'fs_virtualization_acknowledged.json'


@dataclass(frozen=True)
class FsVirtualizationFinding:
    """A known virtualized filesystem under the Daecore home path."""

    kind: str
    path: Path
    detail: str
    action_hint: str


def detect_virtualized_path(path: Path) -> FsVirtualizationFinding | None:
    """Return a finding when ``path`` is under a known sync/virtual FS root."""
    resolved = path.expanduser()
    parts = [part.casefold() for part in resolved.parts]
    rendered = str(resolved)

    if any(part.startswith('onedrive') for part in parts):
        return FsVirtualizationFinding(
            kind='onedrive-cldflt',
            path=resolved,
            detail=(
                f'Daecore home {rendered} appears to be under OneDrive. '
                'On Windows this path is backed by cldflt.sys and can weaken '
                'atomic replace and mmap consistency guarantees.'
            ),
            action_hint=(
                'Move DAECORE_HOME to a local-only path with `daecore '
                'store relocate --to <path>`, or rerun install with '
                '--force-virtualized-fs after accepting data-loss risk.'
            ),
        )
    if any(part.startswith('dropbox') for part in parts):
        return FsVirtualizationFinding(
            kind='dropbox-fs',
            path=resolved,
            detail=(
                f'Daecore home {rendered} appears to be under Dropbox-backed '
                'filesystem virtualization.'
            ),
            action_hint=(
                'Move DAECORE_HOME to a local-only path with `daecore '
                'store relocate --to <path>`, or rerun install with '
                '--force-virtualized-fs after accepting data-loss risk.'
            ),
        )
    if any(part in {'google drive', 'drivefs'} or part.startswith('gdrive') for part in parts):
        return FsVirtualizationFinding(
            kind='gdrivefs',
            path=resolved,
            detail=(
                f'Daecore home {rendered} appears to be under Google Drive '
                'filesystem virtualization.'
            ),
            action_hint=(
                'Move DAECORE_HOME to a local-only path with `daecore '
                'store relocate --to <path>`, or rerun install with '
                '--force-virtualized-fs after accepting data-loss risk.'
            ),
        )
    return None


def probe_daecore_home() -> FsVirtualizationFinding | None:
    """Inspect the current Daecore home path."""
    return detect_virtualized_path(home())


def _ack_path(daecore_home: Path | None = None) -> Path:
    root = daecore_home or home()
    return root / ACK_FILENAME


def write_virtualization_ack(
    finding: FsVirtualizationFinding,
    *,
    daecore_home: Path | None = None,
) -> Path:
    """Persist the operator's virtualized-filesystem acknowledgement."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
    path = _ack_path(daecore_home)
    stable_payload = {
        **asdict(finding),
        'path': str(finding.path),
        'fs_virtualization_acknowledged': True,
    }
    existing = read_virtualization_ack(daecore_home=daecore_home)
    if existing is not None and all(
        existing.get(key) == value for key, value in stable_payload.items()
    ):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **stable_payload,
        'acknowledged_at': datetime.now(UTC).isoformat(),
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return path


def read_virtualization_ack(*, daecore_home: Path | None = None) -> dict[str, Any] | None:
    """Read a persisted virtualized-filesystem acknowledgement if present."""
    path = _ack_path(daecore_home)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get('fs_virtualization_acknowledged') is not True:
        return None
    return data


__all__ = [
    'ACK_FILENAME',
    'FsVirtualizationFinding',
    'detect_virtualized_path',
    'probe_daecore_home',
    'read_virtualization_ack',
    'write_virtualization_ack',
]
