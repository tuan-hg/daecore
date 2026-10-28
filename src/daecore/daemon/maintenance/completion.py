"""Durable proof and domain-owned cleanup after verified maintenance."""
from __future__ import annotations

import stat
from contextlib import contextmanager
from pathlib import Path

from daecore import file_probe
from daecore.daemon.maintenance.manifest import MaintenanceManifestError, read_maintenance_manifest
from daecore.daemon.maintenance.records import MaintenancePhase
from daecore.operation_files import WorkArea, WorkError, WorkResult
from daecore.operations.recovery import recovery_work_releaser
from daecore.relay_support.protocol import is_lower_hex

MAINTENANCE_RELEASE_KIND = 'maintenance-release'


def read_completed_work(group):
    """Validate the exact retired manifest while its work lease is held."""
    info = group.payload.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > 1024 * 1024):
        raise WorkError('completed maintenance record was replaced or is unreadable')
    try:
        manifest = read_maintenance_manifest(group.payload)
    except MaintenanceManifestError as exc:
        raise WorkError(f'completed maintenance evidence is unreadable: {exc}') from exc
    if (manifest is None or manifest.phase is not MaintenancePhase.REOPENING
            or manifest.reopen_verification_sha256 is None
            or group.path.name != f'{MAINTENANCE_RELEASE_KIND}-{manifest.operation_id}'
            or group.reference != manifest.operation_journal_id):
        raise WorkError('completed maintenance record does not match its work owner')
    return manifest


@contextmanager
def open_completed_work(home: Path, *, operation_id: str, journal_id: str):
    """Join one exact operation in its registered physical publication area."""
    if not is_lower_hex(operation_id, 32) or not is_lower_hex(journal_id, 32):
        raise WorkError('completed maintenance identity is invalid')
    owner = WorkArea(home)
    candidates = [(area, area.root / f'{MAINTENANCE_RELEASE_KIND}-{operation_id}')
                  for area in (owner, *owner.publication_areas())]
    found = [(area, path) for area, path in candidates if file_probe.path_exists(path, follow_symlinks=False)]
    if len(found) != 1:
        raise WorkError('the exact maintenance completion proof is unavailable or ambiguous')
    area, path = found[0]
    with area.open(path, timeout=0) as group:
        manifest = read_completed_work(group)
        if manifest.operation_id != operation_id or manifest.operation_journal_id != journal_id:
            raise WorkError('maintenance completion belongs to another operation')
        yield group, manifest


def release_completed_work(home: Path, group) -> tuple[WorkResult, ...]:
    """Use the retired manifest as proof; absence alone releases no snapshot."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    try:
        manifest = read_completed_work(group)
    except FileNotFoundError:
        group.release(reason='interrupted completion created no release proof')
        return ()
    release = recovery_work_releaser(manifest.operation_type, manifest.operation_journal_kind)
    if release is None:
        return (WorkResult(group.path, 'retained', 'the completed operation needs its cleanup owner'),)
    results = tuple(release(home, manifest))
    if not all(isinstance(item, WorkResult) for item in results):
        raise WorkError('operation cleanup returned an invalid result')
    if all(item.status in {'removed', 'absent'} for item in results):
        group.release(reason='completed maintenance has no remaining recovery copies')
    return results


__all__ = ['MAINTENANCE_RELEASE_KIND', 'open_completed_work', 'read_completed_work', 'release_completed_work']
