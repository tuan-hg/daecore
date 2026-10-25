"""Additional disk demand for the single relocation copy protocol."""
from __future__ import annotations

import os
import stat
from pathlib import Path

from daecore import file_probe
from daecore.disk_capacity import CapacityProbeError, volume_capacities


def link_survives_relocation(path: Path, link: Path, *, source: Path, target: Path) -> bool:
    """A copied link must still name its mapped internal or unchanged external referent."""
    reference = Path(os.path.abspath(path.parent / link))
    relocated = Path(os.path.abspath(target / path.relative_to(source).parent / link))
    if reference.is_relative_to(source):
        return relocated == target / reference.relative_to(source)
    return reference == relocated and not reference.resolve().is_relative_to(source.resolve())


def require_relocation_capacity(source: Path, target: Path) -> None:
    from daecore.daemon.relocation_copy import relocation_work_home
    from daecore.daemon.relocation_state import (
        RELOCATION_BACKUP_METADATA_MAX_BYTES,
        RELOCATION_CONTROL_PATHS,
        RelocationStateError,
    )
    from daecore.daemon.runtime import runtime_copy_exclusions, runtime_relocation_changes

    rebound_links = {change.relative_path for change in runtime_relocation_changes(source, target)
                     if change.symlink_target is not None}
    excluded = RELOCATION_CONTROL_PATHS | runtime_copy_exclusions(source)
    additional = 1024 * 1024
    pending = [source]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as children:
            for child in children:
                path = Path(child.path)
                if path.relative_to(source).as_posix() in excluded:
                    continue
                info = child.stat(follow_symlinks=False)
                additional += 4096  # Directory/file allocation and copied metadata.
                if stat.S_ISLNK(info.st_mode):
                    relative = path.relative_to(source)
                    if relative.as_posix() not in rebound_links:
                        if not link_survives_relocation(path, path.readlink(), source=source, target=target):
                            raise RelocationStateError(
                                f'link depends on the original home location: {path}; '
                                'use a relative link within the home or an absolute external link before relocating')
                    continue
                if getattr(info, 'st_file_attributes', 0) & 0x400:
                    raise RelocationStateError(f'capacity cannot be established for a reparse point: {path}')
                if stat.S_ISDIR(info.st_mode):
                    pending.append(path)
                elif stat.S_ISREG(info.st_mode):
                    additional += info.st_size
                else:
                    raise RelocationStateError(f'capacity cannot be established for an unsupported entry: {path}')

    def existing(path):
        while not file_probe.path_exists(path):
            if path == path.parent:
                raise RelocationStateError(f'capacity volume is unavailable: {path}')
            path = path.parent
        return path

    # The original source is already allocated: there is no second source
    # backup. External journal/publication metadata and source-volume disposal
    # bookkeeping each need headroom, even when all three volumes differ.
    try:
        metadata = 2 * RELOCATION_BACKUP_METADATA_MAX_BYTES + 1024 * 1024
        for volume in volume_capacities(((existing(target), additional),
                                         (source.parent, 2 * RELOCATION_BACKUP_METADATA_MAX_BYTES + 65536),
                                         (existing(relocation_work_home()), metadata))):
            if volume.free_bytes < volume.required_bytes:
                raise RelocationStateError(
                    f'relocation needs {volume.required_bytes} additional bytes on {volume.path}; '
                    f'only {volume.free_bytes} are free; original files remain protected')
    except (OSError, CapacityProbeError) as exc:
        raise RelocationStateError(f'relocation capacity is unknown: {exc}') from exc
