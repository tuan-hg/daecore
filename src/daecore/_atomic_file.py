"""Small stdlib-only helpers for atomic file publication."""
from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path


def atomic_copy_file(source: Path, dest: Path) -> bool:
    """Copy ``source`` through a durable same-directory temp and replace.

    Any I/O failure returns ``False`` after best-effort descriptor and temp-file
    cleanup. The existing destination is left unchanged unless the fully
    written and fsynced temp file reaches the final ``os.replace``.
    """
    try:
        payload = source.read_bytes()
    except OSError:
        return False
    return atomic_write_bytes(dest, payload)


def atomic_write_bytes(dest: Path, payload: bytes) -> bool:
    """Publish bytes atomically; interrupted publication remains collectable.

    Home-owned files share home/work. External control/host files use a fixed
    per-user temporary owner, so writing an uninstall receipt cannot recreate
    the removed home. Cross-volume work retains the same atomic rename contract.
    """
    try:
        return publish_bytes(dest, payload)
    except OSError:
        return False


def publish_bytes(dest: Path, payload: bytes, *, overwrite: bool = True, mode: int = 0o600,
                  owner_home: Path | None = None) -> bool:
    """Publish or create bytes atomically; False means another creator won.

    Failures raise OSError. The caller chooses the required creation mode;
    ordinary configuration and private custody records keep their own policy.
    """
    try:
        # Resolve the parent, not a final symlink which replace must replace itself.
        dest = Path(dest)
        dest = dest.parent.resolve() / dest.name
        return publication_area(dest, owner_home=owner_home).publish_bytes(
            dest, payload, overwrite=overwrite, mode=mode,
        )
    except RuntimeError as exc:
        raise OSError(str(exc)) from exc


def publication_area(destination: Path, *, owner_home: Path | None = None):
    """Choose the same-volume work owner for a file's publication policy."""
    from daecore.paths import home
    from daecore.work import WorkArea

    destination = Path(destination)
    destination = destination.parent.resolve() / destination.name
    if owner_home is not None:
        owner = Path(owner_home).resolve()
        if not destination.is_relative_to(owner):
            raise OSError('publication destination is outside its explicit home')
    else:
        try:
            owner = home().resolve()
        except RuntimeError:
            # A supplied external destination does not depend on discovering a
            # login home (for example in a service's scrubbed environment).
            owner = None
    if owner is None or not destination.is_relative_to(owner):
        owner = _external_owner(create=True)
    return WorkArea.for_publication(owner, destination)


def _external_owner(*, create: bool = False) -> Path:
    """Use private per-user coordination even when POSIX temp is shared."""
    uid = os.getuid() if hasattr(os, 'getuid') else None
    name = f'daecore-atomic-{uid}' if uid is not None else 'daecore-atomic'
    owner = Path(tempfile.gettempdir()) / name
    if create:
        owner.mkdir(mode=0o700, exist_ok=True)
    try:
        info = owner.lstat()
    except FileNotFoundError:
        return owner
    if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400
            or (uid is not None and (info.st_uid != uid or info.st_mode & 0o077))):
        raise OSError(f'external publication directory is not private and owned by this user: {owner}')
    return owner


def collect_publication_work():
    """Retry publication outside the home through the existing scheduler."""
    from daecore.work import WorkArea

    area = WorkArea(_external_owner())
    return (*area.collect(), *area.collect_publications())


__all__ = ['atomic_copy_file', 'atomic_write_bytes', 'collect_publication_work', 'publication_area', 'publish_bytes']
