"""Small helpers for atomic file publication."""
from __future__ import annotations

import os
import stat
from itertools import takewhile
from pathlib import Path

from daecore import file_probe


def atomic_copy_file(source: Path, dest: Path, *, owner_home: Path | None = None) -> bool:
    """Copy ``source`` through a durable same-directory temp and replace.

    Any I/O failure returns ``False`` after best-effort descriptor and temp-file
    cleanup. The existing destination is left unchanged unless the fully
    written and fsynced temp file reaches the final ``os.replace``.
    ``owner_home`` names the home holding ``dest`` when it may not be the
    environment's, as in :func:`publication_area`. Installs, updates and undos
    use it, so it waits long for a program that has either file open.
    """
    from daecore.file_read import open_checked_regular
    from daecore.file_replace import LONG_WAIT_S
    from daecore.operation_files.publication import staged_file

    try:
        dest = Path(dest).absolute()
        with staged_file(publication_area(dest, owner_home=owner_home)) as staged:
            with open_checked_regular(source) as fd:
                remaining = os.fstat(fd).st_size
                while remaining:
                    block = os.read(fd, min(remaining, 64 * 1024))
                    if not block:
                        raise OSError('copy source changed while it was read')
                    staged.handle.write(block)
                    remaining -= len(block)
            staged.replace(dest, seconds=LONG_WAIT_S)
        return True
    except (OSError, RuntimeError):
        return False


def atomic_write_bytes(dest: Path, payload: bytes, *, readers=()) -> bool:
    """Publish bytes atomically; interrupted publication remains collectable.

    Home-owned files share home/work. External control/host files use a private
    OS-user owner, so writing an uninstall receipt cannot recreate
    the removed home. Cross-volume work retains the same atomic rename contract.
    """
    try:
        return publish_bytes(dest, payload, readers=readers)
    except OSError:
        return False


def publish_bytes(dest: Path, payload: bytes, *, overwrite: bool = True, mode: int = 0o600,
                  owner_home: Path | None = None, replaces: str | None = None, readers=()) -> bool:
    """Publish or create bytes atomically; False means another creator won.

    Failures raise OSError. The caller chooses the required creation mode;
    ordinary configuration and private custody records keep their own policy.
    ``replaces`` publishes only over a destination still holding bytes with
    that SHA-256, raising ``daecore.file_replace.PreimageChanged`` otherwise.
    """
    from daecore.operation_files import publication

    try:
        # Keep the selected namespace; publication refuses directory aliases.
        dest = Path(dest).absolute()
        return publication.publish_bytes(
            publication_area(dest, owner_home=owner_home), dest, payload,
            overwrite=overwrite, mode=mode, replaces=replaces, readers=readers,
        )
    except RuntimeError as exc:
        raise OSError(str(exc)) from exc


def publication_area(destination: Path, *, owner_home: Path | None = None):
    """Choose the same-volume work owner for a file's publication policy."""
    from daecore.operation_files.work_area import WorkArea

    destination = Path(destination)
    destination = destination.parent.resolve() / destination.name
    if owner_home is None:
        owner = _owner_of(destination)
    else:
        owner = Path(owner_home).resolve()
        if not destination.is_relative_to(owner):
            raise OSError('publication destination is outside its explicit home')
    return WorkArea.for_publication(owner, destination)


def _owner_of(destination: Path) -> Path:
    """The active home when it holds ``destination``, otherwise a private folder of this OS user."""
    from daecore.paths import home

    try:
        active = home().resolve()
    except RuntimeError:
        # A supplied external destination does not depend on discovering a
        # login home (for example in a service's scrubbed environment).
        active = None
    if active is not None and destination.is_relative_to(active):
        return active
    return _external_owner(create=True, removable_home=active)


def _check_user_directory(path: Path, uid: int | None, *, private: bool) -> None:
    info = path.lstat()
    real = stat.S_ISDIR(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400
    others = 0o077 if private else 0o022
    owned = uid is None or info.st_uid == uid and not info.st_mode & others
    if not real or not owned:
        raise OSError(f'external publication directory is not private and owned by this user: {path}')


def _user_base(uid: int | None) -> Path:
    if uid is None:
        local = os.environ.get('LOCALAPPDATA')
        return Path(local) if local else Path.home() / 'AppData' / 'Local'
    # Registration must survive logout/reboot, unlike XDG_RUNTIME_DIR.
    state = os.environ.get('XDG_STATE_HOME')
    return Path(state) if state and Path(state).is_absolute() else Path.home() / '.local' / 'state'


def _require_user_base(path: Path, uid: int | None, *, create: bool) -> None:
    """Create missing descendants only beneath an existing user-controlled base."""
    chain = (path, *path.parents)
    missing = list(takewhile(lambda folder: not file_probe.path_exists(folder, follow_symlinks=False), chain))
    if len(missing) == len(chain):
        raise OSError(f'external publication volume is unavailable: {path}')
    _check_user_directory(chain[len(missing)], uid, private=False)
    for directory in reversed(missing) if create else ():
        directory.mkdir(mode=0o700, exist_ok=True)
        _check_user_directory(directory, uid, private=False)


def _external_owner(*, create: bool = False, removable_home: Path | None = None) -> Path:
    """Anchor publication where another OS user cannot reserve its directory."""
    uid = os.getuid() if hasattr(os, 'getuid') else None
    base = _user_base(uid)
    if not base.is_absolute():
        raise OSError('external publication base must be absolute')
    owner = base / 'daecore-atomic'
    if removable_home is not None and (base.resolve() / owner.name).is_relative_to(removable_home.resolve()):
        raise OSError('external publication directory is inside the removable home')
    _require_user_base(base, uid, create=create)
    if create:
        owner.mkdir(mode=0o700, exist_ok=True)
    if file_probe.path_exists(owner, follow_symlinks=False):
        _check_user_directory(owner, uid, private=True)
    return owner


def collect_publication_work():
    """Retry publication outside the home through the existing scheduler."""
    from daecore.operation_files import collection

    return collection.collect(_external_owner())


__all__ = ['atomic_copy_file', 'atomic_write_bytes', 'collect_publication_work', 'publication_area', 'publish_bytes']
