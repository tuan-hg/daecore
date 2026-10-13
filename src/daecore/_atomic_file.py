"""Small helpers for atomic file publication."""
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
    from daecore.file_read import open_checked_regular
    from daecore.work import replace_file, sync_parent

    try:
        dest = Path(dest).absolute()
        with publication_area(dest).atomic_file() as staged:
            with open_checked_regular(source) as fd:
                remaining = os.fstat(fd).st_size
                while remaining:
                    block = os.read(fd, min(remaining, 64 * 1024))
                    if not block:
                        raise OSError('copy source changed while it was read')
                    staged.handle.write(block)
                    remaining -= len(block)
                staged.handle.flush()
                os.fsync(staged.handle.fileno())
            with staged.publication() as path:
                replace_file(path, dest)
                sync_parent(dest)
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
    that SHA-256, raising ``daecore.work.PreimageChanged`` otherwise.
    """
    try:
        # Keep the selected namespace; publication refuses directory aliases.
        dest = Path(dest).absolute()
        return publication_area(dest, owner_home=owner_home).publish_bytes(
            dest, payload, overwrite=overwrite, mode=mode, replaces=replaces, readers=readers,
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
        owner = _external_owner(create=True, removable_home=owner)
    return WorkArea.for_publication(owner, destination)


def _check_user_directory(path: Path, uid: int | None, *, private: bool) -> None:
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400
            or (uid is not None and (info.st_uid != uid or info.st_mode & (0o077 if private else 0o022)))):
        raise OSError(f'external publication directory is not private and owned by this user: {path}')


def _user_base(path: Path, uid: int | None, *, create: bool) -> None:
    """Create missing descendants only beneath an existing user-controlled base."""
    missing = []
    ancestor = path
    while not os.path.lexists(ancestor):
        if ancestor.parent == ancestor:
            raise OSError(f'external publication volume is unavailable: {path}')
        missing.append(ancestor)
        ancestor = ancestor.parent
    _check_user_directory(ancestor, uid, private=False)
    if create:
        for directory in reversed(missing):
            directory.mkdir(mode=0o700, exist_ok=True)
            _check_user_directory(directory, uid, private=False)


def _external_owner(*, create: bool = False, removable_home: Path | None = None) -> Path:
    """Anchor publication where another OS user cannot reserve its directory."""
    uid = os.getuid() if hasattr(os, 'getuid') else None
    if uid is None:
        local = os.environ.get('LOCALAPPDATA')
        base = Path(local) if local else Path.home() / 'AppData' / 'Local'
    else:
        # Registration must survive logout/reboot, unlike XDG_RUNTIME_DIR.
        state = os.environ.get('XDG_STATE_HOME')
        base = Path(state) if state and Path(state).is_absolute() else Path.home() / '.local' / 'state'
    if not base.is_absolute():
        raise OSError('external publication base must be absolute')
    owner = base / 'daecore-atomic'
    if removable_home is not None and (base.resolve() / owner.name).is_relative_to(removable_home.resolve()):
        raise OSError('external publication directory is inside the removable home')
    _user_base(base, uid, create=create)
    if create:
        owner.mkdir(mode=0o700, exist_ok=True)
    if os.path.lexists(owner):
        _check_user_directory(owner, uid, private=True)
    return owner


def collect_publication_work():
    """Retry publication outside the home through the existing scheduler."""
    from daecore.work import WorkArea

    area = WorkArea(_external_owner())
    results = [*area.collect(), *area.collect_publications()]
    # Earlier publishers used OS temp. Drain only a verified existing owner;
    # never create it or treat a different user's directory as our failure.
    uid = os.getuid() if hasattr(os, 'getuid') else None
    legacy = Path(tempfile.gettempdir()) / (f'daecore-atomic-{uid}' if uid is not None else 'daecore-atomic')
    if legacy != area.home:
        try:
            _check_user_directory(legacy, uid, private=True)
        except OSError:
            pass
        else:
            old = WorkArea(legacy)
            results.extend((*old.collect(), *old.collect_publications()))
    return tuple(results)


__all__ = ['atomic_copy_file', 'atomic_write_bytes', 'collect_publication_work', 'publication_area', 'publish_bytes']
