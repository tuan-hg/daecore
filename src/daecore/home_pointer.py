"""Write the record of where Daecore's home is, and report how it compares with ``DAECORE_HOME``.

:mod:`daecore.relay_support.home_location` owns the record's format and the resolution order,
because the launcher and the relay read it without this package. Writing needs the control
directory's custody rules, and the report needs the account's saved variables; both live here.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from daecore.relay_support import home_location, startup_files

HOME_ENV_VAR = home_location.HOME_ENV_VAR


@dataclass(frozen=True)
class SetAsideHome:
    """The folder this process resolves as its home, when a marker says it is not one."""

    home: Path
    moved_to: Path | None
    """Where Daecore lives now, when a finished move left this folder behind."""

    @property
    def problem(self) -> str:
        if self.moved_to is not None:
            return f'Daecore moved to {self.moved_to}; this is its old folder, which is being removed'
        return 'This folder is a set-aside copy, not a Daecore home'

    @property
    def remedy(self) -> str:
        if os.environ.get(HOME_ENV_VAR, '').strip():
            return (f'{HOME_ENV_VAR} still names this folder. Remove it where it is set (this terminal, '
                    f'PowerShell: `Remove-Item Env:{HOME_ENV_VAR}`; other shells: `unset {HOME_ENV_VAR}`), '
                    'then run the command again.')
        real = self.moved_to if self.moved_to is not None else "Daecore's real folder"
        return (f"The record of Daecore's location is missing or wrong. Set {HOME_ENV_VAR} to {real} "
                'for one command and run `daecore setup` to record it.')


def set_aside_home() -> SetAsideHome | None:
    """This process's home when it is set aside, else ``None``. One failed file lookup on a live home."""
    home = home_location.daecore_home()
    if not startup_files.is_set_aside(home):
        return None
    target = startup_files.moved_to(home)
    return SetAsideHome(home, Path(target) if target is not None else None)


def record_home(home: Path, *, journal: str | None = None) -> None:
    """Make ``home`` the recorded location, on disk when this returns.

    The default location needs no record to be found, so recording it removes one. ``journal``
    names the relocation that moved the home, when one did; a move always writes its record, the
    default location included, because the record under its journal id is what commits the move.
    """
    home = Path(home)
    if journal is None and _same_folder(home, home_location.default_home()):
        _publish(None)
        return
    _publish(home_location.encode_home_pointer(home, journal=journal))
    if home_location.read_home_pointer() != home:
        raise OSError(f"the record of Daecore's location did not read back: {home_location.home_pointer_path()}")


def recorded_move() -> tuple[Path, str] | None:
    """The recorded home and the journal id of the move that put it there, when a move wrote the record.

    ``None`` covers no record and a record another writer, such as setup, made. A damaged record
    raises ``ValueError``.
    """
    from daecore.private_files import read_control_bytes

    try:
        raw = read_control_bytes(home_location.home_pointer_path(), max_bytes=home_location.HOME_POINTER_MAX_BYTES)
    except FileNotFoundError:
        return None
    home = home_location.decode_home_pointer(raw)
    journal = json.loads(raw).get('journal')
    return (home, journal) if isinstance(journal, str) else None


def moved_by(journal: str) -> Path | None:
    """The home the record names, when the move with this journal id is what wrote it.

    A move commits by writing the record, so this is how its recovery tells a finished move from
    one that never got that far. ``None`` covers no record, another folder's record and a record
    another writer made since. A damaged record raises ``ValueError``.
    """
    move = recorded_move()
    return move[0] if move is not None and move[1] == journal else None


def forget_home(home: Path) -> bool:
    """Remove the record when it names ``home``, as after that home is purged; returns whether it did.

    A record naming another folder belongs to another installation and stays.
    """
    current = home_location.read_home_pointer()
    if current is None or not _same_folder(current, Path(home)):
        return False
    _publish(None)
    return True


def _publish(record: bytes | None) -> None:
    from daecore._atomic_file import publish_bytes
    from daecore.operation_files import sync_parent
    from daecore.private_files import control_directory

    pointer = home_location.home_pointer_path()
    if record is None:
        try:
            pointer.unlink()
        except FileNotFoundError:
            return
        sync_parent(pointer)
        return
    with control_directory(pointer.parent, create=True, trusted=True):
        publish_bytes(pointer, record)


def record_override() -> Path | None:
    """Record the home an explicitly set ``DAECORE_HOME`` names, so nothing needs to stay set.

    Returns that home, or ``None`` when the variable is unset and the recorded location already
    applies.
    """
    if not os.environ.get(HOME_ENV_VAR, '').strip():
        return None
    home = home_location.daecore_home()
    record_home(home)
    return home


def saved_variable(name: str) -> str | None:
    """A variable as saved for this account, which outlives the terminal that set it.

    Windows keeps per-user variables in the registry, and every new program inherits them. Other
    systems have no single place, so only the process's own value is known there.
    """
    if os.name != 'nt':
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment') as key:
            value, kind = winreg.QueryValueEx(key, name)
    except FileNotFoundError:
        return None
    if not isinstance(value, str) or not value.strip():
        return None
    return os.path.expandvars(value) if kind == winreg.REG_EXPAND_SZ else value


@dataclass(frozen=True)
class HomeLocation:
    """Where the record says Daecore is, and each ``DAECORE_HOME`` that says otherwise."""

    pointer: Path
    recorded: Path | None
    """The recorded home, the default included; ``None`` while the record is damaged."""
    damaged: str | None
    disagreeing: tuple[tuple[str, Path], ...]
    """Each override naming another folder, as ``('process' | 'saved', folder)``."""

    def details(self) -> tuple[str, ...]:
        """Both sides of each disagreement, or the damaged file, for a person to act on."""
        if self.damaged is not None:
            return (self.damaged,)
        source = {'process': f'{HOME_ENV_VAR} in this terminal', 'saved': f'{HOME_ENV_VAR} saved for your account'}
        return tuple(f'{source[kind]}: {folder}; recorded location: {self.recorded}'
                     for kind, folder in self.disagreeing)


def inspect_location() -> HomeLocation:
    """Compare the record with the variable, without changing either.

    A saved variable always counts, because it outranks the record in every program for good. The
    process's own value counts only against a record that exists: tests, development and a one-off
    setup set it on purpose, and without a record there is nothing for it to contradict.
    """
    pointer = home_location.home_pointer_path()
    try:
        pointed = home_location.read_home_pointer()
    except home_location.HomePointerError as exc:
        return HomeLocation(pointer, None, str(exc), ())
    recorded = pointed if pointed is not None else home_location.default_home()
    disagreeing = []
    process = os.environ.get(HOME_ENV_VAR, '').strip()
    if process and pointed is not None and not _same_folder(Path(process).expanduser(), recorded):
        disagreeing.append(('process', Path(process).expanduser()))
    saved = saved_variable(HOME_ENV_VAR)
    if saved is not None and not _same_folder(Path(saved).expanduser(), recorded):
        disagreeing.append(('saved', Path(saved).expanduser()))
    return HomeLocation(pointer, recorded, None, tuple(disagreeing))


def _same_folder(first: Path, second: Path) -> bool:
    from daecore.paths import paths_equal

    return paths_equal(first, second)
