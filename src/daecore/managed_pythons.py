"""The Pythons Daecore manages for its runtimes: which folder holds one, and removing those that nothing uses."""
from __future__ import annotations

import contextlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from _daecore_entry import managed_python_root, sweep_retired_programs
from daecore import file_probe, relay_payload

# uv keeps each exact Python in its own folder, such as cpython-3.14.10-windows-x86_64-none,
# beside a link for its minor version, such as cpython-3.14-windows-x86_64-none.
_PYTHON_FOLDER = re.compile(r'cpython-\d+\.\d+\.\d+[^-]*(?:-[^-]+){3}')
_PYTHON_ALIAS = re.compile(r'cpython-\d+\.\d+(?:-[^-]+){3}')


def versioned_python_folder(path: Path) -> bool:
    """Whether this is the name of an exact uv Python, as opposed to its minor-version alias."""
    return bool(_PYTHON_FOLDER.fullmatch(path.name))


def retire_unused_pythons(home: Path, running_on: tuple[str, ...]) -> list[str]:
    """Remove each managed Python nothing still uses, and return the names of those removed.

    A Python is in use while this install runs on it, a runtime's ``pyvenv.cfg`` names it, a
    host configuration or a retained relay names it, or a program started from it is
    running. Nothing is removed while an update is pending or an old runtime is still being
    retired, since a rollback can bring that runtime back, or when any of that cannot be read.
    """
    root = managed_python_root()
    if not file_probe.path_is_dir(root) or _old_runtime_can_return(home):
        return []
    folders = [folder for folder in root.iterdir() if versioned_python_folder(folder) and not _is_link(folder)]
    uses = _Uses.read(home, running_on) if folders else None
    if uses is None:
        return []
    removed = [folder.name for folder in folders if not uses.name(folder) and not _python_running(folder) and _remove(folder)]
    _remove_dead_aliases(root)
    sweep_retired_programs(root)
    return removed


def _old_runtime_can_return(home: Path) -> bool:
    return (file_probe.path_exists(home / 'runtime-update.json')
            or next(iter(file_probe.path_glob(home / 'work', 'runtime-prune-*')), None) is not None)


def _is_link(path: Path) -> bool:
    return file_probe.path_is_symlink(path) or file_probe.path_is_junction(path)


def _remove(folder: Path) -> bool:
    """Move the folder aside for its deletion, as a purge does, so that a delete a program interrupts never leaves part
    of a Python where uv would find it. One that cannot be moved stays for a later install."""
    root = folder.parent
    try:
        os.replace(folder, root.with_name(f'{root.name}-removing-{time.time_ns()}'))
    except OSError:
        return False
    return True


def _remove_dead_aliases(root: Path) -> None:
    """Remove each minor-version link whose Python is gone. A link left now is harmless; uv replaces it."""
    for alias in root.iterdir():
        if _PYTHON_ALIAS.fullmatch(alias.name) and not file_probe.path_exists(alias) and _is_link(alias):
            with contextlib.suppress(OSError):
                (os.rmdir if os.name == 'nt' else os.unlink)(alias)


@dataclass(frozen=True)
class _Uses:
    """The interpreters this install, its runtimes and its relays run on, and the text of the host configurations that
    Daecore wrote, normalized for search."""

    interpreters: list[Path]
    configurations: list[str]

    @classmethod
    def read(cls, home: Path, running_on: tuple[str, ...]) -> _Uses | None:
        """``None`` when any of them cannot be read."""
        try:
            return cls([*(Path(path) for path in running_on if path),
                        *relay_payload.retained_interpreters(managed_python_root()),
                        *_runtime_homes(home / 'runtime')],
                       _host_configurations(home / 'setup-targets.json'))
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def name(self, folder: Path) -> bool:
        spelled = str(folder).replace('\\', '/').casefold() + '/'
        return (any(_inside(path, folder) for path in self.interpreters)
                or any(spelled in text for text in self.configurations))


def _runtime_homes(runtimes: Path) -> list[Path]:
    """The folder of the interpreter that each runtime was made from."""
    homes = []
    for runtime in runtimes.iterdir() if file_probe.path_is_dir(runtimes) else ():
        config = runtime / 'pyvenv.cfg'
        if not file_probe.path_is_file(config):
            continue
        values = {key.strip().casefold(): value.strip() for key, separator, value in
                  (line.partition('=') for line in config.read_text(encoding='utf-8').splitlines()) if separator}
        home = Path(values.get('home', ''))
        if not home.is_absolute():
            raise ValueError(f'{config} names no interpreter')
        homes.append(home)
    return homes


def _host_configurations(targets: Path) -> list[str]:
    if not file_probe.path_exists(targets):
        return []
    files = [Path(target['path']) for target in json.loads(targets.read_text(encoding='utf-8'))['targets']]
    return [file.read_text(encoding='utf-8', errors='replace').replace('\\\\', '/').replace('\\', '/').casefold()
            for file in files if file_probe.path_is_file(file)]


def _inside(path: Path, folder: Path) -> bool:
    """Whether ``path`` is ``folder`` or within it, as spelled or through any link."""
    base = os.path.normcase(os.path.abspath(folder))
    spellings = {os.path.normcase(os.path.abspath(path))}
    try:
        spellings.add(os.path.normcase(str(path.resolve())))
    except (OSError, RuntimeError):
        pass
    return any(spelling == base or spelling.startswith(base + os.sep) for spelling in spellings)


def _python_running(folder: Path) -> bool:
    """Whether a program started from ``folder`` is running.

    Every process the user can read is checked. On Windows an interpreter or its library that
    a program is running also refuses to open for writing, which no process listing can hide.
    """
    import psutil

    if any(process.info['exe'] and _inside(Path(process.info['exe']), folder) for process in psutil.process_iter(['exe'])):
        return True
    return os.name == 'nt' and any(
        _refuses_writing(image) for pattern in ('python*.exe', 'python*.dll') for image in file_probe.path_glob(folder, pattern))


def _refuses_writing(image: Path) -> bool:
    try:
        os.close(os.open(image, os.O_WRONLY))
    except OSError:
        return True  # Running, or changing under this check: either way it stays.
    return False


__all__ = ['retire_unused_pythons', 'versioned_python_folder']
