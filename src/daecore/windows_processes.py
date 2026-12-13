"""Give a managed Windows service and its children a common image name.

Task Manager groups a background process with same-named descendants. Each
worker has its own file description, so it needs a separate directory. Keep
the loader's libraries beside it, linked to the selected Python. Never rely
on PATH or the working directory to find a missing DLL.
"""
from __future__ import annotations

import os
import stat
import uuid
from pathlib import Path

from daecore.relay_support import processes, windows_images

RUNTIME_CHECK = 'daecore-check'
DOCUMENT_READER = 'daecore-reader'
_WORKERS = {
    processes.CPU_WORKER: 'Daecore CPU Worker',
    processes.GPU_WORKER: 'Daecore GPU Worker',
    processes.FILE_CHECK: 'Daecore File Check',
    RUNTIME_CHECK: 'Daecore Runtime Check',
    DOCUMENT_READER: 'Daecore Document Reader',
}
# The managed x64 distribution. An unfamiliar layout can still use the
# service image for all its workers, without introducing a new search path.
_LIBRARIES = ('python314.dll', 'python3.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')


def interpreter_aliases(base: Path) -> dict[Path, Path]:
    """Every hard link prepare_images can publish, mapped to its original in this base."""
    aliases = {base / processes.HOST_IMAGE: base / 'python.exe',
               base / processes.RELAY_IMAGE: base / 'pythonw.exe'}
    for role in _WORKERS:
        aliases[base / role / processes.HOST_IMAGE] = base / 'python.exe'
        for name in _LIBRARIES:
            aliases[base / role / name] = base / name
    return aliases


def _publish_image(source: Path, target: Path, title: str) -> None:
    """Publish once under a held directory. Never edit or replace a program."""
    try:
        target.lstat()
        return
    except FileNotFoundError:
        pass
    contents = windows_images.labeled_interpreter(source, title)
    if contents is None:
        # Including a signed Python: keep the original image and signature.
        os.link(source, target)
        return
    temporary = target.with_name(f'.{uuid.uuid4().hex}.tmp')
    stream = temporary.open('xb')
    try:
        with stream:
            stream.write(contents)
        # On Windows rename refuses a destination that appeared meanwhile.
        temporary.rename(target)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_images(python: Path) -> None:
    """Called only during enrollment, on a private base interpreter."""
    from daecore.private_files import control_directory

    if os.name != 'nt':
        return
    for source, name, title in (
        (python, processes.HOST_IMAGE, windows_images.WINDOWS_SERVICE),
        (python.with_name('pythonw.exe'), processes.RELAY_IMAGE, windows_images.WINDOWS_CONNECTION),
    ):
        try:
            with control_directory(source.parent, trusted=True):
                _publish_image(source, source.with_name(name), title)
        except (OSError, NotImplementedError):
            pass
    # A conflict or an unsupported resource layout needs no worker directories.
    try:
        if processes.named_interpreter(python).samefile(python):
            return
        for name in _LIBRARIES:
            info = python.with_name(name).lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                return
    except OSError:
        return
    for role, title in _WORKERS.items():
        folder = python.parent / role
        try:
            with control_directory(folder, create=True, trusted=True):
                for name in _LIBRARIES:
                    try:
                        os.link(python.with_name(name), folder / name)
                    except FileExistsError:
                        pass
                _publish_image(python, folder / processes.HOST_IMAGE, title)
        except (OSError, NotImplementedError):
            pass


def worker_image(base: Path, role: str) -> Path:
    """Choose a role only for this Python. Use the service image if the role is unavailable."""
    if os.name != 'nt' or not base.is_absolute() or base.name.lower() not in {'python.exe', processes.HOST_IMAGE.lower()}:
        return base
    python = base.with_name('python.exe')
    service = processes.named_interpreter(python)
    if service == python:
        return python
    title = _WORKERS.get(role)
    if title is None:
        return service
    folder = python.parent / role
    try:
        if (folder.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or set(os.listdir(folder)) != {*_LIBRARIES, processes.HOST_IMAGE}):
            return service
        for name in _LIBRARIES:
            library = (folder / name).lstat()
            original = python.with_name(name).lstat()
            if (not stat.S_ISREG(library.st_mode) or not library.st_ino
                    or library.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    or not os.path.samestat(library, original)):
                return service
        candidate = folder / processes.HOST_IMAGE
        expected = windows_images.labeled_interpreter(python, title)
        if expected and windows_images.matches_image(candidate, expected):
            return candidate
    except OSError:
        pass
    return service
