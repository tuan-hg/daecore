"""Publish one complete relay at a time, outside replaceable app environments."""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path

from daecore import file_probe, held_lock, private_files, relay_payload
from daecore.daemon.runtime import _relay_link
from daecore.daemon.runtime._custody import RuntimeCustodyError
from daecore.operation_files import sync_parent
from daecore.relay_support.runtime_selection import (
    installed_distribution_evidence,
    venv_base_python,
)

_MANIFEST = 'install.json'
_FILES = {relay_payload.PROGRAM: 'program', relay_payload.NOTICES: 'notices', 'mcp_relay.py': 'helper'}


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_interpreter_links(python: Path, stream, inputs: list[Path] | None) -> None:
    """Only enrollment's second name for the same private interpreter is allowed."""
    from _daecore_entry import managed_python_root
    from daecore.release_install import versioned_python_folder

    info = os.fstat(stream.fileno())
    if info.st_nlink == 1:
        return
    alias = python.with_name(relay_payload.PROGRAM)
    if inputs is not None:
        inputs.append(alias)
    folder = python.parent if os.name == 'nt' else python.parent.parent
    if (info.st_nlink != 2 or folder.parent != managed_python_root()
            or not versioned_python_folder(folder) or (os.name != 'nt' and python.parent.name != 'bin')
            or python == alias or not file_probe.path_exists(alias, follow_symlinks=False)
            or not os.path.samestat(info, alias.lstat())):
        raise OSError('the base Python has multiple links outside its enrolled pair')


def _expected(
    runtime: Path, source: Path, inputs: list[Path] | None = None,
) -> tuple[relay_payload.RelayPayload, dict[str, str]] | None:
    evidence = installed_distribution_evidence(runtime)
    if evidence is None:
        if file_probe.path_exists(source.parent / '_relay', follow_symlinks=False):
            raise OSError('no authoritative installation record for the bundled relay')
        return None
    if inputs is not None:
        dist = source.parent.parent / f'daecore-{evidence[1]}.dist-info'
        inputs.extend((dist, dist / 'METADATA', dist / 'RECORD', dist / 'WHEEL',
                       source.parent / '_relay' / relay_payload.PROGRAM, source.parent / '_relay' / relay_payload.NOTICES))
    payload = relay_payload.installed(*evidence)
    if payload is None:
        return None
    if source.parent != evidence[0]:
        raise OSError('ambiguous runtime relay')
    python = venv_base_python(runtime)
    if python is None:
        raise OSError('cannot find the base Python for the relay')
    if os.name == 'nt':
        python = python.with_name('pythonw.exe')
    relay_payload.require_executable(python)
    with python.open('rb') as stream:
        _check_interpreter_links(python, stream, inputs)
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return payload, {'python': str(python), 'python_sha256': digest,
                     **{key: getattr(payload, key)[0] for key in _FILES.values()}}


def _verify(slot: Path) -> dict:
    """Do not take the name of a directory, or the contents of a receipt, as proof."""
    with private_files.control_directory(slot, private=True):
        if {item.name for item in slot.iterdir()} != {*_FILES, _MANIFEST}:
            raise OSError('unexpected files in the relay folder')
        raw = private_files.read_control_bytes(slot / _MANIFEST, max_bytes=65536, private=True)
        if _digest(raw) != slot.name:
            raise OSError('the relay manifest changed')
        record = json.loads(raw)
        if not isinstance(record, dict):
            raise OSError('invalid relay manifest')
        relay_payload.require_executable(slot / relay_payload.PROGRAM)
        for name, key in _FILES.items():
            data = private_files.read_control_bytes(slot / name, max_bytes=128 * 1024 * 1024, private=True)
            if _digest(data) != record.get(key):
                raise OSError(f'the private relay file {name} changed')
        record.pop('instance', None)
        return record


def _matches(slot: Path, expected: dict) -> bool:
    try:
        return _verify(slot) == expected
    except (OSError, RuntimeError, ValueError):
        return False


def _prepare(root: Path, current: Path | None, package: Path, payload: relay_payload.RelayPayload, expected: dict) -> Path:
    if current is not None and _matches(current, expected):
        return current
    # A failed copy, or even a damaged program still running in another
    # session, must never force in-place replacement. Publish a fresh set.
    raw = json.dumps(expected, sort_keys=True).encode()
    slot = root / _digest(raw)
    if file_probe.path_exists(slot, follow_symlinks=False):
        if _matches(slot, expected):
            return slot
        raw = json.dumps(dict(expected, instance=uuid.uuid4().hex), sort_keys=True).encode()
        slot = root / _digest(raw)
    files = dict(zip(_FILES, payload.read(package), strict=True))
    private_files.create_private_directory(slot)
    with private_files.control_directory(slot, private=True) as parent:
        for name, data in {**files, _MANIFEST: raw}.items():
            mode = 0o700 if name == relay_payload.PROGRAM else 0o600
            if os.name == 'nt':
                fd = private_files.open_private(slot / name)
            else:
                fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode, dir_fd=parent)
            with os.fdopen(fd, 'wb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        sync_parent(slot / _MANIFEST)
    sync_parent(slot)
    if _verify(slot) != expected:
        raise OSError('the staged relay differs from the app')
    return slot


def _collect(root: Path, parent: int | None, keep: set[Path | None]) -> None:
    """Only reclaim intact, idle copies. A launch may still be opening the previous command."""
    for slot in root.iterdir():
        if slot in keep or not _relay_link.slot_name(slot.name):
            continue
        try:
            _verify(slot)
            with private_files.control_directory(slot, private=True) as folder, (
                private_files.control_descriptor(slot / _MANIFEST, share_delete=True)
            ) as fd, os.fdopen(fd, 'rb', closefd=False) as pin, held_lock.hold_file_lock(pin):
                # The running relay holds a shared lock until its pipe closes.
                # Unlink the program first so a Windows image lock stops collection.
                for name in (*_FILES, _MANIFEST):
                    if os.name == 'nt':
                        (slot / name).unlink()
                    else:
                        os.unlink(name, dir_fd=folder)
            if os.name == 'nt':
                slot.rmdir()
            else:
                os.rmdir(slot.name, dir_fd=parent)
        except (OSError, ValueError, RuntimeError):
            # In use, damaged, or not ours. Never recurse into an unknown folder.
            continue


def publish(runtime: Path, source: Path, root: Path) -> None:
    """The caller holds host authority. Updates and rollback share this selection."""
    try:
        expected = _expected(runtime, source)
        if expected is None:
            # An ordinary Python install has no native publication. Let the
            # script publisher explain a missing or obstructed destination.
            if not file_probe.path_is_dir(root.parent) or not file_probe.path_exists(root, follow_symlinks=False):
                return
        if not root.is_absolute():
            raise OSError('the private relay location must be absolute')
        with private_files.control_directory(root.parent, create=True, trusted=True):
            if not file_probe.path_exists(root, follow_symlinks=False):
                private_files.create_private_directory(root)
        with private_files.control_directory(root, private=True) as parent:
            lock = held_lock.acquire_held_lock(root / 'publish.lock')
            if lock is None:
                raise OSError('another relay publication is in progress')
            with lock:
                previous = _relay_link.selected(root, parent)
                if previous is not None and file_probe.path_exists(previous, follow_symlinks=False):
                    # A correctly spelled target can itself be an alias.
                    with private_files.control_directory(previous, private=True):
                        pass
                target = None
                if expected is not None:
                    target = _prepare(root, previous, source.parent, *expected)
                if target is None:
                    _relay_link.switch(root, parent, previous, None)
                else:
                    with private_files.control_directory(target, private=True):
                        _relay_link.switch(root, parent, previous, target)
                _collect(root, parent, {previous, target})
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeCustodyError(f'cannot publish the bundled relay: {exc}') from exc


def inspect(
    runtime: Path, source: Path, root: Path, inputs: list[Path], *, required: bool = False,
) -> str | None:
    """Check the same installation without creating, repairing or collecting anything."""
    inputs.append(source.parent / '_relay')
    try:
        expected = _expected(runtime, source, inputs)
        if expected is None:
            return 'the selected app has no bundled relay' if required else None
        inputs.extend((root, root / 'active', runtime / 'pyvenv.cfg', Path(expected[1]['python'])))
        with private_files.control_directory(root, private=True) as parent:
            selected = _relay_link.selected(root, parent)
            if selected is None:
                return 'the permanent relay command is missing'
            inputs.extend((selected, *(selected / name for name in (*_FILES, _MANIFEST))))
            if _verify(selected) != expected[1]:
                return 'the permanent relay command belongs to a different app'
    except (OSError, RuntimeError, ValueError) as exc:
        return f'cannot verify the permanent relay command: {exc}'
    return None
