"""Small installed-interpreter probes; never imports the checkout's product."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import time
from pathlib import Path


def _physical(path: Path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise ValueError('rehearsal path is linked')
    return info


def _inside(path: Path, root: Path) -> Path:
    path, root = Path(os.path.abspath(path)), root.resolve(strict=True)
    if not path.is_relative_to(root) or path == root:
        raise ValueError('rehearsal path escaped its sandbox')
    current = root
    for part in path.relative_to(root).parts:
        current /= part
        try:
            _physical(current)
        except FileNotFoundError:
            break
    return path


def _publish(path: Path, value: dict) -> None:
    temporary = path.with_suffix('.writing')
    temporary.write_text(json.dumps(value), encoding='utf-8')
    temporary.replace(path)


def hold(directory: str) -> None:
    """Rely on the installed .pth pin, including before importing Daecore."""
    target = Path(directory)
    pinned_at_startup = getattr(sys, '_daecore_runtime_pin', None) is not None
    import daecore

    _publish(target / 'ready.json', {
        'pid': os.getpid(), 'prefix': sys.prefix, 'module': daecore.__file__,
        'startup_pin': pinned_at_startup,
    })
    deadline = time.monotonic() + 7200
    while not (target / 'release').exists():
        if time.monotonic() >= deadline:
            raise TimeoutError('predecessor holder was never released')
        time.sleep(0.05)
    # Import a module first used after the updater and collector ran.
    from daecore.resources import read_resources

    _publish(target / 'done.json', {'late_import': callable(read_resources)})


def checkpoint_digest(path: Path) -> str:
    """Hash the complete synthetic backup; unreadable or linked input fails."""
    digest = hashlib.sha256()
    count = 0

    def unreadable(error):
        raise error

    for directory, folders, files in os.walk(path, followlinks=False, onerror=unreadable):
        folders.sort()
        for name in sorted(folders + files):
            entry = Path(directory) / name
            info = _physical(entry)
            count += 1
            if count > 10000:
                raise ValueError('checkpoint proof exceeded its entry bound')
            digest.update(entry.relative_to(path).as_posix().encode('utf-8') + b'\0')
            if stat.S_ISREG(info.st_mode):
                with entry.open('rb') as handle:
                    digest.update(hashlib.file_digest(handle, 'sha256').digest())
            elif not stat.S_ISDIR(info.st_mode):
                raise ValueError('checkpoint contains a non-file entry')
    if not count:
        raise ValueError('checkpoint proof is empty')
    return digest.hexdigest()


def inspect_retirement(home: Path, root: Path, predecessor: Path, identity) -> dict:
    """A renamed runtime is still retained until its detached directory is gone."""
    from daecore.operation_files.work_area import WorkArea

    locations = []

    def inspect(path):
        _inside(path, root)
        try:
            info = _physical(path)
        except FileNotFoundError:
            return
        if (info.st_dev, info.st_ino) == tuple(identity):
            locations.append(str(path))

    inspect(predecessor)
    area = WorkArea(home)
    for work in (area, *area.external_areas()):
        _inside(work.root, root)
        if not work.root.exists():
            continue
        with os.scandir(work.root) as groups:
            for count, group in enumerate(groups):
                if count >= 4096:
                    raise ValueError('runtime retirement census exceeded its entry bound')
                if not group.name.startswith('runtime-prune-'):
                    continue
                path = _inside(Path(group.path), root)
                payload = _inside(path / 'payload', root)
                try:
                    with os.scandir(payload) as entries:
                        for index, entry in enumerate(entries):
                            if index >= 1024:
                                raise ValueError('runtime payload census exceeded its entry bound')
                            inspect(Path(entry.path))
                except FileNotFoundError:
                    continue
    return {'locations': locations, 'physically_absent': not locations}


def probe(operation: str, *, root: str, home: str, **arguments) -> dict:
    from daecore.paths import home as product_home

    root, home = Path(root), Path(home)
    _inside(home, root)
    if product_home().resolve() != home.resolve():
        raise ValueError('installed probe is addressing a different home')
    if operation == 'due':
        from daecore.daemon.scheduler import default_state_path
        from daecore.resources import FILENAME

        # Fixture preparation while stopped, not a private cleanup dispatch.
        for path in (default_state_path(), home / FILENAME):
            _inside(path, root)
            path.unlink(missing_ok=True)
        return {'scheduler_due': True}
    if operation == 'gate':
        from daecore.runtime_use import RuntimeUsePin

        predecessor = _inside(Path(arguments['predecessor']), root)
        try:
            with RuntimeUsePin(predecessor, exclusive=True):
                return {'exclusive': True}
        except OSError as exc:
            return {'exclusive': False, 'error_type': type(exc).__name__}
    if operation == 'retirement':
        return inspect_retirement(home, root, Path(arguments['predecessor']), arguments['identity'])
    if operation == 'unsupported':
        from daecore.backup.checkpoint.contracts import (
            CHECKPOINT_SCHEMA_VERSION,
            MANIFEST_DIGEST_NAME,
            MANIFEST_NAME,
            canonical_json_bytes,
        )

        source = _inside(Path(arguments['checkpoint']), root)
        destination = _inside(home / 'recovery' / 'checkpoints' / 'unsupported-rehearsal', root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise ValueError('unsupported fixture already exists')
        manifest = json.loads((source / MANIFEST_NAME).read_text(encoding='utf-8'))
        manifest['schema_version'] = CHECKPOINT_SCHEMA_VERSION + 1
        encoded = canonical_json_bytes(manifest)
        (source / MANIFEST_NAME).write_bytes(encoded)
        (source / MANIFEST_DIGEST_NAME).write_text(hashlib.sha256(encoded).hexdigest(), encoding='ascii')
        source.rename(destination)
        return {'path': str(destination), 'digest': checkpoint_digest(destination)}
    if operation == 'checkpoint':
        return {'digest': checkpoint_digest(_inside(Path(arguments['checkpoint']), root))}
    raise ValueError(f'unknown storage probe: {operation}')
