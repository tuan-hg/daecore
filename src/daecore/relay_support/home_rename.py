"""The note a home move leaves for the launcher that renames the home, and that rename.

A runtime that runs from inside the home cannot rename the home: it would then look for its own
modules at the old path. So a move on one filesystem prepares everything, stages the location
record that names the new folder, leaves this note in the per-user control directory, and exits
with ``RENAME_HOME_EXIT``. The launcher, which waits outside the home, renames the folder and puts
the staged record in place, which commits the move; the runtime it starts again finishes it.

The launcher embeds these definitions, so they use only the standard library and names the
launcher defines too.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from pathlib import Path

from daecore import file_probe
from daecore.relay_support.home_location import home_pointer_path, read_home_pointer
from daecore.relay_support.protocol import LIFECYCLE_LOCK_BYTE, LIFECYCLE_LOCK_NAME
from daecore.runtime_use import RuntimeUsePin

RENAME_NOTE_NAME = 'home-rename.json'
RENAME_NOTE_VERSION = 1
RENAME_NOTE_MAX_BYTES = 65536
# How long the launcher waits for a lifecycle operation, such as a recovery, to let go of the lock.
RENAME_LOCK_WAIT_SECONDS = 30.0
_RENAME_NOTE_FIELDS = frozenset({'version', 'journal', 'source', 'target', 'source_identity', 'runtimes',
                                 'pointer_sha256', 'sha256'})


def rename_note_path() -> Path:
    """The note sits beside the location record, in the per-user control directory."""
    return home_pointer_path().with_name(RENAME_NOTE_NAME)


def staged_pointer_path(journal: str) -> Path:
    """The location record a move stages for the launcher, beside the one it replaces."""
    return home_pointer_path().with_name(f'home-rename-{journal}.json')


def rename_note_digest(fields: dict) -> str:
    """SHA-256 over every other field, as canonical JSON."""
    covered = {name: value for name, value in fields.items() if name != 'sha256'}
    body = json.dumps(covered, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(body.encode('utf-8')).hexdigest()


def encode_rename_note(*, journal: str, source: Path, target: Path, source_identity: list[int],
                       runtimes: list[Path], pointer_sha256: str) -> bytes:
    """The exact bytes of the note, for the runtime to publish."""
    fields = {
        'version': RENAME_NOTE_VERSION, 'journal': journal, 'source': str(source), 'target': str(target),
        'source_identity': list(source_identity), 'runtimes': [str(path) for path in runtimes],
        'pointer_sha256': pointer_sha256,
    }
    fields['sha256'] = rename_note_digest(fields)
    return json.dumps(fields, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def read_rename_note() -> dict | None:
    """The sealed note, ``None`` when there is none; ``ValueError`` when it cannot be trusted."""
    try:
        with open(rename_note_path(), 'rb') as stream:
            raw = stream.read(RENAME_NOTE_MAX_BYTES + 1)
    except FileNotFoundError:
        return None
    if len(raw) > RENAME_NOTE_MAX_BYTES:
        raise ValueError('the home move note is too large')
    fields = json.loads(raw)
    if (not isinstance(fields, dict) or set(fields) != _RENAME_NOTE_FIELDS
            or fields['version'] != RENAME_NOTE_VERSION or fields['sha256'] != rename_note_digest(fields)
            or not all(isinstance(fields[name], str) for name in ('journal', 'source', 'target', 'pointer_sha256'))
            or not isinstance(fields['runtimes'], list) or not all(isinstance(item, str) for item in fields['runtimes'])
            or not (isinstance(fields['source_identity'], list) and len(fields['source_identity']) == 2
                    and all(type(item) is int for item in fields['source_identity']))):
        raise ValueError('the home move note is damaged')
    return fields


@contextlib.contextmanager
def held_lifecycle_lock(wait: float = RENAME_LOCK_WAIT_SECONDS):
    """Hold the lock maintenance recovery takes, so no recovery runs while the home is renamed.

    Only the Windows launcher, which waits for the runtime, renames on its own, and there that
    lock is one byte of ``lifecycle.lock`` beside the location record. Raises ``TimeoutError``
    when another lifecycle operation keeps it past ``wait`` seconds.
    """
    import msvcrt

    fd = os.open(home_pointer_path().with_name(LIFECYCLE_LOCK_NAME), os.O_RDWR | os.O_CREAT | os.O_BINARY, 0o600)
    try:
        deadline = time.monotonic() + wait
        while True:
            os.lseek(fd, LIFECYCLE_LOCK_BYTE, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('another Daecore operation holds the lifecycle lock') from None
                time.sleep(0.1)
        try:
            yield
        finally:
            os.lseek(fd, LIFECYCLE_LOCK_BYTE, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    finally:
        os.close(fd)


def finish_interrupted_rename(home: Path) -> Path:
    """The home to use when a move stopped between renaming the folder and recording it.

    Runs only when the recorded home is missing, so it costs nothing on a normal start. When a
    note says this folder was being renamed, the folder at the new name is the one the move
    prepared, and the record still names the old name, it puts the move's staged record in place,
    which commits the move; recovery then finishes it at the new name. Otherwise ``home`` is
    returned as it was.
    """
    if file_probe.path_exists(home, follow_symlinks=False):
        return home
    try:
        note = read_rename_note()
        if note is None or Path(note['source']) != home or read_home_pointer() != home:
            return home
        target = Path(note['target'])
        info = os.lstat(target)
        if ([info.st_dev, info.st_ino] != note['source_identity'] or file_probe.path_is_symlink(target)
                or not file_probe.path_is_dir(target, follow_symlinks=False)):
            return home
        staged = staged_pointer_path(note['journal'])
        try:
            with open(staged, 'rb') as stream:
                matches = hashlib.sha256(stream.read()).hexdigest() == note['pointer_sha256']
            if matches:
                os.replace(staged, home_pointer_path())
        except FileNotFoundError:
            pass  # Another program starting at the same moment put it in place first.
        return target if read_home_pointer() == target else home
    except (OSError, ValueError):
        return home


def rename_by_note(note: dict) -> str | None:
    """Rename the home as ``note`` says and put the staged location record in place.

    Returns ``None`` once the move is recorded, or why nothing changed. All of these must hold
    first: the recorded location still names the folder being moved, that folder is the one the
    move prepared, nothing exists at the new name, the staged record is the one the note names,
    and no program runs from the home's runtimes, which the exclusive holds prove and keep so
    while the folder is renamed. A record that cannot be put in place renames the folder back.
    """
    source, target = Path(note['source']), Path(note['target'])
    if read_home_pointer() != source:
        return 'the recorded location no longer names the folder being moved'
    try:
        info = os.lstat(source)
    except FileNotFoundError:
        return f'{source} is gone'
    if ([info.st_dev, info.st_ino] != note['source_identity'] or file_probe.path_is_symlink(source)
            or not file_probe.path_is_dir(source, follow_symlinks=False)):
        return f'{source} is not the folder the move prepared'
    if file_probe.path_exists(target, follow_symlinks=False):
        return f'{target} already exists'
    staged = staged_pointer_path(note['journal'])
    try:
        with open(staged, 'rb') as stream:
            if hashlib.sha256(stream.read()).hexdigest() != note['pointer_sha256']:
                return 'the staged location record is not the one the move wrote'
        with contextlib.ExitStack() as held:
            for runtime in note['runtimes']:
                try:
                    held.enter_context(RuntimeUsePin(Path(runtime), exclusive=True, home=source))
                except OSError as exc:
                    return f'a program is running from {runtime} ({exc.strerror or exc})'
            os.rename(source, target)
    except OSError as exc:
        return f'{source} could not be renamed ({exc.strerror or exc})'
    try:
        os.replace(staged, home_pointer_path())
    except OSError as exc:
        os.rename(target, source)  # Unrecorded, so undone; a failure here is left to the interrupted-move check.
        return f'the new location could not be recorded ({exc.strerror or exc}); the folder was renamed back'
    return None
