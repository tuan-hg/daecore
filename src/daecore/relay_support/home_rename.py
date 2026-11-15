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
from pathlib import Path

from daecore import file_probe
from daecore.relay_support.home_location import home_pointer_path, read_home_pointer
from daecore.runtime_use import RuntimeUsePin

RENAME_NOTE_NAME = 'home-rename.json'
RENAME_NOTE_VERSION = 1
RENAME_NOTE_MAX_BYTES = 65536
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
                held.enter_context(RuntimeUsePin(Path(runtime), exclusive=True, home=source))
            os.rename(source, target)
    except OSError as exc:
        return f'{source} could not be renamed ({exc.strerror or exc})'
    try:
        os.replace(staged, home_pointer_path())
    except OSError as exc:
        os.rename(target, source)  # Unrecorded, so undone; a failure here is left to the interrupted-move check.
        return f'the new location could not be recorded ({exc.strerror or exc}); the folder was renamed back'
    return None
