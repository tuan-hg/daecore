"""The move that put Daecore where it is, and what is left of the folder it moved from.

The move's record is kept for as long as the record of Daecore's location still comes from that
move. The old folder therefore stays known after it is gone: Doctor names programs still pointed
at it, and status says what is left there. The next move, or setup recording the location again,
ends that, and the record is then released like any other.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe, home_pointer
from daecore.daemon.relocation.copy import (
    AWAITING_COMPLETION,
    RECORD_WAIT_SEC,
    read_relocation_record,
    relocation_record_path,
    relocation_work_home,
)
from daecore.daemon.relocation.state import relocation_paths_equal
from daecore.lock_wait import entered_when_free
from daecore.operation_files.work_area import WorkArea
from daecore.relay_support.startup_files import SET_ASIDE_MARKER_NAME

REMEMBERED = 'Kept so Doctor and status can name the folder the last move left; released by the next move.'
# How many names a report lists. The scan stops one past it, so "and more" is known without
# reading a folder someone filled.
LEFT_NAMES_SHOWN = 8


@dataclass(frozen=True)
class OldFolder:
    """The folder the last move left, as it is on disk now."""

    path: Path
    moved_to: Path
    payload_bytes: int | None
    removed: bool
    """Everything the move carried is gone; only what was never Daecore's can still be there."""
    waiting: str | None
    """Why removal has not finished, when a pass stopped on something."""
    left: tuple[str, ...]
    """Names still in the folder that the move did not carry, up to :data:`LEFT_NAMES_SHOWN`."""
    more: bool

    @property
    def visible(self) -> bool:
        """Whether there is anything to tell a person: removal still to finish, or files left."""
        return bool(self.left) or not self.removed

    def as_dict(self) -> dict:
        return {'path': str(self.path), 'moved_to': str(self.moved_to), 'payload_bytes': self.payload_bytes,
                'removed': self.removed, 'waiting': self.waiting, 'left': list(self.left), 'more': self.more}


def last_move_journal() -> str | None:
    """The journal id of the move the location record comes from, or ``None`` when no move wrote it.

    A damaged location record raises ``ValueError``: whether a move wrote it is then unknown.
    """
    move = home_pointer.recorded_move()
    return None if move is None else move[1]


def last_move_record() -> dict | None:
    """The record of the move that put Daecore where the location record says it is."""
    move = home_pointer.recorded_move()
    if move is None:
        return None
    home, journal = move
    try:
        record = read_relocation_record(journal, wait=RECORD_WAIT_SEC)
    except RuntimeError:
        return None  # No valid journal id, or a record this release cannot read: nothing is remembered.
    if record is None or record['phase'] != 'activated' or not relocation_paths_equal(record['target'], home):
        return None
    return record


def _left_behind(folder: Path) -> tuple[tuple[str, ...], bool]:
    """Top-level names in the old folder other than its marker; a folder there counts once."""
    names = []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.name != SET_ASIDE_MARKER_NAME:
                    names.append(entry.name)
                    if len(names) > LEFT_NAMES_SHOWN:
                        break
    except OSError:
        return (), False  # Gone, or on a drive that is not reachable now.
    names.sort()
    return tuple(names[:LEFT_NAMES_SHOWN]), len(names) > LEFT_NAMES_SHOWN


def _waiting(journal: str) -> str | None:
    area, path = WorkArea(relocation_work_home()), relocation_record_path(journal)
    try:
        with entered_when_free(lambda: area.open(path, timeout=0), seconds=RECORD_WAIT_SEC) as group:
            reason = group.reason
    except (OSError, RuntimeError, ValueError):
        return None
    return None if reason in {AWAITING_COMPLETION, REMEMBERED} else reason


def old_folder() -> OldFolder | None:
    """What a person should know about the folder the last move left, or ``None`` when nothing is.

    Read from disk each time, with one bounded listing of the old folder, and never an error: a
    report that cannot be made is left out.
    """
    try:
        record = last_move_record()
    except (OSError, ValueError):
        return None
    if record is None or record['method'] == 'rename':
        return None  # A rename left no folder behind: the folder itself moved.
    path = Path(record['source'])
    removed =(record['retirement'] or {}).get('released') is True
    if removed:
        left, more = _left_behind(path)
        waiting = None
    else:
        left, more = (), False
        if not file_probe.path_exists(path, follow_symlinks=False):
            return None  # Already gone; the pass that notes it has not run yet.
        waiting = _waiting(record['journal_id'])
    return OldFolder(path, Path(record['target']), record['payload_bytes'], removed, waiting, left, more)
