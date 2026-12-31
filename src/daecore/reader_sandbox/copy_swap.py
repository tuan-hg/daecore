"""Swap a runtime's private reader copy, so that a stop at any step leaves the new copy or the old one to go on with."""
from __future__ import annotations

import time

from daecore.file_replace import held_by_another_program
from daecore.private_files import control_directory
from daecore.reader_sandbox import access
from daecore.reader_sandbox.private_copy import unknown_copy


class CopySwap:
    """One runtime's swap. ``save`` stores the runtime's note, which names both copies before either is moved."""

    def __init__(self, copy, note, sid, save):
        self._copy, self._note, self._sid, self._save = copy, note, sid, save

    def finish(self):
        """End a swap that stopped: keep the new copy where it arrived, or put the old one back."""
        note = self._note
        if note.previous_tree is None:
            return
        with control_directory(self._copy.runtime):
            standing = access.standing(self._copy.root)
            if standing is not None and standing == note.tree:
                self._discard_previous()
            else:
                note.tree = self._restore_previous(standing)
            note.previous_tree = None
            self._save()

    def publish(self, staged):
        """Put a checked copy in place of the one there now."""
        copy, note = self._copy, self._note
        replaced = note.tree if copy.present(note.tree) else None
        # The backup's name is fixed and outside disposable work until the new copy is in place.
        if replaced is not None and access.standing(copy.previous) is not None:
            raise OSError(unknown_copy(copy.previous))
        note.previous_tree, note.tree = replaced, access.identity(staged)
        self._save()
        try:
            if replaced is not None:
                _move(copy.root, copy.previous, replaced)
            _move(staged, copy.root, note.tree)
        finally:
            self.finish()

    def _discard_previous(self):
        copy, replaced = self._copy, self._note.previous_tree
        if copy.present(replaced, path=copy.previous):
            access.revoke(access.Target(copy.previous, replaced), self._sid)
            with copy.work() as payload:
                _move(copy.previous, payload / 'previous', replaced)

    def _restore_previous(self, standing):
        """The old copy, where it still is or back in its place. None when both copies are gone."""
        copy, replaced = self._copy, self._note.previous_tree
        if standing is None:
            if not copy.present(replaced, path=copy.previous):
                return None
            _move(copy.previous, copy.root, replaced)
        elif standing != replaced:
            raise OSError(unknown_copy(copy.root))
        return replaced


def _move(source, destination, expected):
    """Retry a Windows sharing conflict on the same enrolled copy. Path.rename refuses an occupied destination."""
    delays = iter((0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 2.0))
    while True:
        if access.identity(source) != expected:
            raise OSError(f'the document reader\'s copy changed before its move: {source}')
        try:
            return source.rename(destination)
        except OSError as exc:
            delay = next(delays, None)
            if delay is None or not held_by_another_program(exc):
                raise
            time.sleep(delay)
