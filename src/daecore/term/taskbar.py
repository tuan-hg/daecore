"""Progress on Windows Terminal's tab and taskbar button, for work that a person leaves running."""
from __future__ import annotations

import os
from contextlib import suppress

from daecore.term.events import ProgressEvent
from daecore.term.output import is_terminal

# learn.microsoft.com/windows/terminal/tutorials/progress-bar-sequences
_HIDDEN, _SHARE, _BUSY = 0, 1, 3


class Taskbar:
    """What one running row tells the terminal around it. Only Windows Terminal hears it: another terminal can show the
    same code as a message."""

    def __init__(self, stream) -> None:
        self._stream = stream if os.environ.get('WT_SESSION') and is_terminal(stream) else None
        self._told = (_HIDDEN, 0)

    def show(self, event: ProgressEvent) -> None:
        if event.total:
            self._tell(_SHARE, int(event.reach * 100 // event.total))
        else:
            self._tell(_BUSY)

    def clear(self) -> None:
        self._tell(_HIDDEN)

    def _tell(self, state: int, percent: int = 0) -> None:
        if self._stream is None or (state, percent) == self._told:
            return
        self._told = state, percent
        # The work never fails because its terminal went away.
        with suppress(OSError, ValueError):
            self._stream.write(f'\x1b]9;4;{state};{percent}\x07')
            self._stream.flush()


__all__ = ['Taskbar']
