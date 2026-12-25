"""A program that has files open, as a virus scanner does, until Daecore first waits for it."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

only_windows_refuses = pytest.mark.skipif(os.name != 'nt', reason='only Windows refuses a file that another program has open')


class Scanner:
    """It also stands in for the clock of ``daecore.lock_wait``, so a wait takes no time.

    The first pause ends the scan. A ``stuck`` scanner lets go only at the end of the test.
    """

    def __init__(self) -> None:
        self.waited = 0.0
        self.stuck = False
        self._handles: list = []

    def open(self, path: Path, *, lets: str = 'read write delete') -> None:
        """Read ``path`` and let others do what ``lets`` says. With ``delete`` they can also rename the file, but never
        the folder it is in."""
        import win32con
        import win32file

        share = sum(getattr(win32con, f'FILE_SHARE_{other.upper()}') for other in lets.split())
        self._handles.append(win32file.CreateFile(
            str(path), win32con.GENERIC_READ, share, None, win32con.OPEN_EXISTING, 0, None))

    def close(self) -> None:
        while self._handles:
            self._handles.pop().Close()

    def monotonic(self) -> float:
        return self.waited

    def sleep(self, seconds: float) -> None:
        self.waited += seconds
        if not self.stuck:
            self.close()
