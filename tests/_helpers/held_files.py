"""Files that another program holds open: make their reads fail, or wait until they are free."""
from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

import pytest


@contextmanager
def held_open(path: Path):
    """Fail every open, through the checked reader, of a file with ``path``'s name, as an open fails while another
    program holds the file."""
    from daecore import source_capture

    real = source_capture.open_checked_regular

    def refuse(target, *args, **kwargs):
        if Path(target).name == path.name:
            raise PermissionError(13, 'The process cannot access the file', str(target))
        return real(target, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(source_capture, 'open_checked_regular', refuse)
        yield


def move_when_free(source: Path, target: Path) -> Path:
    """Move a file that a running program may be reading. Windows refuses while it is open."""
    deadline = time.monotonic() + 10
    while True:
        try:
            return source.replace(target)
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(.01)
