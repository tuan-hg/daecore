"""Make a file's reads fail as they do while another program holds it open."""
from __future__ import annotations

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
