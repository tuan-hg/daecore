"""Hold a work record as background cleanup does."""
from __future__ import annotations

import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

from daecore import lock_wait
from daecore.operation_files.work_area import WorkArea


@contextmanager
def held_until_found_busy(monkeypatch, area: WorkArea, record: Path):
    """Hold ``record`` until someone first waits for a lock; yields the waits."""
    holder, waits = ExitStack(), []
    holder.enter_context(area.open(record, timeout=0))

    def wait(seconds: float) -> None:
        waits.append(seconds)
        holder.close()

    with holder, monkeypatch.context() as watching:
        watching.setattr(lock_wait, 'time', SimpleNamespace(monotonic=time.monotonic, sleep=wait))
        yield waits
