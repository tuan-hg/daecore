"""Hold a work record as background cleanup does."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path

from daecore._exclusive_lock import LockHeldError
from daecore.operation_files.work_area import WorkArea


@contextmanager
def held_until_found_busy(monkeypatch, area: WorkArea, record: Path):
    """Hold ``record`` until someone has found it busy once; yields the paths that were."""
    enter, holder, busy = WorkArea.open, ExitStack(), []
    holder.enter_context(area.open(record, timeout=0))

    @contextmanager
    def observed(self, path, **options):
        with ExitStack() as held:
            try:
                group = held.enter_context(enter(self, path, **options))
            except LockHeldError:
                busy.append(path)
                holder.close()
                raise
            yield group

    with holder, monkeypatch.context() as watching:
        watching.setattr(WorkArea, 'open', observed)
        yield busy
