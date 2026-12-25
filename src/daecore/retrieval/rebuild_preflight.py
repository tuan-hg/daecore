"""What a stopped build holds already, beside the index that serves now."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe


@dataclass(frozen=True)
class StoppedBuild:
    """Passages of documents that an unfinished build holds and the served index has, and its largest sources."""

    held: int
    served: int
    largest: tuple[tuple[str, int], ...]


def stopped_build(config) -> StoppedBuild | None:
    """The build that the next refresh goes on with, or ``None`` without one.

    One that cannot be read is no reason to stop: the refresh checks everything
    that it reuses.
    """
    from daecore.storage.index import connections, pointer
    from daecore.storage.index.generations import candidates

    base = Path(config.index_path)
    try:
        candidate, served = candidates.next_generation_candidate(base), pointer.resolve_index_path(base)
        if candidate is None:
            return None
        with closing(connections.open_db_readonly(candidate, allow_wal=True)) as conn:
            held = _passages(conn)
            largest = tuple((str(source), int(passages)) for source, passages in conn.execute(
                "SELECT COALESCE(NULLIF(source_path, ''), source, '<unknown>'), COUNT(*) AS passages FROM chunks "
                'WHERE memory_id IS NULL GROUP BY 1 ORDER BY passages DESC, 1 LIMIT 3'))
        if not file_probe.path_exists(served):
            return StoppedBuild(held, 0, largest)
        with closing(connections.open_db_readonly(served, allow_wal=True)) as conn:
            return StoppedBuild(held, _passages(conn), largest)
    except Exception:  # noqa: BLE001 - it only chooses a warning
        return None


def _passages(conn) -> int:
    return int(conn.execute('SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL').fetchone()[0])


__all__ = ['StoppedBuild', 'stopped_build']
