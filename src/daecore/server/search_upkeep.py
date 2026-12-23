"""Load what a write made stale in the search cache before the next search needs it."""
from __future__ import annotations

import threading
import time
import weakref
from collections import OrderedDict
from itertools import count

from daecore import envconf, read_posture
from daecore.relay_support.diagnostics import stderr_note
from daecore.server.work import ServingClosed

QUIET_SECONDS = 0.5
# On a large index a load can take seconds. It rests nine times as long, so it never uses more than a tenth of the time.
REST_PER_WORK = 9
UNUSED_AFTER_SECONDS = 2 * 60 * 60
FILTERS_KEPT = 4
_SLICE_SECONDS = 0.1


class SearchUpkeep:
    """At most one load runs, and at most one more is owed."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._serving = lambda: None
        self._filters = OrderedDict()
        self._due: float | None = None
        self._rested_at = 0.0
        self._working = False
        self._names = count(1)

    def searched(self, serving, channels, *, with_memory: bool) -> None:
        """Remember what a search of this service looked through. Only recent searches are worth loading ahead."""
        if read_posture.active():
            return
        key = tuple(channel.selection for channel in channels), with_memory
        with self._lock:
            self._serving = weakref.ref(serving)
            self._filters[key] = tuple(channels), time.monotonic()
            self._filters.move_to_end(key)
            if len(self._filters) > FILTERS_KEPT:
                self._filters.popitem(last=False)

    def index_written(self) -> None:
        """Owe a load, which one background worker does once no write has come for a moment."""
        if not envconf.get('DAECORE_SEARCH_PRELOAD'):
            return
        with self._lock:
            serving = self._serving()
            if serving is None or not self._recent():
                return
            self._due = max(time.monotonic() + QUIET_SECONDS, self._rested_at)
            if self._working:
                return
            self._working = True
        try:
            serving.run_background(f'daecore-search-upkeep-{next(self._names)}', lambda: self._work(serving))
        except Exception as exc:  # noqa: BLE001 - optional work cannot fail the write that asked for it
            self._give_up()
            if not isinstance(exc, ServingClosed):
                stderr_note(f'daecore: the search cache could not be refreshed ({exc})')

    def _recent(self) -> list:
        """Called with the lock held: the filters used lately, newest first."""
        oldest = time.monotonic() - UNUSED_AFTER_SECONDS
        return [(channels, with_memory) for (_selections, with_memory), (channels, used_at)
                in reversed(self._filters.items()) if used_at >= oldest]

    def _give_up(self) -> None:
        with self._lock:
            self._due, self._working = None, False

    def _next_wait(self) -> float | None:
        """Seconds until the owed load may start, None when nothing is owed and the worker ends."""
        with self._lock:
            if self._due is None:
                self._working = False
                return None
            wait = self._due - time.monotonic()
            if wait <= 0:
                self._due = None
            return wait

    def _work(self, serving) -> None:
        while (wait := self._next_wait()) is not None:
            if not _answering(serving):
                self._give_up()
            elif wait > 0:
                time.sleep(min(wait, _SLICE_SECONDS))
            else:
                self._load(serving)

    def _load(self, serving) -> None:
        from daecore.memory.canonical.errors import MemoryQueryChanged
        from daecore.retrieval.searcher import RetrievalStateChanged
        from daecore.storage.database import ReadPoolRetired

        begun = time.monotonic()
        try:
            with serving.request():
                self._load_stale_parts(serving)
        except (MemoryQueryChanged, ReadPoolRetired, RetrievalStateChanged, ServingClosed):
            pass  # Another write or a stop came first. A write owes the next load itself.
        except Exception as exc:  # noqa: BLE001 - the next search loads what is missing, as it would without this
            stderr_note(f'daecore: the search cache could not be refreshed ({exc})')
        finally:
            with self._lock:
                self._rested_at = time.monotonic() + REST_PER_WORK * (time.monotonic() - begun)

    def _load_stale_parts(self, serving) -> None:
        def outdated():
            return self._due is not None or not _answering(serving)

        searcher = serving.searcher(allow_build=False)
        if searcher is None:
            return
        searcher.preload_search_state(should_stop=outdated, pace_seconds=0.002)
        with self._lock:
            filters = self._recent()
        for channels, with_memory in filters:
            if outdated():
                return
            # An empty question finds nothing, but it reads the list of passages its filters allow and the keyword reader.
            searcher.fused_channel_search(
                '', None, channels=channels, memory_database=serving.memory_store().database if with_memory else None)


def _answering(serving) -> bool:
    """Whether the service still takes requests. Updates and other maintenance wait for its background work."""
    from daecore.daemon.drain import get_controller

    try:
        serving.check_wait()
    except ServingClosed:
        return False
    return get_controller().is_accepting_requests()


_UPKEEP = SearchUpkeep()
searched = _UPKEEP.searched
index_written = _UPKEEP.index_written
