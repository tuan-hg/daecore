"""Publishing a candidate generation: inventory deltas, reconciliation around the switch,
the memory-store watermark, completion evidence, and interrupted-publication recovery."""
from __future__ import annotations

import sys

from daecore import term


def _clear_corpus_watcher_pause(*, scope: str | None = None) -> None:
    """Clear only pause state repaired by a completed publication."""
    try:
        from daecore.corpus_pause import clear_corpus_pause

        clear_corpus_pause(scope=scope)
    except OSError as exc:
        term.step(
            'warn',
            'Watcher remains paused',
            detail=f'index published, but the durable pause could not be cleared: {exc}',
            stream=sys.stderr,
        )
