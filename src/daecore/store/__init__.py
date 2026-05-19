"""App-level write queue and MemTable for Daecore.

Provides crash-safe buffering of `daecore_remember` writes ahead of the
durable JSONL memory store. See write_queue.py for the full design.
"""
from daecore.store.write_queue import (
    MemTableFullError,
    WriteQueue,
)

__all__ = [
    'MemTableFullError',
    'WriteQueue',
]
