"""Shared store access for memory commands."""
from __future__ import annotations


def _memory_store():
    from daecore.config import load_config
    from daecore.inference.memory_budget import pin_gpu_reserve_mb
    from daecore.memory.store import MemoryStore

    config = load_config()
    pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
    return MemoryStore(config)
