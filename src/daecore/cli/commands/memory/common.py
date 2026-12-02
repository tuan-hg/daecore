"""Shared store access and memory output for CLI commands."""
from __future__ import annotations


def recent_returns_row(count: int) -> tuple[str, str]:
    from daecore import term

    return 'recall returns', f"{term.count(count, 'saved memory', 'saved memories')} in the last 30 days"


def _memory_store():
    from daecore.config import load_config
    from daecore.inference.memory_budget import pin_gpu_reserve_mb
    from daecore.memory.store import MemoryStore

    config = load_config()
    pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
    return MemoryStore(config)


def complete_memory_write(store, action):
    """Close the store without turning a committed action into a failed write."""
    try:
        result = action()
    except BaseException:
        try:
            store.close()
        except Exception:  # noqa: BLE001 - the original action failure remains authoritative
            pass
        raise
    try:
        store.close()
    except Exception:  # noqa: BLE001 - the action returned its durable outcome
        return result, 'store_close_failed_after_commit'
    return result, None
