"""One process-wide search cache budget, including SQLite readers and attachments.

The 1.5 GiB envelope is the contract on the 16 GiB minimum host and the floor
everywhere. A larger host earns a larger envelope from its actual memory so a
larger corpus can stay resident; a smaller reading of available memory never
lowers the floor, because pressure is handled by eviction, not by a narrower
result. Ranking never depends on the envelope.
"""
from __future__ import annotations

from dataclasses import dataclass

from daecore import envconf
from daecore.storage.read_pool import (
    PAYLOAD_PAGE_CACHE_KIB,
    READ_PAGE_CACHE_KIB,
    READ_POOL_CAPACITY,
)

SEARCH_CACHE_LIMIT_BYTES = 1536 << 20
DENSE_CACHE_BYTES = 1056 << 20
FIRST_STAGE_CACHE_BYTES = 4 << 20
RERANK_CACHE_BYTES = 4 << 20
ACTIVITY_CACHE_BYTES = 1 << 20
INDEX_PAGE_CACHE_KIB = 2 * 1024
# Memory outside every configured cache: Python object overhead, WAL pages,
# NumPy temporaries and concurrent request buffers. Kept as a fraction so a
# larger envelope keeps the same relative slack.
HEADROOM_FRACTION = 0.25
# Host derivation: the minimum host is 16 GiB; every byte above it adds half
# a byte to the envelope, never beyond this share of physical memory.
MINIMUM_HOST_BYTES = 16 << 30
HOST_GROWTH_FRACTION = 0.5
HOST_SHARE_CAP = 0.35


def dense_share(limit_bytes: int) -> int:
    """The dense cache for an envelope: the minimum-host constant plus the extra minus headroom.

    Fixed caches do not grow with the envelope, so every byte above the floor
    reaches the dense cache except the headroom fraction.
    """
    extra = max(0, int(limit_bytes) - SEARCH_CACHE_LIMIT_BYTES)
    return DENSE_CACHE_BYTES + int(extra * (1 - HEADROOM_FRACTION))


@dataclass(frozen=True)
class SearchBudget:
    """One host ceiling and the initial allocation under its available memory."""

    limit_bytes: int
    dense_bytes: int
    initial_dense_bytes: int
    source: str
    ram_total_bytes: int | None
    ram_available_bytes: int | None


def plan_search_budget(ram_total_bytes: int | None, ram_available_bytes: int | None, *,
                       ram_reserve_bytes: int, override_bytes: int = 0) -> SearchBudget:
    """Derive the envelope for this host; pure, so the same inputs give the same budget.

    ``override_bytes`` above zero fixes the envelope. Otherwise the floor grows
    with physical memory above the minimum host, capped at a share of it, and
    limits the initial allocation to available memory after the host reserve.
    That transient reading does not lower the host ceiling: pressure recovery
    may later grow toward it. Neither envelope drops below the floor.
    """
    floor = SEARCH_CACHE_LIMIT_BYTES
    if override_bytes > 0:
        limit, source = max(floor, int(override_bytes)), 'override'
    elif not ram_total_bytes or ram_total_bytes <= 0:
        limit, source = floor, 'floor'
    else:
        grown = floor + max(0, ram_total_bytes - MINIMUM_HOST_BYTES) * HOST_GROWTH_FRACTION
        limit = int(min(grown, ram_total_bytes * HOST_SHARE_CAP))
        source = 'host'
        if limit <= floor:
            limit, source = floor, 'floor'
    initial = limit
    if override_bytes <= 0 and ram_available_bytes is not None:
        initial = max(floor, min(limit, int(ram_available_bytes - ram_reserve_bytes)))
    return SearchBudget(limit_bytes=limit, dense_bytes=dense_share(limit), initial_dense_bytes=dense_share(initial), source=source,
                        ram_total_bytes=ram_total_bytes, ram_available_bytes=ram_available_bytes)


def derive_search_budget() -> SearchBudget:
    """The envelope for this process from the operator override, else the host's memory."""
    override = int(envconf.get('DAECORE_SEARCH_CACHE_MB')) << 20
    total = available = None
    try:
        import psutil

        memory = psutil.virtual_memory()
        total, available = int(memory.total), int(memory.available)
    except Exception:  # noqa: BLE001 - a failed reading plans the floor, which health reports as the source
        pass
    return plan_search_budget(total, available, ram_reserve_bytes=ram_reserve_bytes(), override_bytes=override)


def ram_reserve_bytes() -> int:
    """Host memory kept free of the search cache: the one residency reserve rule, in bytes."""
    from daecore.inference.residency import ram_reserve_mb

    return int(ram_reserve_mb()) << 20


def activate_search_budget(budget: SearchBudget | None = None) -> SearchBudget:
    """Bind this process to one envelope: derive it unless given, size the dense cache, remember it for health.

    The dense cache carries the active budget; a process that never activates
    one runs at the floor, which is what its caches are sized to by construction.
    """
    from daecore.retrieval import dense

    budget = derive_search_budget() if budget is None else budget
    dense.configure_capacity(budget.dense_bytes, budget=budget)
    return budget


def search_cache_budget() -> dict:
    """Configured ceilings, not a claim that every cache is resident or full.

    Reports the active envelope, or the floor when none was activated, with
    the dense cache's live ceiling as its component and the planned share
    beside it: a pressure shrink lowers the live ceiling below the plan until
    memory recovers. Each index reader may also attach the canonical database,
    in addition to the canonical reader that verifies its snapshot. Account
    for both caches. At least a quarter of the envelope remains outside
    configured caches.
    """
    from daecore.retrieval import dense

    limit, planned, source, total, available = SEARCH_CACHE_LIMIT_BYTES, DENSE_CACHE_BYTES, 'floor', None, None
    live, budget = dense.DENSE_CACHE.capacity, dense.DENSE_CACHE.budget
    if budget is not None:
        limit, planned = budget.limit_bytes, budget.dense_bytes
        source, total, available = budget.source, budget.ram_total_bytes, budget.ram_available_bytes
    # Every other cache keeps its configured ceiling whatever the envelope.
    components = {
        'dense': live,
        'first_stage': FIRST_STAGE_CACHE_BYTES,
        'rerank': RERANK_CACHE_BYTES,
        'activity': ACTIVITY_CACHE_BYTES,
        'index_readers': READ_POOL_CAPACITY * INDEX_PAGE_CACHE_KIB * 1024,
        'index_metadata_reader': READ_PAGE_CACHE_KIB * 1024,
        'shared_payload_readers': (READ_POOL_CAPACITY + 1) * PAYLOAD_PAGE_CACHE_KIB * 1024,
        'canonical_readers': READ_POOL_CAPACITY * READ_PAGE_CACHE_KIB * 1024,
        'canonical_attachments': READ_POOL_CAPACITY * READ_PAGE_CACHE_KIB * 1024,
    }
    configured = sum(components.values())
    return {'limit_bytes': limit, 'configured_bytes': configured,
            'headroom_bytes': limit - configured, 'components': components, 'dense_planned_bytes': planned,
            'source': source, 'ram_total_bytes': total, 'ram_available_bytes': available}
