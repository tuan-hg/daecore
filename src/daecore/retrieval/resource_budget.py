"""One process-wide search cache budget, including SQLite readers and attachments."""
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


def search_cache_budget() -> dict:
    """Configured ceilings, not a claim that every cache is resident or full.

    Each index reader may also attach the canonical database, in addition to
    the canonical reader that verifies its snapshot. Account for both caches.
    At least a quarter of the envelope remains outside configured caches.
    """
    components = {
        'dense': DENSE_CACHE_BYTES,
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
    return {'limit_bytes': SEARCH_CACHE_LIMIT_BYTES, 'configured_bytes': configured,
            'headroom_bytes': SEARCH_CACHE_LIMIT_BYTES - configured, 'components': components}
