"""Sentinel identity across the server search package facade.

``server/tools/memory.py`` and ``server/tools/recall.py`` decide "store outage
vs empty projection" with a function-level
``from daecore.server.search import MEMORY_STORE_UNAVAILABLE`` followed by an
``is`` comparison against the object ``_memory_hits_from_rows`` returned. The
sentinel is defined exactly once, in ``daecore.server.search.corpus``; if the
facade (or any future re-export) ever re-instantiates it instead of re-binding
the same object, the comparison silently never matches and a locked or corrupt
store is misreported as an empty memory projection.
"""

def test_memory_store_sentinel_is_one_object_on_every_resolution_path():
    import daecore.server.search as facade
    from daecore.server.search import corpus

    # The tools resolve the sentinel with a function-level import at call
    # time, which reads this same facade attribute.
    assert facade.MEMORY_STORE_UNAVAILABLE is corpus.MEMORY_STORE_UNAVAILABLE

    # The class rides along un-duplicated too: exactly one definition site.
    assert facade._MemoryStoreUnavailable is corpus._MemoryStoreUnavailable
    assert type(facade.MEMORY_STORE_UNAVAILABLE) is corpus._MemoryStoreUnavailable
