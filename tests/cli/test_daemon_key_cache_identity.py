"""Identity and rotation invariants of the master/project-key cache.

The cache is a mutable module-level singleton owned by
``daemon_commands.key_cache``. Serve's bootstrap leg sets the master key on
it and the daemon hot path derives project keys from it; if the facade (or
the serve module) ever re-instantiates the cache instead of re-binding the
same object, bootstrap sets the master on one object while consumers read
another, and every derivation fails "before master key bootstrap".
"""
from __future__ import annotations

import pytest


def test_project_key_cache_is_one_object_across_facade_and_serve():
    import daecore.cli.commands.daemon as facade
    from daecore.cli.commands.daemon import key_cache, serve

    assert facade._PROJECT_KEY_CACHE is key_cache._PROJECT_KEY_CACHE
    assert serve._PROJECT_KEY_CACHE is key_cache._PROJECT_KEY_CACHE
    assert type(facade._PROJECT_KEY_CACHE) is key_cache._ProjectKeyCache


def test_master_rotation_invalidates_cached_project_derivations():
    from daecore.cli.commands.daemon.key_cache import _ProjectKeyCache

    cache = _ProjectKeyCache()
    cache.set_master(b'A' * 32)
    first = cache.get_project_key('ws-1')
    # Derive-once contract: the second read returns the cached object.
    assert cache.get_project_key('ws-1') is first

    # Master rotation MUST invalidate per-project derivations.
    cache.set_master(b'B' * 32)
    assert cache.get_project_key('ws-1') != first

    cache.clear()
    assert not cache.has_master()
    with pytest.raises(RuntimeError, match='before master key bootstrap'):
        cache.get_project_key('ws-1')
