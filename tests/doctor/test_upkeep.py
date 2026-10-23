"""Passive upkeep uses admitted store snapshots and never provisions a home."""
from contextlib import closing

import pytest

from daecore.assurance_runtime.upkeep import inspect_citation_upkeep
from daecore.memory.store import MemoryStore
from daecore.security.key_material import derive_memory_key
from tests._helpers.memory_store import store_config
from tests._helpers.serving_index import create_index

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_upkeep_refuses_a_store_whose_erasure_authority_is_missing(tmp_path):
    config = store_config(tmp_path)
    home = config.memory_root.parent
    index = home / 'index.db'
    master = b'U' * 32
    with closing(MemoryStore(config, encryption_key=derive_memory_key(master))) as store:
        store.list_events()
        create_index(index)
        report = inspect_citation_upkeep(home, index, master)
        assert report == {'needs_rechecking': 0, 'gone': 0, 'changed': 0, 'moved': 0,
                          'pending': 0, 'current': 0, 'checked': 0}
        store.backend._connection().execute(
            "INSERT OR REPLACE INTO daecore_meta(key,value) VALUES ('erasure_generation_floor','1')",
        )
        store.backend._connection().commit()
        assert inspect_citation_upkeep(home, index, master) is None
    assert not (home / 'erasure.enc').exists()


def test_upkeep_does_not_create_an_absent_store(tmp_path):
    home = tmp_path / 'unprovisioned'
    assert inspect_citation_upkeep(home, home / 'index.db', b'U' * 32) is None
    assert not home.exists()
