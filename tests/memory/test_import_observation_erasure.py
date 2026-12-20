"""Forgetting an exact instance removes only its local transfer observations."""
from contextlib import closing
from types import SimpleNamespace

import pytest

from daecore.memory.store import MemoryStore


@pytest.mark.usefixtures('canonical_store_authority')
def test_erase_and_retry_leave_only_observations_for_surviving_instances(tmp_path):
    config = SimpleNamespace(repo_root=tmp_path / 'project', memory_root=tmp_path / 'home' / 'memory')
    with closing(MemoryStore(config)) as store:
        first = store.remember('An earlier saved version.').record
        other = store.remember('This memory stays here.').record
        database = store.database
        conn = database._connection()

        def keys():
            return {row[0] for row in conn.execute("SELECT key FROM daecore_meta WHERE key GLOB 'import_observation:*'")}

        def retain(record):
            key = 'import_observation:' + record.incarnation_id
            with conn:
                conn.execute("INSERT INTO daecore_meta(key,value) VALUES(?,?)", (key, '{"revision":null,"kept":[]}'))
            return key

        old, kept = retain(first), retain(other)
        assert keys() == {old, kept}
        target = {first.id: first.incarnation_id}
        database.commit_erasure(target)
        assert keys() == {kept}
        later = store.remember(first.content).record
        assert later.id == first.id and later.incarnation_id != first.incarnation_id
        current = retain(later)
        database.commit_erasure(target)
        assert keys() == {kept, current}
        assert store.get(first.id).incarnation_id == later.incarnation_id
