"""Each fix Doctor names for an unreadable memory clears its warning."""
from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.memory.forget import FORGET_DELAY, execute_due_forgets, plan_forget, schedule_forget
from daecore.memory.store import MemoryStore
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
from daecore.security.key_material import bootstrap_master, derive_memory_key
from tests.backup.checkpoint._restore_fixtures import (  # noqa: F401
    _config,
    _offline_restore_host,
    _project_with,
    _restore,
)


@pytest.mark.parametrize('fix', ['forget', 'restore'])
def test_forgetting_or_restoring_clears_an_unreadable_memory(tmp_path, monkeypatch, fix):
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.doctor.findings import action_for_reason
    from daecore.memory.assurance_provider import MemoryLifecycleProvider, MemoryReading

    home = tmp_path / 'destination'
    master = bootstrap_master(home=home).key
    config = _config(home)
    engine, checkpoint = CanonicalCheckpointEngine(home, master), tmp_path / 'before-the-damage'
    health = build_builtin_catalog().health_contracts['memory.lifecycle.health']

    def doctor():
        return MemoryLifecycleProvider(MemoryReading(home, master)).observe_campaign(health, None)

    now = datetime.now(UTC)
    with (operation_scope('daecore.background.due_forget_sweep', initiator=Initiator.SCHEDULER),
          closing(MemoryStore(config, encryption_key=derive_memory_key(master))) as store):
        damaged = store.remember('The memory that gets damaged.').record
        engine.create_explicit(checkpoint)
        later = store.remember('Saved after the backup.').record
        connection = store.database._connection()
        connection.execute("UPDATE records SET payload='{' WHERE id=?", (damaged.id,))
        connection.commit()
        assert store.get(damaged.id) is None
        warned = doctor()
        assert warned.reason_code == 'memory_record_unreadable'
        # Doctor names the memory, so its owner can forget that one alone.
        assert f'daecore {"forget" if fix == "forget" else "memory restore"}' in action_for_reason(warned.reason_code)
        if fix == 'forget':
            schedule_forget(config, plan_forget(config, reference=warned.details[0]), now=now)
            assert execute_due_forgets(config, now=now + FORGET_DELAY + timedelta(seconds=1), store=store)
    if fix == 'restore':
        _project_with(monkeypatch, tmp_path)
        _restore(engine, config, checkpoint)

    assert doctor().reason_code == 'memory_lifecycle_verified'
    with closing(MemoryStore(config, encryption_key=derive_memory_key(master))) as store:
        # Restoring also undoes what was saved since the backup, which is why Doctor names forgetting first.
        assert (store.get(damaged.id) is None, store.get(later.id) is None) == (
            (True, False) if fix == 'forget' else (False, True))
