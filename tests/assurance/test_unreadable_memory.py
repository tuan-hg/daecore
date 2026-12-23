"""Doctor keeps warning about an unreadable memory until a fix it names clears it."""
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


def _links_health():
    from daecore.assurance_runtime.builtin import build_builtin_catalog

    return build_builtin_catalog().health_contracts['memory.lifecycle.health']


@pytest.mark.parametrize('fix', ['forget', 'restore'])
def test_forgetting_or_restoring_clears_an_unreadable_memory(tmp_path, monkeypatch, fix):
    from daecore.doctor.findings import action_for_reason
    from daecore.memory.assurance_provider import MemoryLifecycleProvider, MemoryReading

    home = tmp_path / 'destination'
    master = bootstrap_master(home=home).key
    config = _config(home)
    engine, checkpoint = CanonicalCheckpointEngine(home, master), tmp_path / 'before-the-damage'
    health = _links_health()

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


@pytest.mark.usefixtures('canonical_store_authority')
def test_an_unreadable_memory_stays_reported_after_a_read_sets_it_aside(tmp_path) -> None:
    """The first read of a damaged memory withholds it from every later one, so nothing else would say it is lost."""
    from daecore.memory.assurance_provider import MemoryLifecycleProvider, MemoryReading
    from daecore.memory.canonical.database import CanonicalDatabase
    from tests._helpers.records import make_created_event, make_record

    master = b'm' * 32
    database = CanonicalDatabase(tmp_path / 'projects' / 'default', derive_memory_key(master))
    readable, damaged = make_record('A memory that stays readable.'), make_record('A memory that gets damaged.')

    def check(observe):
        return getattr(MemoryLifecycleProvider(MemoryReading(tmp_path, master)), observe)

    def monitor_and_doctor():
        health = _links_health()
        return check('observe')(health), check('observe_campaign')(health, None)

    try:
        for record in (readable, damaged):
            database.commit_remember(record, make_created_event(record.id, at=record.created_at))
        assert [result.verdict.value for result in monitor_and_doctor()] == ['pass', 'pass']
        conn = database._connection()
        conn.execute("UPDATE records SET payload='{' WHERE id=?", (damaged.id,))
        conn.commit()
        assert database.get_record(damaged.id) is None and database.get_record(readable.id) is not None

        # A warning, since setup takes a failed Doctor for a failed setup and every other memory still works.
        for result in monitor_and_doctor():
            assert (result.verdict.value, result.reason_code) == ('warn', 'memory_record_unreadable')
            assert result.counts['holds'] == 1 and result.details == (damaged.id,)
    finally:
        database.close()


def test_damage_no_read_has_met_outranks_an_unreadable_memory_already_set_aside() -> None:
    from daecore.memory.assurance_provider import (
        MemoryInspection,
        MemoryLifecycleProvider,
        MemoryReading,
    )

    inspection = MemoryInspection(present=True, record_count=3, consistency_faults=1, held_records=('mem_1',))
    check = MemoryLifecycleProvider(MemoryReading('.', b'm' * 32, inspector=lambda: inspection))
    result = check.observe(_links_health())
    assert (result.verdict.value, result.reason_code) == ('fail', 'memory_consistency_failed')
    assert result.details == ()
