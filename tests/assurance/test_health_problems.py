"""Every problem `health` names leads somewhere: its own step works, or Doctor's check reports the problem too.

Real: the health tool, the /health document and Doctor's checks, asked about one planted cause.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from daecore.doctor.findings import FINDINGS
from daecore.server.health_report.problems import HEALTH_PROBLEMS
from daecore.server.lifecycle import get_context
from daecore.storage.index.pointer import (
    generation_activation_marker,
    pointer_path,
    resolve_index_path,
)
from tests.server.test_health_tool import configured, indexed, measured, surfaces  # noqa: F401


def _doctor(provider_type, health_id, *arguments, **options):
    from daecore.assurance_runtime.builtin import build_builtin_catalog

    provider = provider_type(*arguments, **options)
    return provider.observe_campaign(build_builtin_catalog().health_contracts[health_id], None)


def _service_check(provider_type, health_id):
    """A check that reads the running service, given this process's own /health document."""
    from daecore.daemon.assurance_provider.service_reading import ServiceProbe
    from daecore.paths import home
    from daecore.server.health import build_health_snapshot

    probe = ServiceProbe(listening=True, health_valid=True, pidfile_valid=True, report=build_health_snapshot())
    return _doctor(provider_type, health_id, home(), reading=lambda: probe)


def _store_check(provider_type, health_id):
    from daecore.memory.assurance_provider import MemoryReading
    from daecore.paths import home
    from daecore.security.key_material import bootstrap_master

    return _doctor(provider_type, health_id, MemoryReading(home(), bootstrap_master(home=home()).key))


def _failed_sync(monkeypatch):
    from daecore.daemon.assurance_provider.service_checks import MemoryImportsProvider
    from daecore.server.watch.native_sync import NativeSync

    monkeypatch.setattr(NativeSync, 'sync_failures', lambda self: (['note.md: cannot be read'], 1))
    return lambda: _service_check(MemoryImportsProvider, 'background.memory-imports.health')


def _timeouts(_monkeypatch):
    from daecore.daemon.assurance_provider.service_checks import SearchTimeoutsProvider
    from daecore.observability import rolling

    for _ in range(2):
        rolling.record_search_timeout({'reranking_ms': 29_000.0})
    return lambda: _service_check(SearchTimeoutsProvider, 'background.search-timeouts.health')


def _saved(change) -> None:
    from daecore.memory.store import MemoryStore

    store = MemoryStore(get_context().config())
    try:
        record = store.remember('A memory this test damages.').record
        connection = store.database._connection()
        change(connection, record.id)
        connection.commit()
        store.get(record.id)
    finally:
        store.close()


def _unpublished(_monkeypatch):
    from daecore.memory.assurance_provider import MemorySearchUpdatesProvider

    _saved(lambda conn, _id: conn.execute('UPDATE projection_outbox SET attempts=1000'))
    return lambda: _store_check(MemorySearchUpdatesProvider, 'memory.search-updates.health')


def _unreadable(_monkeypatch):
    from daecore.memory.assurance_provider import MemoryLifecycleProvider

    _saved(lambda conn, record_id: conn.execute("UPDATE records SET payload='{' WHERE id=?", (record_id,)))
    return lambda: _store_check(MemoryLifecycleProvider, 'memory.lifecycle.health')


def _unusable_list(_monkeypatch):
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.daemon.assurance_provider.settings_file import SettingsFileProvider
    from daecore.paths import home
    from tests._helpers.workspace_registry import damage_beyond_repair

    damage_beyond_repair()
    health = build_builtin_catalog().health_contracts['runtime.settings.health']
    return lambda: SettingsFileProvider(home()).observe(health)


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize(('code', 'plant'), [
    ('native_memory_sync_failed', _failed_sync),
    ('search_timeouts_repeating', _timeouts),
    ('projection_failed', _unpublished),
    ('memory_record_unreadable', _unreadable),
    ('workspace_registry_unavailable', _unusable_list),
])
def test_doctor_reports_what_health_sends_its_reader_there_for(measured, monkeypatch, code, plant):  # noqa: F811
    check = plant(monkeypatch)
    packet, _ = surfaces()
    notice = next(notice for notice in packet['notices'] if notice['code'] == code)
    assert notice['action'] == 'Run daecore doctor.'
    result = check()
    assert result.verdict.value != 'pass' and result.reason_code in HEALTH_PROBLEMS[code].doctor


def test_a_damaged_selector_names_no_command_because_none_repairs_it(indexed, monkeypatch):  # noqa: F811
    """Doctor checks no selector, and `daecore update` leaves the version already installed as it is."""
    monkeypatch.setattr('daecore.retrieval.prefix_selection.calibration_status',
                        lambda: {'status': 'rejected', 'reason': 'the catalog is damaged'})
    packet, _ = surfaces()
    notice = next(notice for notice in packet['notices'] if notice['code'] == 'calibration_unavailable')
    assert 'newer version' in notice['action'] and 'daecore ' not in notice['action']


def test_a_reranker_that_works_again_is_not_called_a_fault_doctor_will_show(indexed, monkeypatch):  # noqa: F811
    from daecore.observability import rolling

    monkeypatch.setattr(rolling, 'RERANK_ATTEMPTS', rolling.RollingWindow())
    for _ in range(2):
        rolling.record_rerank_attempt('gpu_provider_failed')
    serving = get_context().model_serving
    monkeypatch.setattr(get_context(), 'model_serving', lambda: replace(serving(), reranker_cold=False))
    packet, _ = surfaces()
    notice = next(row for row in packet['notices'] if row['code'] == 'rerank_degradation_objective_breached')
    assert packet['models']['reranker']['state'] == 'recent_degradation'
    assert notice['action'].startswith('If it keeps failing')


def _index_without_a_pointer(base):
    """Once an index was published, only its pointer may select one."""
    generation_activation_marker(base).write_text('{"schema": 1}', encoding='utf-8')


def _index_of_an_unknown_format(base):
    pointer_path(base).write_text('{"schema": 999}', encoding='utf-8')


def _index_overwritten(base):
    served = resolve_index_path(base)
    for suffix in ('-wal', '-shm'):
        served.with_name(served.name + suffix).unlink(missing_ok=True)
    served.write_bytes(b'not a database ' * 4096)


@pytest.mark.parametrize(('damage', 'reason'), [
    (_index_without_a_pointer, 'retrieval_index_unusable'),
    (_index_overwritten, 'retrieval_index_unusable'),
    (_index_of_an_unknown_format, 'retrieval_index_format_unknown'),
])
def test_doctor_explains_an_index_health_could_not_read(indexed, damage, reason):  # noqa: F811
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.retrieval.assurance_provider.index_check import RetrievalProvider
    from daecore.security.key_material import bootstrap_master

    damage(indexed.index_path)
    packet, _ = surfaces()
    notice = next(notice for notice in packet['notices'] if notice['code'] == 'corpus_index_unavailable')
    assert notice['action'] == 'Run daecore doctor.'
    check = RetrievalProvider(indexed, bootstrap_master(config=indexed).key, workspace_count=1)
    health = build_builtin_catalog().health_contracts['index.retrieval.health']
    # Doctor plans the check before it runs it, and stopped there before.
    assert check.campaign_estimate(health).work_units
    assert check.observe_campaign(health, None).reason_code == reason
    assert reason in HEALTH_PROBLEMS['corpus_index_unavailable'].doctor


@pytest.mark.parametrize('code', HEALTH_PROBLEMS)
def test_every_health_problem_names_a_step_doctor_can_back(code):
    problem = HEALTH_PROBLEMS[code]
    sent_to_doctor = problem.action is None or 'daecore doctor' in problem.action
    assert sent_to_doctor == bool(problem.doctor)
    assert set(problem.doctor) <= FINDINGS.keys() and all(FINDINGS[reason].fix for reason in problem.doctor)


def test_the_search_command_sends_people_to_doctor_only_for_what_doctor_reports():
    """Its rows name the same codes in a person's words."""
    from daecore.cli.commands.retrieval.search import _MEMORY_ROWS, _NOTICE_ROWS

    sent = {code for code, row in {**_NOTICE_ROWS, **_MEMORY_ROWS}.items() if row.fix == 'daecore doctor'}
    # The two names recall gives a store or index that health calls memory_store_unavailable and corpus_index_unavailable.
    same = {'memory_context_unavailable': 'memory_store_unavailable', 'memory_index_unavailable': 'corpus_index_unavailable'}
    assert sent and all(HEALTH_PROBLEMS[same.get(code, code)].doctor for code in sent)
