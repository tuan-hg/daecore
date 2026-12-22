"""Dated disk evidence and process identity, never foreground installation walks."""
from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace

import pytest

from daecore import resources
from daecore.backup.checkpoint.inventory import observe_managed
from daecore.config import UpdatesConfig
from daecore.daemon_process import resource_observation
from daecore.storage.index.pointer import index_file_family
from tests._helpers.scheduler import recorded_task


def test_disk_counts_hardlinks_and_overlapping_roots_once(tmp_path):
    home = tmp_path / 'home'
    model = home / 'models'
    model.mkdir(parents=True)
    (model / 'weights').write_bytes(b'x' * 10)
    os.link(model / 'weights', model / 'alias')
    (home / 'state').write_bytes(b'abc')
    result, _ = resources.measure_resources((('Models', model), ('Installation', home)))
    assert result['state'] == 'available'
    assert result['unique_file_bytes'] == 13
    assert result['categories'] == {'Models': 10, 'Logs and state': 3}
    assert result['files'] == 2


@pytest.mark.skipif(os.name != 'nt', reason='a Windows junction is a reparse point; POSIX links are counted as links')
def test_a_link_within_its_root_leaves_the_census_complete(tmp_path):
    import _winapi

    pythons = tmp_path / 'python'
    exact = pythons / 'cpython-3.14.10-windows-x86_64-none'
    exact.mkdir(parents=True)
    (exact / 'python.exe').write_bytes(b'x' * 10)
    _winapi.CreateJunction(str(exact), str(pythons / 'cpython-3.14-windows-x86_64-none'))
    result, _ = resources.measure_resources((('Runtimes', pythons),))
    assert result['state'] == 'available' and result['categories'] == {'Runtimes': 10}
    (tmp_path / 'elsewhere').mkdir()
    _winapi.CreateJunction(str(tmp_path / 'elsewhere'), str(pythons / 'cpython-3.13-windows-x86_64-none'))
    result, _ = resources.measure_resources((('Runtimes', pythons),))
    assert result['issues'] == ['linked entries excluded']


def test_a_link_count_change_during_the_walk_is_counted_once_and_reported(tmp_path, monkeypatch):
    from pathlib import Path

    (tmp_path / 'a').write_bytes(b'x' * 10)
    (tmp_path / 'b').write_bytes(b'x' * 10)
    lstat = Path.lstat

    def linked_to_a(path):
        info = lstat(path)
        if path.name != 'b':
            return info
        first = lstat(path.with_name('a'))
        fields = {name: getattr(info, name) for name in dir(info) if name.startswith('st_')}
        return SimpleNamespace(**{**fields, 'st_dev': first.st_dev, 'st_ino': first.st_ino, 'st_nlink': 2})

    monkeypatch.setattr(Path, 'lstat', linked_to_a)
    result, _ = resources.measure_resources((('Models', tmp_path),))
    assert result['unique_file_bytes'] == 10
    assert result['state'] == 'partial' and 'files changed during measurement' in result['issues']


def test_budget_exhaustion_is_partial_and_does_not_visit_the_remaining_tree(tmp_path, monkeypatch):
    (tmp_path / 'large').mkdir()
    (tmp_path / 'large' / 'file').write_bytes(b'abc')
    result, _ = resources.measure_resources((('Models', tmp_path),), max_entries=1)
    assert result['state'] == 'partial' and result['issues'] == ['measurement budget exhausted in Models']
    assert result['entries'] == 1


def test_budget_spent_on_a_later_root_leaves_the_home_files_measured(tmp_path):
    home = tmp_path / 'home'
    environment = home / 'runtime' / 'daecore-1.0'
    environment.mkdir(parents=True)
    for index in range(50):
        (environment / f'module{index}.py').write_bytes(b'x')
    (home / 'meta.enc').write_bytes(b'm' * 7)
    (home / 'index.db.gen-0001').write_bytes(b'i' * 5)
    result, _ = resources.measure_resources(
        (('Installation', home), ('Runtimes', home / 'runtime')), max_entries=10)
    assert result['categories']['Logs and state'] == 7
    assert result['categories']['Indexes'] == 5
    assert result['issues'] == ['measurement budget exhausted in Runtimes']


def test_resource_read_is_bounded_and_never_refreshes(tmp_path, monkeypatch):
    monkeypatch.setattr(resources, 'measure_resources', lambda _: (_ for _ in ()).throw(AssertionError('foreground walk')))
    assert resources.read_resources(tmp_path)['disk']['state'] == 'unavailable'
    assert not list(tmp_path.iterdir())
    path = tmp_path / resources.FILENAME
    path.write_bytes(b'x' * (resources.MAX_RESOURCE_BYTES + 1))
    assert 'byte limit' in resources.read_resources(tmp_path)['disk']['detail']
    path.write_text(json.dumps({'schema': 1, 'hardware': [], 'disk': {
        'state': 'available', 'unique_file_bytes': 100, 'categories': {'Models': 12},
    }}))
    assert resources.read_resources(tmp_path)['disk']['state'] == 'unavailable'


@pytest.mark.parametrize('damage', ['nested', 'duration', 'bytes'])
def test_malformed_but_small_cache_does_not_prevent_other_status_sections(tmp_path, damage, capsys):
    from dataclasses import replace

    from daecore.cli.commands.status.screen import render_status
    from tests._helpers.status import status_snapshot

    disk, _ = resources.measure_resources(())
    value = {'schema': resources.RESOURCE_SCHEMA_VERSION, 'hardware': [], 'disk': disk, 'artifacts': {
        'state': 'available', 'observed_at': disk['observed_at'], 'items': [], 'issues': [],
    }}
    if damage == 'duration':
        value['disk']['duration_ms'] = 10**400
    elif damage == 'bytes':
        value['disk']['unique_file_bytes'] = 10**400
        value['disk']['categories'] = {'Models': 10**400}
    body = ('[' * 8100 + ']' * 8100) if damage == 'nested' else json.dumps(value)
    path = tmp_path / resources.FILENAME
    path.write_text(body)
    evidence = resources.read_resources(tmp_path)
    assert evidence['disk']['state'] == 'unavailable'
    snapshot = replace(status_snapshot(), resources=evidence)
    for verbose in (False, True):
        render_status(snapshot, verbose=verbose)
        assert 'unavailable' in capsys.readouterr().out
    assert path.read_text() == body


def test_external_index_census_includes_sidecars_shared_payloads_and_quarantine(tmp_path, monkeypatch):
    index = tmp_path / 'external' / 'custom.db'
    index.parent.mkdir()
    names = ('custom.db', 'custom.db-wal', 'custom.db-shm', 'custom.db.gen-0001',
             'custom.db.gen-0001-wal', 'custom.db.gen-0001-shm',
             'custom.db.gen-0002.quarantined-1234', 'custom.db.gen-0002.quarantined-1234-wal',
             'custom.db.objects-' + 'a' * 32 + '.enc',
             'custom.db.objects-' + 'a' * 32 + '.enc-wal')
    for name in names:
        (index.parent / name).write_bytes(b'x' * 10)
    roots = index.parent / ('custom.db.objects-' + 'a' * 32 + '.enc.roots')
    roots.mkdir()
    (roots / 'reader').write_bytes(b'abc')
    (index.parent / 'unrelated').write_bytes(b'x' * 500)
    result, _ = resources.measure_resources((), index_family=index_file_family(index))
    assert result['state'] == 'available' and result['unique_file_bytes'] == 103
    assert result['categories'] == {'Indexes': 103}
    (index.parent / 'custom.db.unknown').write_bytes(b'x' * 100)
    result, _ = resources.measure_resources((), index_family=index_file_family(index))
    assert result['state'] == 'partial' and result['unique_file_bytes'] == 103
    assert 'measurement budget exhausted in Indexes' in resources.measure_resources((), index_family=index_file_family(index), max_entries=2)[0]['issues']


def test_scheduler_publishes_one_small_observation_without_touching_source_files(tmp_path, monkeypatch):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MODELS_HOME', str(tmp_path / 'models'))
    monkeypatch.setattr('daecore.daemon.runtime.inspect_seed_launcher', lambda: SimpleNamespace(seed_venv=None))
    monkeypatch.setattr('daecore.inference.profile.probe_hardware', lambda: None)
    monkeypatch.setattr('daecore.inference.system.system_details', lambda _: ('System: fixture',))
    before = tmp_path / 'preserve'
    before.write_bytes(b'original')
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['daemon-scheduler'], initiator=Initiator.SCHEDULER):
        resource_observation.refresh_resources(SimpleNamespace(index_path=tmp_path / 'index.db'), checkpoint_observer=observe_managed)
    result = resources.read_resources(tmp_path)
    assert result['hardware'] == ['System: fixture']
    assert result['disk']['state'] == 'available'
    assert result['disk']['unique_file_bytes'] >= len(b'original')
    assert before.read_bytes() == b'original'


def test_scheduled_measurement_finishes_across_slices_and_keeps_the_last_total(tmp_path, monkeypatch):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    home = tmp_path / 'home'
    runtime = home / 'runtime'
    runtime.mkdir(parents=True)
    for n in range(12):
        (runtime / f'file{n}').write_bytes(b'12345')
    os.link(runtime / 'file0', runtime / 'alias')
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('DAECORE_MODELS_HOME', str(home / 'models'))
    monkeypatch.setattr('_daecore_entry.managed_python_root', lambda: tmp_path / 'managed' / 'python')
    monkeypatch.setattr('daecore.daemon.runtime.inspect_seed_launcher', lambda: SimpleNamespace(seed_venv=None))
    monkeypatch.setattr('daecore.inference.system.system_details', lambda _: ())
    monkeypatch.setattr('daecore.inference.profile.probe_hardware', lambda: None)
    original = resources.measure_resource_slices
    monkeypatch.setattr(resources, 'measure_resource_slices', lambda *a, **kw: original(*a, **kw, max_entries=2))
    config = SimpleNamespace(index_path=home / 'index.db')
    def task():
        return resource_observation.resource_observation_task(config, checkpoint_observer=observe_managed)

    run = task()
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['daemon-scheduler'], initiator=Initiator.SCHEDULER):
        seen = []
        for _ in range(100):
            delay = run()
            disk = resources.read_resources(home)['disk']
            seen.append(disk['entries'])
            if disk['state'] == 'available':
                break
            assert delay == resource_observation.CUT_SHORT_RETRY_SEC
        assert len(seen) > 4 and seen == sorted(set(seen))
        assert disk['state'] == 'available' and disk['categories']['Runtimes'] == 60
        assert disk['logical_file_bytes'] - disk['unique_file_bytes'] == 5
        assert task()() == resource_observation.CUT_SHORT_RETRY_SEC  # a new scheduler reads the previous total
        partial = resources.read_resources(home)['disk']
        assert partial['state'] == 'partial'
        assert partial['last_complete'] == {key: disk[key] for key in ('observed_at', 'unique_file_bytes')}


@pytest.mark.parametrize('absolute', [False, True])
def test_resource_refresh_normalizes_external_index_paths(tmp_path, monkeypatch, absolute):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    monkeypatch.chdir(tmp_path)
    owner_home = tmp_path / 'home'
    owner_home.mkdir()
    external = tmp_path / 'external'
    external.mkdir()
    (external / 'custom.db').write_bytes(b'x' * 123)
    monkeypatch.setenv('DAECORE_HOME', str(owner_home))
    monkeypatch.setenv('DAECORE_MODELS_HOME', str(owner_home / 'models'))
    monkeypatch.setattr('daecore.daemon.runtime.inspect_seed_launcher', lambda: SimpleNamespace(seed_venv=None))
    monkeypatch.setattr('daecore.inference.profile.probe_hardware', lambda: None)
    monkeypatch.setattr('daecore.inference.system.system_details', lambda _: ())
    index = owner_home / '..' / 'external' / 'custom.db'
    if not absolute:
        index = index.relative_to(tmp_path)
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['daemon-scheduler'], initiator=Initiator.SCHEDULER):
        resource_observation.refresh_resources(SimpleNamespace(index_path=index), checkpoint_observer=observe_managed)
    result = resources.read_resources(owner_home)
    assert result['disk']['state'] == 'available'
    assert result['disk']['categories']['Indexes'] == 123


def test_resource_work_starts_off_the_readiness_thread_and_retries_failure(tmp_path, monkeypatch):
    import threading

    from daecore.daemon_process.services import start_scheduler
    from daecore.operations.context import current_operation_context
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')
    entered, release, stop = threading.Event(), threading.Event(), threading.Event()
    threads = []
    create_thread = threading.Thread
    observations = []

    def thread(*args, **kwargs):
        result = create_thread(*args, **kwargs)
        threads.append(result)
        return result

    def measure(_config, **_kwargs):
        context = current_operation_context()
        observations.append((threading.get_ident(), context.descriptor.operation_type))
        entered.set()
        assert release.wait(5)
        raise OSError('measurement unavailable')

    monkeypatch.setattr(threading, 'Thread', thread)
    monkeypatch.setattr(resource_observation, 'refresh_resources', measure)
    start_scheduler(config=SimpleNamespace(updates=UpdatesConfig(check=False)), stop_event=stop)
    try:
        assert entered.wait(5)
        assert observations == [(threads[0].ident, BACKGROUND_ENTRYPOINT_OPERATION_TYPES['daemon-scheduler'])]
        assert threads[0].ident != threading.get_ident()
    finally:
        stop.set()
        release.set()
        threads[0].join(5)
    assert not threads[0].is_alive()
    # The existing scheduler shortens a failed hourly observation to five minutes.
    assert 290 < recorded_task(tmp_path / 'scheduler_state.json', 'resource_observation') + resources.REFRESH_SECONDS - time.time() <= 300


def test_scheduler_retries_failed_state_publication_without_restart(tmp_path, monkeypatch):
    import threading

    from daecore import _atomic_file
    from daecore.daemon.scheduler import default_state_path
    from daecore.daemon_process.services import start_scheduler

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')
    original = _atomic_file.atomic_write_bytes
    state_path = default_state_path()
    writes = []
    observed, stop = threading.Event(), threading.Event()
    create_thread, threads = threading.Thread, []

    def thread(*args, **kwargs):
        result = create_thread(*args, **kwargs)
        threads.append(result)
        return result

    def publish(path, *args, **kwargs):
        if path == state_path:
            writes.append(1)
            if len(writes) == 1:
                return False
        return original(path, *args, **kwargs)

    monkeypatch.setattr(_atomic_file, 'atomic_write_bytes', publish)
    monkeypatch.setattr(threading, 'Thread', thread)
    monkeypatch.setattr(resource_observation, 'refresh_resources', lambda _, **_kwargs: observed.set())
    start_scheduler(config=SimpleNamespace(updates=UpdatesConfig(check=False)), stop_event=stop, wake_sec=1)
    try:
        assert observed.wait(5)
    finally:
        stop.set()
        threads[0].join(5)
    assert not threads[0].is_alive()
    assert len(writes) >= 2
    assert recorded_task(tmp_path / 'scheduler_state.json', 'resource_observation') is not None
