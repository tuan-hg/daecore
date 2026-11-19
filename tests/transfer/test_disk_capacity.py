"""Capacity decisions through export and import."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import disk_capacity, term
from daecore.time_utils import utc_now
from daecore.transfer import import_flow
from daecore.transfer.contracts import DISK_SAFETY_MARGIN_BYTES, TransferRefusal
from daecore.transfer.recovery import import_storage_requirements


@pytest.mark.usefixtures('offline_store_replacement_authority')
def test_index_rollback_copy_lands_under_home(tmp_path, monkeypatch):
    from daecore.transfer.recovery import ROLLBACK_FAMILY, snapshot_publication_targets

    home, index = tmp_path / 'home', tmp_path / 'external-index' / 'index.db'
    home.mkdir()
    index.parent.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    payload = b'opaque index rollback bytes' * 200
    index.write_bytes(payload)
    rollback = ROLLBACK_FAMILY.rollback_dir_path(home, 'a' * 32)
    snapshot_publication_targets(SimpleNamespace(index_path=index), home, rollback,
                                 journal_id='a' * 32, operation_id='b' * 32, export_id='c' * 32, manifest_digest='d' * 64)
    assert rollback.is_relative_to(home)
    assert (rollback / 'index' / index.name).read_bytes() == payload


@pytest.mark.parametrize('free_home,free_index,refused_volume', [
    (512 << 20, 2 << 30, 'home'), (4 << 30, 0, 'external-index'), (4 << 30, 2 << 30, None),
])
def test_import_measures_rollback_on_its_destination_volume(
    tmp_path, monkeypatch, free_home, free_index, refused_volume,
):
    home, index = tmp_path / 'home', tmp_path / 'external-index' / 'index.db'
    home.mkdir()
    index.parent.mkdir()
    index.write_bytes(b'index')
    stat = Path.stat

    def observed(path, *args, **kwargs):
        info = stat(path, *args, **kwargs)
        fields = list(info)
        if path == index:
            fields[6] = 1 << 30
        if path in (home, index.parent):
            fields[2] = 101 if path == home else 202
        return os.stat_result(fields)

    monkeypatch.setattr(Path, 'stat', observed)
    monkeypatch.setattr(disk_capacity, 'free_bytes', lambda path: free_home if path == home else free_index)
    requirements = import_storage_requirements(SimpleNamespace(index_path=index), home, 1 << 20)
    capacity = disk_capacity.assess_capacity(requirements)
    if refused_volume is None:
        assert capacity.sufficient is True
    else:
        assert capacity.sufficient is False and capacity.shortfall.path.name == refused_volume
    assert index.read_bytes() == b'index'


def _released_work(home):
    from daecore.operation_files import WorkArea

    with WorkArea(home).allocate('capacity-proof', reason='completed scratch', cleanup_on_exit=False) as group:
        group.payload.write_bytes(b'eligible disposable bytes')
    return group.path


def test_import_reclaims_eligible_work_before_accepting_the_payload(homes, monkeypatch):
    homes.seed_source()
    homes.prepare_destination()
    with homes.as_destination():
        work = _released_work(homes.destination)
    exported, code = homes.export()
    probes = []

    def available(path):
        free = 0 if work.exists() else 1 << 40
        probes.append(free)
        return SimpleNamespace(free=free)

    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', available)
    outcome = homes.import_file(exported.path, code)
    assert outcome.ok, outcome.to_dict()
    assert probes[:2] == [0, 1 << 40] and not work.exists()
    assert not homes.pending_imports()


def test_source_reclaims_eligible_work_before_allocating_its_snapshot(homes, monkeypatch):
    homes.seed_source()
    with homes.as_source():
        work = _released_work(homes.source)
    probes = []

    def available(path):
        free = 0 if work.exists() else 1 << 40
        probes.append(free)
        return SimpleNamespace(free=free)

    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', available)
    manifest, bodies = homes.capture_snapshot('a' * 32, utc_now())
    assert manifest.total_bytes > 0 and bodies
    assert probes[:2] == [0, 1 << 40] and not work.exists()


@pytest.mark.parametrize('offset', [-1, 0])
def test_import_combines_home_and_index_requirements_on_one_volume(homes, tmp_path, monkeypatch, offset):
    homes.seed_source()
    homes.prepare_destination()
    index_probe = tmp_path / 'external-index'
    index_probe.mkdir()
    monkeypatch.setattr(import_flow, 'import_storage_requirements', lambda config, home, incoming: [
        (home, incoming + 200 + DISK_SAFETY_MARGIN_BYTES),
        (index_probe, incoming + 300 + DISK_SAFETY_MARGIN_BYTES),
    ])
    manifests = []
    exported, code = homes.export(approve=lambda preview: manifests.append(preview.manifest) or True)
    requirements, probes = [2 * manifests[0].total_bytes + 500 + 2 * DISK_SAFETY_MARGIN_BYTES], []

    def available(path):
        assert requirements, 'free space was checked before source approval'
        probes.append(path)
        return SimpleNamespace(total=1 << 40, used=0, free=requirements[0] + offset)

    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', available)
    outcome = homes.import_file(exported.path, code)
    assert probes[0] == index_probe
    if offset < 0:
        assert probes == [index_probe, index_probe]
        assert outcome.refusal_code == 'insufficient_space'
        assert outcome.detail == (
            f'{term.format_bytes(requirements[0])} is needed on the volume containing {index_probe} and '
            f'{term.format_bytes(requirements[0] + offset)} is free'
        )
        assert not homes.pending_imports()
    else:
        assert outcome.ok is True, outcome.to_dict()
        assert not homes.pending_imports()


def test_import_refuses_a_missing_target_without_using_its_ancestor(homes, tmp_path, monkeypatch):
    homes.seed_source()
    homes.prepare_destination()
    exported, code = homes.export()
    missing = tmp_path / 'missing-index'
    monkeypatch.setattr(import_flow, 'import_storage_requirements', lambda config, home, incoming: [
        (home, incoming + 200 + DISK_SAFETY_MARGIN_BYTES),
        (missing, incoming + 300 + DISK_SAFETY_MARGIN_BYTES),
    ])
    probes = []
    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', lambda path: probes.append(path))
    outcome = homes.import_file(exported.path, code)
    assert outcome.refusal_code == 'destination_not_ready'
    assert outcome.recovery_command == 'daecore doctor -v'
    assert str(missing) in outcome.detail
    assert probes == []
    assert not missing.exists()
    assert not homes.pending_imports()


def test_import_refuses_unreadable_rollback_files_before_accepting(homes, monkeypatch):
    homes.seed_source()
    homes.prepare_destination()
    stat = Path.stat

    def unreadable(path, *args, **kwargs):
        if path.name.endswith('-wal') and path.is_relative_to(homes.destination):
            raise PermissionError('rollback file unavailable')
        return stat(path, *args, **kwargs)

    exported, code = homes.export()
    monkeypatch.setattr(Path, 'stat', unreadable)

    outcome = homes.import_file(exported.path, code)
    assert outcome.refusal_code == 'destination_not_ready'
    assert 'rollback storage cannot be measured' in outcome.detail
    assert not homes.pending_imports()


@pytest.mark.parametrize('offset', [-1, 0])
def test_source_capture_keeps_its_three_copy_requirement(homes, monkeypatch, offset):
    from daecore.config import load_config
    from daecore.memory.canonical.location import resolve_memory_store_location

    homes.seed_source()
    with homes.as_source():
        store_dir = resolve_memory_store_location(load_config()).store_dir
    probes = []

    def available(path):
        source_bytes = sum(item.stat().st_size for item in store_dir.rglob('*') if item.is_file())
        assert source_bytes > 0
        probes.append(path)
        return SimpleNamespace(free=source_bytes * 3 + DISK_SAFETY_MARGIN_BYTES + offset)

    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', available)
    if offset < 0:
        with pytest.raises(TransferRefusal) as caught:
            homes.capture_snapshot('a' * 32, utc_now())
        assert caught.value.code == 'insufficient_space'
        assert 'this device needs' in caught.value.reason
    else:
        manifest, bodies = homes.capture_snapshot('a' * 32, utc_now())
        assert manifest.total_bytes > 0 and bodies
    assert len(probes) == (2 if offset < 0 else 1)
