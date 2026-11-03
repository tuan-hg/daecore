"""Capacity decisions through real transfer capture and receive flows."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import disk_capacity, term
from daecore.transfer import receiver
from daecore.transfer.contracts import DISK_SAFETY_MARGIN_BYTES, Endpoint, TransferRefusal
from daecore.transfer.recovery import receive_storage_requirements
from daecore.transfer.request import new_receive_request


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
                                 journal_id='a' * 32, request_id='request')
    assert rollback.is_relative_to(home)
    assert (rollback / 'index' / index.name).read_bytes() == payload


@pytest.mark.parametrize('free_home,free_index,refused_volume', [
    (512 << 20, 2 << 30, 'home'), (4 << 30, 0, 'external-index'), (4 << 30, 2 << 30, None),
])
def test_receive_measures_rollback_on_its_destination_volume(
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
    requirements = receive_storage_requirements(SimpleNamespace(index_path=index), home, 1 << 20)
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


def test_receive_reclaims_eligible_work_before_accepting_the_payload(homes, monkeypatch):
    homes.seed_source()
    homes.prepare_destination()
    with homes.as_destination():
        work = _released_work(homes.destination)
    approved, probes = [], []

    def available(path):
        assert approved
        free = 0 if work.exists() else 1 << 40
        probes.append(free)
        return SimpleNamespace(free=free)

    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', available)
    outcome, sent = homes.receive(on_approval=lambda _presentation: approved.append(True))
    assert outcome.ok and sent['ok'], outcome.to_dict()
    assert probes[:2] == [0, 1 << 40] and not work.exists()
    assert not homes.pending_requests()


def test_source_reclaims_eligible_work_before_allocating_its_snapshot(homes, monkeypatch):
    homes.seed_source()
    with homes.as_source():
        work = _released_work(homes.source)
    request, _key = new_receive_request(endpoint=Endpoint('127.0.0.1', 12345))
    probes = []

    def available(path):
        free = 0 if work.exists() else 1 << 40
        probes.append(free)
        return SimpleNamespace(free=free)

    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', available)
    manifest, bodies = homes.capture_snapshot(request)
    assert manifest.total_bytes > 0 and bodies
    assert probes[:2] == [0, 1 << 40] and not work.exists()


@pytest.mark.parametrize('offset', [-1, 0])
def test_receive_combines_home_and_index_requirements_on_one_volume(homes, tmp_path, monkeypatch, offset):
    homes.seed_source()
    homes.prepare_destination()
    index_probe = tmp_path / 'external-index'
    index_probe.mkdir()
    monkeypatch.setattr(receiver, 'receive_storage_requirements', lambda config, home, incoming: [
        (home, incoming + 200 + DISK_SAFETY_MARGIN_BYTES),
        (index_probe, incoming + 300 + DISK_SAFETY_MARGIN_BYTES),
    ])
    requirements, probes = [], []

    def approved(presentation):
        requirements.append(2 * presentation.total_bytes + 500 + 2 * DISK_SAFETY_MARGIN_BYTES)

    def available(path):
        assert requirements, 'free space was checked before source approval'
        probes.append(path)
        return SimpleNamespace(total=1 << 40, used=0, free=requirements[0] + offset)

    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', available)
    outcome, sent = homes.receive(on_approval=approved)
    assert probes[0] == index_probe
    if offset < 0:
        assert probes == [index_probe, index_probe]
        assert outcome.refusal_code == sent['refusal_code'] == 'insufficient_space'
        assert outcome.detail == (
            f'{term.format_bytes(requirements[0])} is needed on the volume containing {index_probe} and '
            f'{term.format_bytes(requirements[0] + offset)} is free'
        )
        assert str(index_probe) not in sent['detail']
        assert len(homes.pending_requests()) == 1
    else:
        assert outcome.ok is True, outcome.to_dict()
        assert sent['ok'] is True, sent
        assert not homes.pending_requests()


def test_receive_refuses_a_missing_target_without_using_its_ancestor(homes, tmp_path, monkeypatch):
    homes.seed_source()
    homes.prepare_destination()
    missing = tmp_path / 'missing-index'
    monkeypatch.setattr(receiver, 'receive_storage_requirements', lambda config, home, incoming: [
        (home, incoming + 200 + DISK_SAFETY_MARGIN_BYTES),
        (missing, incoming + 300 + DISK_SAFETY_MARGIN_BYTES),
    ])
    probes = []
    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', lambda path: probes.append(path))
    outcome, sent = homes.receive()
    assert outcome.refusal_code == sent['refusal_code'] == 'destination_not_ready'
    assert outcome.recovery_command == 'daecore doctor --verbose'
    assert str(missing) in outcome.detail and str(missing) not in sent['detail']
    assert probes == []
    assert not missing.exists()
    assert len(homes.pending_requests()) == 1


def test_receive_refuses_unreadable_rollback_files_before_accepting(homes, monkeypatch):
    homes.seed_source()
    homes.prepare_destination()
    stat = Path.stat

    def unreadable(path, *args, **kwargs):
        if path.name.endswith('-wal') and path.is_relative_to(homes.destination):
            raise PermissionError('rollback file unavailable')
        return stat(path, *args, **kwargs)

    def approved(_presentation):
        monkeypatch.setattr(Path, 'stat', unreadable)

    outcome, sent = homes.receive(on_approval=approved)
    assert outcome.refusal_code == sent['refusal_code'] == 'destination_not_ready'
    assert 'rollback storage cannot be measured' in outcome.detail
    assert len(homes.pending_requests()) == 1


@pytest.mark.parametrize('offset', [-1, 0])
def test_source_capture_keeps_its_three_copy_requirement(homes, monkeypatch, offset):
    from daecore.config import load_config
    from daecore.memory.canonical.location import resolve_memory_store_location

    homes.seed_source()
    with homes.as_source():
        store_dir = resolve_memory_store_location(load_config()).store_dir
    request, _key = new_receive_request(endpoint=Endpoint('127.0.0.1', 12345))
    probes = []

    def available(path):
        source_bytes = sum(item.stat().st_size for item in store_dir.rglob('*') if item.is_file())
        assert source_bytes > 0
        probes.append(path)
        return SimpleNamespace(free=source_bytes * 3 + DISK_SAFETY_MARGIN_BYTES + offset)

    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', available)
    if offset < 0:
        with pytest.raises(TransferRefusal) as caught:
            homes.capture_snapshot(request)
        assert caught.value.code == 'insufficient_space'
        assert 'the source needs' in caught.value.reason
    else:
        manifest, bodies = homes.capture_snapshot(request)
        assert manifest.total_bytes > 0 and bodies
    assert len(probes) == (2 if offset < 0 else 1)
