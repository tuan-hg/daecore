"""Capacity decisions through real transfer capture and receive flows."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore import disk_capacity, term
from daecore.transfer import receiver
from daecore.transfer.contracts import DISK_SAFETY_MARGIN_BYTES, Endpoint, TransferRefusal
from daecore.transfer.request import new_receive_request


@pytest.mark.parametrize('offset', [-1, 0])
def test_receive_combines_home_and_index_requirements_on_one_volume(homes, tmp_path, monkeypatch, offset):
    homes.seed_source()
    homes.prepare_destination()
    index_probe = tmp_path / 'external-index'
    index_probe.mkdir()
    monkeypatch.setattr(receiver, 'rollback_footprint_parts', lambda config, home: (200, 300, index_probe))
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
        assert probes == [index_probe]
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
    monkeypatch.setattr(receiver, 'rollback_footprint_parts', lambda config, home: (200, 300, missing))
    probes = []
    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', lambda path: probes.append(path))
    outcome, sent = homes.receive()
    assert outcome.refusal_code == sent['refusal_code'] == 'destination_not_ready'
    assert outcome.recovery_command == 'daecore doctor --verbose'
    assert str(missing) in outcome.detail and str(missing) not in sent['detail']
    assert probes == []
    assert not missing.exists()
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
    assert len(probes) == 1
