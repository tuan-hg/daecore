"""Capacity decisions through export and import."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import disk_capacity, term
from daecore.time_utils import utc_now
from daecore.transfer import capacity as import_capacity
from daecore.transfer.contracts import DISK_SAFETY_MARGIN_BYTES, TransferRefusal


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
    store = home / 'projects' / 'default' / 'store.enc'
    store.parent.mkdir(parents=True)
    store.write_bytes(b'canonical')
    from daecore.storage.index.model_policy import DEFAULT_EMBED_MODEL

    manifest = SimpleNamespace(total_bytes=1 << 20, projects=(), counts={'records': 1, 'events': 1, 'corrections': 0})
    config = SimpleNamespace(index_path=index, embedder_model=DEFAULT_EMBED_MODEL)
    stat = Path.stat

    def observed(path, *args, **kwargs):
        info = stat(path, *args, **kwargs)
        fields = list(info)
        if path == store:
            fields[6] = 243_000_000
        if path == index:
            pytest.fail('a one-memory import measured an entire search generation')
        fields[2] = 202 if path.is_relative_to(index.parent) else 101
        return os.stat_result(fields)

    monkeypatch.setattr(Path, 'stat', observed)
    monkeypatch.setattr(disk_capacity, 'free_bytes', lambda path: free_index if path == index.parent else free_home)
    first, *rest = import_capacity.import_space_phases(config, home, manifest, bytes(32))
    capacity = disk_capacity.assess_capacity(first, other_phases=rest, margin_bytes=DISK_SAFETY_MARGIN_BYTES)
    home_peak = 3 * 243_000_000 + (9 << 20) + (1 << 20) + 256 + DISK_SAFETY_MARGIN_BYTES
    assert capacity.volumes[0].required_bytes == home_peak
    # A 1 MiB member stream with one 768-dimensional record, one lexical
    # page, and the catalog's acquisition rows on the external index volume.
    assert capacity.volumes[1].required_bytes == DISK_SAFETY_MARGIN_BYTES + 2_254_336
    if refused_volume is None:
        assert capacity.sufficient is True
    else:
        assert capacity.sufficient is False
        if refused_volume == 'home':
            assert capacity.shortfall.path != index.parent
        else:
            assert capacity.shortfall.path == index.parent
    assert index.read_bytes() == b'index'


def _released_work(home):
    from daecore.operation_files.work_area import WorkArea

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
    monkeypatch.setattr(import_capacity, 'import_space_phases', lambda config, home, manifest, master: [[
        (home, manifest.total_bytes + 200),
        (index_probe, 300),
    ]])
    manifests = []
    exported, code = homes.export(approve=lambda preview: manifests.append(preview.manifest) or True)
    requirements, probes = [manifests[0].total_bytes + 500 + DISK_SAFETY_MARGIN_BYTES], []

    def available(path):
        assert requirements, 'free space was checked before source approval'
        probes.append(path)
        return SimpleNamespace(total=1 << 40, used=0, free=requirements[0] + offset)

    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', available)
    previews = []
    outcome = homes.import_file(exported.path, code, approve=lambda preview: previews.append(preview) or True)
    assert probes[0] == index_probe
    if offset < 0:
        assert probes == [index_probe, index_probe]
        assert outcome.refusal_code == 'insufficient_space'
        assert outcome.detail == (
            f'the import needs {term.format_bytes(requirements[0])} on {index_probe} '
            f'({term.format_bytes(requirements[0] + offset)} free)'
        )
        assert not homes.pending_imports()
    else:
        assert outcome.ok is True, outcome.to_dict()
        assert previews[0].space == (disk_capacity.VolumeCapacity(index_probe, requirements[0], requirements[0]),)
        assert not homes.pending_imports()


def test_import_refuses_a_missing_target_without_using_its_ancestor(homes, tmp_path, monkeypatch):
    homes.seed_source()
    homes.prepare_destination()
    exported, code = homes.export()
    missing = tmp_path / 'missing-index'
    monkeypatch.setattr(import_capacity, 'import_space_phases', lambda config, home, manifest, master: [[
        (home, manifest.total_bytes + 200),
        (missing, 300),
    ]])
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
    # The canonical inventory includes a real database family even on this otherwise empty device.
    with homes.receiving() as config:
        from contextlib import closing

        from daecore.memory.store import MemoryStore

        with closing(MemoryStore(config)):
            pass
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
