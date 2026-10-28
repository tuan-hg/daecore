"""Shared volume observations, error ordering and capacity assessment."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import disk_capacity
from daecore.input_budget import CaptureBudget, InputBudgetExceeded


def _targets(tmp_path, monkeypatch, *, shared=False, stat_error=None, free_error=None, free=1 << 40):
    home, index = tmp_path / 'home', tmp_path / 'index'
    home.mkdir()
    index.mkdir()
    events = []
    original_stat = Path.stat

    def stat(path, *args, **kwargs):
        if path not in (home, index):
            return original_stat(path, *args, **kwargs)
        events.append(('stat', path))
        if stat_error is not None and path == index:
            raise stat_error
        return SimpleNamespace(st_dev=1 if shared or path == home else 2)

    def disk_usage(path):
        events.append(('free', path))
        if free_error is not None and path == index:
            raise free_error
        return SimpleNamespace(free=free)

    monkeypatch.setattr(Path, 'stat', stat)
    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', disk_usage)
    return [(home, 10), (index, 20)], events


@pytest.mark.parametrize('shared', [False, True])
@pytest.mark.parametrize('offset', [-1, 0, 1])
def test_same_and_separate_volumes_preserve_thresholds_and_observation_order(tmp_path, monkeypatch, shared, offset):
    required = 30 if shared else 20
    requirements, events = _targets(tmp_path, monkeypatch, shared=shared, free=required + offset)
    home, index = (path for path, _needed in requirements)
    capacities = list(disk_capacity.volume_capacities(requirements))
    assert [(item.path, item.required_bytes) for item in capacities] == (
        [(index, 30)] if shared else [(home, 10), (index, 20)])
    assert [disk_capacity.capacity_sufficient(item.required_bytes, item.free_bytes) for item in capacities] == (
        [offset >= 0] if shared else [True, offset >= 0])
    assert events == [('stat', home), ('stat', index), *(
        [('free', index)] if shared else [('free', home), ('free', index)])]


def test_all_volume_identities_are_checked_before_free_space(tmp_path, monkeypatch):
    failure = PermissionError('index is unreadable')
    requirements, events = _targets(tmp_path, monkeypatch, free=0, stat_error=failure)
    home, index = (path for path, _needed in requirements)
    with pytest.raises(disk_capacity.CapacityProbeError) as caught:
        list(disk_capacity.volume_capacities(requirements))
    assert caught.value.path == index
    assert caught.value.cause is caught.value.__cause__ is failure
    assert events == [('stat', home), ('stat', index)]


def test_caller_can_refuse_a_shortfall_without_probing_later_volumes(tmp_path, monkeypatch):
    requirements, events = _targets(tmp_path, monkeypatch, free=0, free_error=OSError('offline'))
    home, index = (path for path, _needed in requirements)
    for capacity in disk_capacity.volume_capacities(requirements):
        if disk_capacity.capacity_sufficient(capacity.required_bytes, capacity.free_bytes) is False:
            break
    else:
        pytest.fail('the first volume should be short of space')
    assert events == [('stat', home), ('stat', index), ('free', home)]


def test_unavailable_free_space_preserves_the_failing_path_and_os_error(tmp_path, monkeypatch):
    failure = OSError('volume unavailable')
    requirements, events = _targets(tmp_path, monkeypatch, free_error=failure)
    home, index = (path for path, _needed in requirements)
    with pytest.raises(disk_capacity.CapacityProbeError) as caught:
        list(disk_capacity.volume_capacities(requirements))
    assert caught.value.path == index
    assert caught.value.cause is caught.value.__cause__ is failure
    assert events[-2:] == [('free', home), ('free', index)]


def test_existing_directories_on_one_real_volume_are_counted_together(tmp_path):
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    [capacity] = disk_capacity.volume_capacities([(first, 11), (second, 13)])
    assert capacity.path == second
    assert capacity.required_bytes == 24
    assert isinstance(capacity.free_bytes, int)
    assert capacity.free_bytes >= 0
    assert list(first.iterdir()) == list(second.iterdir()) == []


def test_no_requirements_need_no_disk_observation(monkeypatch):
    def unexpected(path):
        pytest.fail(f'unexpected disk probe: {path}')

    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', unexpected)
    assert list(disk_capacity.volume_capacities([])) == []


@pytest.mark.parametrize('free,complete,expected', [(0, False, False), (30, False, None), (30, True, None)])
def test_assessment_keeps_partial_evidence_without_claiming_fit(tmp_path, monkeypatch, free, complete, expected):
    failure = OSError('second volume unavailable')
    requirements, _events = _targets(tmp_path, monkeypatch, free=free, free_error=failure)
    result = disk_capacity.assess_capacity(requirements, complete=complete)
    assert result.sufficient is expected
    assert result.error.path == requirements[1][0] and result.error.cause is failure
    assert len(result.volumes) == 1 and result.volumes[0].free_bytes == free


@pytest.mark.parametrize('complete,expected', [(True, True), (False, None)])
def test_assessment_discloses_unknown_requirement_remainder(tmp_path, monkeypatch, complete, expected):
    requirements, _events = _targets(tmp_path, monkeypatch, free=100)
    result = disk_capacity.assess_capacity(requirements, complete=complete)
    assert result.sufficient is expected and result.error is None
    assert sum(item.required_bytes for item in result.volumes) == 30


@pytest.mark.parametrize('operation,allowed', [('daecore.cli.store.relocate.apply', True), ('daecore.cli.status', False)])
def test_preflight_cleanup_uses_its_own_admission_without_widening_readonly_authority(
    tmp_path, monkeypatch, operation, allowed,
):
    from daecore.artifact_cleanup import prepare_capacity
    from daecore.operation_files import WorkArea
    from daecore.operations.context import current_operation_context
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    with WorkArea(home).allocate('capacity-proof', reason='unused files', cleanup_on_exit=False) as group:
        group.payload.write_bytes(b'eligible scratch')
    monkeypatch.setattr(disk_capacity, 'free_bytes', lambda _path: 10 if group.path.exists() else 100)
    def inspect():
        return disk_capacity.assess_capacity(((home, 50),))
    with operation_scope(operation, initiator=Initiator.CLI) as parent:
        if allowed:
            result = prepare_capacity(home, inspect=inspect, fits=lambda plan: plan.sufficient)
            assert result.allowed and result.before.sufficient is False
            assert result.before.volumes[0].free_bytes == 10 and result.after.volumes[0].free_bytes == 100
            assert not group.path.exists() and result.cleanup['bytes_removed'] > 0
            assert current_operation_context() is parent and not parent.offline_ready
        else:
            result = prepare_capacity(home, inspect=inspect, fits=lambda plan: plan.sufficient)
            assert not result.allowed and result.cleanup is None and result.after is result.before
            assert group.path.exists() and not (home / 'prune_audit.jsonl').exists()


@pytest.mark.parametrize('offset', [-1, 0])
def test_capture_copy_keeps_the_existing_disk_reserve(tmp_path, monkeypatch, offset):
    free = 2 << 30
    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', lambda path: SimpleNamespace(free=free))
    budget = CaptureBudget(tmp_path)
    free = 256 * 1024 * 1024 + 1024 + offset
    if offset < 0:
        with pytest.raises(InputBudgetExceeded, match='snapshot disk budget exhausted'):
            budget.reserve(1024, 'source', copied=True, timed=False)
    else:
        budget.reserve(1024, 'source', copied=True, timed=False)
    free = 256 * 1024 * 1024 + offset
    if offset < 0:
        with pytest.raises(InputBudgetExceeded, match='snapshot disk reserve exhausted'):
            budget.check('source', timed=False)
    else:
        budget.check('source', timed=False)
