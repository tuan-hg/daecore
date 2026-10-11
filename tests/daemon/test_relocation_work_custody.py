from __future__ import annotations

import pytest

import daecore.storage.database as database
from daecore.daemon import relocation
from daecore.storage.database import FsSafetyVerdict
from daecore.work import WorkArea

pytestmark = pytest.mark.usefixtures("isolated_home_profiles")


@pytest.fixture
def safe_local_target(monkeypatch):
    monkeypatch.setattr(
        database, 'probe_path_safety',
        lambda path: FsSafetyVerdict('safe', 'ok', 'local', path, False),
    )


@pytest.mark.parametrize('state', ['ready', 'resumable', 'retained', 'unknown', 'external'])
def test_relocation_refuses_unfinished_or_unknown_work_without_changing_it(
    tmp_path, safe_local_target, state,
):
    source, target = tmp_path / 'source', tmp_path / 'target'
    area = WorkArea(source)
    if state == 'external':
        area = WorkArea(source, root=tmp_path / 'export' / WorkArea._publication_name(source))
    if state == 'unknown':
        area.root.mkdir(parents=True)
        payload = area.root / 'unknown'
        payload.write_bytes(b'preserve')
    else:
        with area.allocate('receive', state='retained' if state == 'external' else state,
                           reason='unfinished operation', cleanup_on_exit=False) as group:
            payload = group.payload
            payload.write_bytes(b'preserve')
    before = {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()}
    plan = relocation.plan_relocate_home(source, target)
    assert not plan.allowed
    assert 'work' in plan.reason
    assert 'automatic cleanup' in plan.action_hint
    result = relocation.move_home_payload(
        relocation.plan_relocate_home(source, target),
    )
    assert not result.moved
    assert {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()} == before
    assert payload.read_bytes() == b'preserve'
    assert not target.exists()


def test_relocation_rechecks_work_after_planning_before_creating_a_backup(
    tmp_path, monkeypatch, safe_local_target,
):
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    approved = relocation.plan_relocate_home(source, target)
    assert approved.allowed

    real_plan = relocation.plan_relocate_home

    def new_dependency(source, target):
        plan = real_plan(source, target)
        with WorkArea(source).allocate('receive', state='resumable', reason='new dependency') as group:
            group.payload.write_bytes(b'keep')
        return plan

    monkeypatch.setattr(relocation, 'plan_relocate_home', new_dependency)
    result = relocation.move_home_payload(approved)
    assert not result.moved
    assert 'work' in result.detail
    assert source.exists() and not target.exists()
    assert not list(tmp_path.glob('source.backup-*'))


@pytest.mark.parametrize('copy', [False, True])
def test_empty_work_bookkeeping_survives_a_home_move(tmp_path, monkeypatch, safe_local_target, copy):
    source, target = tmp_path / 'source', tmp_path / 'target'
    monkeypatch.setenv('DAECORE_HOME', str(source))
    area = WorkArea(source, root=tmp_path / 'export' / WorkArea._publication_name(source))
    with area.allocate('snapshot', reason='completed export') as group:
        group.payload.write_bytes(b'disposable')
    assert WorkArea(source).publication_areas() == ()
    monkeypatch.setattr(relocation, '_same_filesystem', lambda *_: not copy)
    result = relocation.move_home_payload(
        relocation.plan_relocate_home(source, target),
    )
    assert result.moved, result.detail
    moved = WorkArea(target)
    assert moved.publication_areas() == ()
    assert all(item.status not in {'failed', 'deferred'} for item in moved.collect_publications())
    with moved.allocate('snapshot', reason='work in the new home') as group:
        group.payload.write_bytes(b'new')
    assert group.cleanup.status == 'removed'
    assert not source.exists()
