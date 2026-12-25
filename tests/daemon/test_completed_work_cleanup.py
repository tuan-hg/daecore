"""One cleanup pass over completed maintenance stays bounded and outlives any one failed operation."""
import os
from contextlib import contextmanager
from itertools import count
from types import SimpleNamespace

import pytest

from daecore._exclusive_lock import LockHeldError
from daecore.daemon.maintenance import completion
from daecore.daemon.maintenance.completion import collect_completed_operation_work
from daecore.operation_files.results import WorkResult
from daecore.operation_files.work_area import WorkArea
from daecore.operations.errors import OperationAuthorityError
from tests._helpers.private_folders import private_mkdir

PAGE = 128


def _completed(home, total):
    paths = [home / 'work' / f'maintenance-release-{index:032x}' for index in range(total)]
    for path in paths:
        private_mkdir(path)
    return paths


def _statuses(outcomes):
    return [(item.path, item.status) for item in outcomes]


@pytest.fixture
def home(tmp_path, artifact_prune_authority):
    return tmp_path / 'home'


@pytest.fixture
def released(monkeypatch):
    """Every operation is ready to go; the list holds the ones a pass reached, in order."""
    reached = []

    def collect(_area, path, *, seconds):
        reached.append(path)
        return WorkResult(path, 'removed', 'released')

    monkeypatch.setattr(WorkArea, 'retention', lambda _area, _path: 'ready')
    monkeypatch.setattr(WorkArea, 'collect_released', collect)
    return reached


def test_cleanup_is_refused_outside_its_own_operation(tmp_path):
    with pytest.raises(OperationAuthorityError):
        collect_completed_operation_work(tmp_path / 'home')


def test_no_work_area_leaves_nothing_to_do(home):
    assert collect_completed_operation_work(home) == ()


def test_a_work_area_replaced_by_a_file_is_reported_once(home):
    home.mkdir()
    (home / 'work').write_text('not a folder', encoding='utf-8')

    assert _statuses(collect_completed_operation_work(home)) == [(WorkArea(home).root, 'failed')]


def test_a_pass_stops_at_its_page_and_the_next_carries_on_from_there(home, released):
    paths = _completed(home, PAGE + 2)

    first = collect_completed_operation_work(home)

    assert released == paths[:PAGE]
    assert first[-1].reason == 'more completed operations await cleanup'
    released.clear()
    collect_completed_operation_work(home)
    assert released[:3] == [paths[PAGE], paths[PAGE + 1], paths[0]]


def test_other_names_in_the_work_area_are_left_alone(home, released):
    paths = _completed(home, 1)
    for name in ('maintenance-release-short', f'maintenance-release-{"A" * 32}', f'transfer-{"a" * 32}'):
        (home / 'work' / name).mkdir()

    collect_completed_operation_work(home)

    assert released == paths


@pytest.mark.parametrize(('failure', 'status'), [
    (FileNotFoundError('already gone'), 'absent'),
    (LockHeldError('still running'), 'deferred'),
    (ValueError('unreadable'), 'failed'),
])
def test_one_operation_that_cannot_be_released_leaves_the_next_to_run(home, monkeypatch, failure, status):
    first, second = _completed(home, 2)

    def collect(_area, path, *, seconds):
        if path == first:
            raise failure
        return WorkResult(path, 'removed', 'released')

    monkeypatch.setattr(WorkArea, 'retention', lambda _area, _path: 'ready')
    monkeypatch.setattr(WorkArea, 'collect_released', collect)

    assert _statuses(collect_completed_operation_work(home)) == [(first, status), (second, 'removed')]


@pytest.mark.parametrize('replace', [
    lambda cursor: cursor.mkdir(),
    lambda cursor: cursor.write_bytes(b'x' * 8193),
    lambda cursor: (cursor.write_bytes(b'x'), os.link(cursor, cursor.with_name('second-name'))),
], ids=['folder', 'oversized file', 'second hard link'])
def test_a_replaced_cursor_costs_the_pass_its_place_but_not_its_work(home, released, replace):
    paths = _completed(home, 1)
    replace(home / 'work' / '.maintenance-release-cursor')

    outcomes = collect_completed_operation_work(home)

    assert released == paths
    assert outcomes[0].status == 'deferred'
    assert 'cursor unavailable' in outcomes[0].reason


def test_a_cursor_that_cannot_be_saved_is_reported_after_the_work(home, released):
    paths = _completed(home, 1)
    (home / 'work' / '.maintenance-release-cursor').mkdir()

    outcomes = collect_completed_operation_work(home)

    assert released == paths
    assert outcomes[-1].status == 'deferred'
    assert 'cursor pending' in outcomes[-1].reason


def test_the_cursor_is_saved_under_the_home_being_cleaned(home, monkeypatch, released):
    _completed(home, 1)
    owners = []
    monkeypatch.setattr(completion, 'publish_bytes', lambda _path, _payload, *, owner_home: owners.append(owner_home))

    collect_completed_operation_work(home)

    assert owners == [WorkArea(home).home]


def test_a_retained_operation_reports_its_release_and_then_its_own_cleanup(home, monkeypatch):
    path = _completed(home, 1)[0]
    group = SimpleNamespace(cleanup=WorkResult(path, 'removed', 'the work group is gone'))

    @contextmanager
    def opened(_area, _path, *, timeout):
        yield group

    monkeypatch.setattr(WorkArea, 'retention', lambda _area, _path: 'retained')
    monkeypatch.setattr(WorkArea, 'open', opened)
    monkeypatch.setattr(completion, 'release_completed_work',
                        lambda _home, _group: (WorkResult(path, 'removed', 'its copies are released'),))

    outcomes = collect_completed_operation_work(home)

    assert [item.reason for item in outcomes] == ['its copies are released', 'the work group is gone']


def test_a_broken_external_area_leaves_the_others_to_run(home, tmp_path, monkeypatch, released):
    local = _completed(home, 1)
    broken, vanished, healthy = tmp_path / 'broken', tmp_path / 'vanished', tmp_path / 'healthy'
    broken.mkdir()
    (broken / 'work').write_text('not a folder', encoding='utf-8')
    external = _completed(healthy, 1)
    areas = tuple(WorkArea(root) for root in (broken, vanished, healthy))
    monkeypatch.setattr(WorkArea, 'external_areas', lambda _area, **_options: areas)

    outcomes = collect_completed_operation_work(home)

    assert sorted(released) == sorted([*local, *external])
    assert [item.path for item in outcomes if item.status == 'failed'] == [areas[0].root]


def test_an_unreadable_list_of_external_areas_leaves_the_local_work_to_run(home, monkeypatch, released):
    paths = _completed(home, 1)

    def unreadable(_area, **_options):
        raise OSError('the list of external areas is unreadable')

    monkeypatch.setattr(WorkArea, 'external_areas', unreadable)

    outcomes = collect_completed_operation_work(home)

    assert released == paths
    assert outcomes[0].status == 'failed'
    assert 'external maintenance work could not be inspected' in outcomes[0].reason


def test_a_slow_census_stops_at_its_budget(home, monkeypatch, released):
    paths = _completed(home, 6)
    ticks = count()
    monkeypatch.setattr(completion, 'time', SimpleNamespace(monotonic=lambda: float(next(ticks))))

    outcomes = collect_completed_operation_work(home)

    assert 'maintenance cleanup census budget exhausted' in [item.reason for item in outcomes]
    assert len(released) < len(paths)


def test_a_slow_release_stops_at_its_budget_and_the_next_pass_moves_on(home, monkeypatch):
    paths = _completed(home, 3)
    now = [0.0]

    def collect(_area, path, *, seconds):
        now[0] += 10.0
        return WorkResult(path, 'removed', 'released')

    monkeypatch.setattr(completion, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(WorkArea, 'retention', lambda _area, _path: 'ready')
    monkeypatch.setattr(WorkArea, 'collect_released', collect)

    assert _statuses(collect_completed_operation_work(home)) == [(paths[0], 'removed'), (paths[1], 'deferred')]
    assert _statuses(collect_completed_operation_work(home))[0] == (paths[1], 'removed')
