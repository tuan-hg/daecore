"""A process can stop at any file step. That must not block the next use of the same name, and cleanup must leave nothing."""
from __future__ import annotations

import contextlib
import itertools
import os

import pytest

from daecore.operation_files import collection, publication
from daecore.operation_files.work_area import WorkArea

_NAME = 'a' * 32


class _Stop(BaseException):
    """The process is gone: no later file step happens, not even one of a ``finally`` block."""


def _stopped(monkeypatch, moment: int, operation) -> str | None:
    """Run ``operation`` up to one moment before or after a file step, and name it. None when it ended first."""
    moments, reached = itertools.count(), None

    def arrive(when: str, path) -> None:
        nonlocal reached
        if reached is None and next(moments) == moment:
            reached = f'{when} {os.path.basename(path)}'
        if reached is not None:
            raise _Stop

    def watched(name: str):
        step = getattr(os, name)

        def run(path, *args, **options):
            arrive(f'before {name}', path)
            result = step(path, *args, **options)
            arrive(f'after {name}', path)
            return result
        return run

    with monkeypatch.context() as steps:
        for name in ('link', 'mkdir', 'rename', 'replace', 'rmdir', 'unlink'):
            steps.setattr(os, name, watched(name))
        with contextlib.suppress(_Stop):
            operation()
    return reached


def _in_the_home(base):
    return WorkArea(base / 'home')


def _outside(base):
    return WorkArea.for_publication(base / 'home', base / 'exports' / 'file', in_destination=True)


def _reserve(area):
    """What a maintenance operation does, and again its recovery."""
    path = area.root / f'maintenance-release-{_NAME}'
    with (area.open(path) if area.holds(path) else area.allocate(
            'maintenance-release', work_id=_NAME, state='retained', reason='reserved')) as group:
        group.payload.touch()
        group.release()


def _pin(area):
    with area.pin('checkpoint-read', _NAME, reason='read', exclusive=True):
        pass


def _publish(area):
    destination = area.root.parent / 'file'
    publication.publish_bytes(area, destination, b'new')
    assert destination.read_bytes() == b'new'


@pytest.mark.parametrize(('place', 'use'), [
    (_in_the_home, _reserve), (_in_the_home, _pin), (_in_the_home, _publish), (_outside, _reserve), (_outside, _publish)])
def test_the_next_use_goes_on_after_a_stop_at_any_step(tmp_path, monkeypatch, place, use):
    for moment in itertools.count():
        base = tmp_path / str(moment)
        for folder in ('home', 'exports'):
            (base / folder).mkdir(parents=True)
        where = _stopped(monkeypatch, moment, lambda base=base: use(place(base)))
        try:
            use(place(base))
            collection.collect(base / 'home')
        except Exception as exc:
            raise AssertionError(f'stopped {where}') from exc
        work = [path.name for path in (base / 'home' / 'work').iterdir() if not path.name.startswith('.')]
        assert work == [] and list((base / 'exports').glob('.*')) == [], f'stopped {where}'
        if where is None:
            break
    assert moment >= 5  # The steps were really watched.
