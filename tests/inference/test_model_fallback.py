"""One demand-built fallback view per model: built once, lent while approved, released when no unit needs it."""
from __future__ import annotations

import threading

import pytest

from daecore import read_posture
from daecore.inference.model_fallback import ModelFallback, NoFallback

ROUTE = ('cpu-fp32', ('CPUExecutionProvider',))


class _View:
    def __init__(self, number):
        self.number = number
        self.closed = False

    def close(self):
        self.closed = True


class _Owner:
    def __init__(self):
        self.route = ROUTE
        self.views = []
        self.on_construct = None
        self.fallback = ModelFallback(name='test', route=lambda: self.route, construct=self._construct,
                                      run_background=self._run_background, keep_failed_close=lambda _view: None)

    def _construct(self, _route):
        view = _View(len(self.views) + 1)
        self.views.append(view)
        if self.on_construct is not None:
            self.on_construct()
        return view

    @staticmethod
    def _run_background(name, operation):
        threading.Thread(target=operation, name=name, daemon=True).start()
        return True


def test_a_unit_that_finds_the_view_built_after_its_first_look_joins_it(monkeypatch):
    owner = _Owner()
    looked, published = threading.Event(), threading.Event()
    active = read_posture.active

    def paused_after_first_look():
        # The second unit has seen no view; the first then builds and publishes one.
        if threading.current_thread().name == 'second':
            looked.set()
            assert published.wait(5)
        return active()

    monkeypatch.setattr(read_posture, 'active', paused_after_first_look)
    lent = []

    def second():
        with owner.fallback.borrowed(build=True) as view:
            lent.append(view)

    thread = threading.Thread(target=second, name='second')
    thread.start()
    assert looked.wait(5)
    with owner.fallback.borrowed(build=True) as first:
        published.set()
        thread.join(5)
    assert lent == [first] and len(owner.views) == 1


def test_a_view_whose_approval_ended_during_its_build_is_not_lent():
    owner = _Owner()

    def withdraw():
        owner.route = None

    owner.on_construct = withdraw
    with pytest.raises(NoFallback, match='no longer approved'), owner.fallback.borrowed(build=True):
        pass
    assert owner.fallback.built and owner.views[0].closed is False


def test_a_release_asked_while_a_unit_uses_the_view_happens_when_it_leaves():
    owner = _Owner()
    with owner.fallback.borrowed(build=True) as view:
        owner.fallback.mark_primed(view)
        owner.fallback.release_if_idle()
        assert not view.closed
    assert view.closed and not owner.fallback.built


def test_a_unit_whose_configured_route_failed_again_keeps_the_view():
    owner = _Owner()
    with owner.fallback.borrowed(build=True) as view:
        owner.fallback.mark_primed(view)
    with owner.fallback.held() as held:
        owner.fallback.release_if_idle()
        # The configured route failed again before the holder left.
        with owner.fallback.borrowed(build=True) as again:
            assert again is view
    assert held is view and not view.closed and owner.fallback.built
    owner.fallback.release_if_idle()
    assert view.closed
