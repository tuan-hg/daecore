"""Call-local frozen-read posture, independent of serving and storage owners.

Only the serving-owned frozen facade binds a view. Lower owners use this
binding to suppress read-side effects without importing the server. It grants
no mutation authority and never replaces a live security or deadline clock.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

from daecore.relay_support.diagnostics import suppress_notes

_CURRENT = ContextVar('daecore_frozen_read', default=None)
_OBSERVATION = ContextVar('daecore_observation_read', default=False)


def current():
    return _CURRENT.get()


def active() -> bool:
    return current() is not None or _OBSERVATION.get()


@contextmanager
def observation_read(enabled: bool):
    """Suppress effects without substituting an update snapshot for live readers."""
    token = _OBSERVATION.set(enabled or _OBSERVATION.get())
    try:
        with suppress_notes() if enabled else nullcontext():
            yield
    finally:
        _OBSERVATION.reset(token)


@contextmanager
def bind(view):
    token = _CURRENT.set(view)
    try:
        with suppress_notes() if view is not None else nullcontext():
            yield view
    finally:
        _CURRENT.reset(token)


def content_time(clock):
    view = current()
    return view.frozen_at if view is not None else clock()


__all__ = ['active', 'bind', 'content_time', 'current']
