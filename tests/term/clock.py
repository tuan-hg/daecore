"""One fixed date and time for the screens that the gallery test and the pictures tool draw."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from unittest.mock import patch

_drawn_at: datetime | None = None


def _screen_now() -> datetime:
    # A screen can be the first to import a module, which then keeps this function for the rest of the
    # process, also in default arguments. Once the screen is done it reads the real clock.
    return datetime.now(UTC) if _drawn_at is None else _drawn_at


@contextmanager
def fixed_clock(at: datetime) -> Iterator[None]:
    """Show ``at`` as the present moment on every screen drawn inside."""
    from daecore import resources, time_utils
    from daecore.resources import artifacts

    global _drawn_at
    _drawn_at = at
    try:
        with (patch.object(time_utils, 'utc_now', _screen_now), patch.object(resources, 'utc_now', _screen_now),
              patch.object(artifacts, 'utc_now', _screen_now)):
            yield
    finally:
        _drawn_at = None
