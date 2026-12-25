"""A fixed date and time for Daecore's clock that ends with the test or the screen that set it."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import datetime
from types import ModuleType
from unittest.mock import patch


@contextmanager
def fixed_clock(at: datetime, *holders: ModuleType) -> Iterator[None]:
    """Make ``daecore.time_utils.utc_now`` give ``at`` inside, also in ``holders``, modules that imported it earlier."""
    from daecore import time_utils

    before, ended = time_utils.utc_now, False

    def now() -> datetime:
        # A module first imported inside keeps this function for the rest of the process, also in default
        # arguments and record fields, so afterwards it must read the real clock again.
        return before() if ended else at

    with ExitStack() as replaced:
        for module in (time_utils, *holders):
            replaced.enter_context(patch.object(module, 'utc_now', now))
        try:
            yield
        finally:
            ended = True
