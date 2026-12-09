"""JSON nested too deeply to decode, for tests of how a reader treats such a line."""
from __future__ import annotations

import json

import pytest

_NESTING = '[' * 100_000 + ']' * 100_000


def undecodable_nesting() -> str:
    """A JSON value this system's decoder refuses for its depth.

    How deep a value can nest depends on the size of the stack the decoder runs on, which
    differs between systems. Where this one decodes, a line that holds it is an ordinary
    line, so a test of the too-deep case has nothing to test there and is skipped.
    """
    try:
        json.loads(_NESTING)
    except RecursionError:
        return _NESTING
    pytest.skip('this system decodes 100,000 nested lists, so the line is not too deep to decode here')
