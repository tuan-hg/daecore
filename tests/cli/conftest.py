"""Shared CLI command-surface fixtures."""
from __future__ import annotations

import pytest


@pytest.fixture(scope="module")
def routes():
    """Default-help command census, isolated from the caller's environment."""
    import os

    from daecore.cli.parser import build_parser
    from daecore.cli.parser.surface import command_routes

    prior = os.environ.pop("DAECORE_SHOW_DEV", None)
    try:
        return command_routes(build_parser())
    finally:
        if prior is not None:
            os.environ["DAECORE_SHOW_DEV"] = prior
