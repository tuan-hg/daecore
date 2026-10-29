"""Shared CLI command-surface fixtures."""
from __future__ import annotations

import pytest


@pytest.fixture(scope="module")
def routes():
    """Default-help command census."""
    from daecore.cli.parser.builder import build_parser
    from daecore.cli.parser.surface import command_routes

    return command_routes(build_parser())
