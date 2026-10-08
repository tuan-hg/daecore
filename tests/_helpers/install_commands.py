"""Install command steps for tests that must never run one."""
from __future__ import annotations

import pytest

from daecore.setup.install.types import InstallCommands


def unreachable_install_commands() -> InstallCommands:
    """Commands that fail the test if install runs any of them."""

    def refuse(*_args, **_kwargs):
        pytest.fail('install ran a command step this test never expects')

    return InstallCommands(prepare_models=refuse, refresh=refuse, doctor=refuse)
