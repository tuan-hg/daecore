"""Let a test describe the machine that Daecore's hardware decisions read, whatever machine runs it."""
from __future__ import annotations

import importlib
import platform
import sys

# Each published module that branches on ``sys.platform`` to describe the machine it runs on.
_PLATFORM_READERS = (
    'daecore.runtime_contracts',
    'daecore.inference.accelerator',
    'daecore.inference.hardware',
    'daecore.inference.system',
)


class _System:
    """The running ``sys`` module under another operating system's name."""

    def __init__(self, name: str):
        self.platform = name

    def __getattr__(self, name):
        return getattr(sys, name)


def simulate_host(monkeypatch, system: str, machine: str = 'x86_64', *, modules=()) -> None:
    """Make hardware decisions see ``system``, a ``sys.platform`` value, and the processor ``machine``.

    Profile, provider and label rules read the operating system and processor type of the machine
    they run on. A test of the rule for stated hardware, such as an NVIDIA card in an x64 Windows
    machine, pins both, so it gives the same answer on an Apple silicon Mac as on that machine.
    ``modules`` adds internal modules that read the platform and that the calling test may reach.
    """
    for module in (*map(importlib.import_module, _PLATFORM_READERS), *modules):
        monkeypatch.setattr(module, 'sys', _System(system))
    monkeypatch.setattr(platform, 'machine', lambda: machine)
