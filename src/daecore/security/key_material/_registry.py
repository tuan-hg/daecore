"""The explicit provider list and the per-platform provisioning order.

Providers are named here and nowhere else. Adding one means writing a real
adapter with a real threat model and adding a row to :data:`_PROVIDERS`; there
is no module-name dispatch, no import-by-string, and no placeholder entry for a
backend that is not implemented.
"""
from __future__ import annotations

import sys
from enum import Enum
from types import ModuleType

# Imported by full module path rather than as attributes of the package, so
# the registry depends on the adapters alone and not on the interface that
# imports it.
import daecore.security.key_material._dpapi as _dpapi
import daecore.security.key_material._os_keychain as _os_keychain


class ProviderId(Enum):
    """Every key source Daecore can hold an installation master in."""

    WINDOWS_DPAPI = 'windows-dpapi'
    OS_KEYCHAIN = 'os-keychain'
    MACHINE_DERIVED = 'machine-derived'


_PROVIDERS: dict[ProviderId, ModuleType] = {
    ProviderId.WINDOWS_DPAPI: _dpapi,
    ProviderId.OS_KEYCHAIN: _os_keychain,
}
"""Real, implemented adapters. ``MACHINE_DERIVED`` is deliberately absent: it
persists nothing, is never provisioned, and is only reachable through the
explicit development override."""


def adapter(provider: ProviderId) -> ModuleType | None:
    """The adapter implementing ``provider``, or None when it has none."""
    return _PROVIDERS.get(provider)


def description(provider: ProviderId) -> str:
    module = _PROVIDERS.get(provider)
    if module is None:
        import daecore.security.key_material._machine as _machine

        return _machine.DESCRIPTION
    return module.DESCRIPTION


def provisioning_order() -> tuple[ProviderId, ...]:
    """Which providers a FRESH home tries, in order, and only once.

    Windows tries its OS-sealed storage first and then its credential store.
    macOS and Linux use their real OS keychain. Selection happens exactly once
    per home; later starts consult only the recorded choice.
    """
    if sys.platform == 'win32':
        return (ProviderId.WINDOWS_DPAPI, ProviderId.OS_KEYCHAIN)
    if sys.platform == 'darwin' or sys.platform.startswith('linux'):
        return (ProviderId.OS_KEYCHAIN,)
    return ()


def known_providers() -> tuple[ProviderId, ...]:
    """Every implemented provider, independent of platform.

    Deletion enumerates this so a purge cannot leave material behind that a
    since-changed platform order would no longer visit.
    """
    return tuple(_PROVIDERS)


__all__ = [
    'ProviderId',
    'adapter',
    'description',
    'known_providers',
    'provisioning_order',
]
