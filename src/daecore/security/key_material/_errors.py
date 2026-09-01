"""The one failure type every key-custody path raises.

It lives in its own module because the record layer raises it too and cannot
import the package facade that re-exports it.
"""
from __future__ import annotations


class KeyMaterialUnavailableError(RuntimeError):
    """Encrypted content needs a key this installation cannot deliver.

    Callers must not continue into the content plane on this error. The daemon
    boundary maps it to locked diagnostic mode when the home already holds
    encrypted artifacts, and to a refusal when it does not.

    Damaged custody records are the same answer to the same question: a
    provider record that cannot be trusted, or a home identity that cannot be
    established, means no key can be delivered. They subclass this so every
    designed-failure boundary catches them without having to enumerate the
    ways custody can be broken.
    """


__all__ = ['KeyMaterialUnavailableError']
