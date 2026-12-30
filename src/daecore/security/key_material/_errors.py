"""The failure types of the key code, apart from the package so that the record layer can raise them too."""
from __future__ import annotations


class KeyMaterialUnavailableError(RuntimeError):
    """Encrypted content needs a key that this installation cannot deliver, so no caller may go on to content.

    Damaged key records subclass this, so every place that reports a missing key reports them too.
    """


class KeyMaterialBusyError(KeyMaterialUnavailableError):
    """A file that would prove the key cannot be read right now, which says nothing about the key. Try again."""


__all__ = ['KeyMaterialBusyError', 'KeyMaterialUnavailableError']
