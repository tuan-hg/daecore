"""Let a direct terminal writer step live rows aside without the renderer.

A model download's progress bar writes straight to the terminal. The renderer
that draws live rows registers here, when it loads, how to suspend them, so
model loading code can ask for that without importing the renderer. A process
that never loaded the renderer has no live rows to suspend.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext

_suspend: Callable[[], AbstractContextManager] | None = None


def register(suspend: Callable[[], AbstractContextManager]) -> None:
    """Install the renderer's suspension; the renderer registers once on load."""
    global _suspend
    _suspend = suspend


def suspended() -> AbstractContextManager:
    """Live rows stepped aside, or nothing when no renderer is loaded."""
    return nullcontext() if _suspend is None else _suspend()


__all__ = ["register", "suspended"]
