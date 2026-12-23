"""Memory that a process holds and no longer uses, and how to give it back to the system."""
from __future__ import annotations

import contextlib
import ctypes
import sys
import threading

_unused_pages = threading.Event()


def expect_unused_pages() -> None:
    """Note that this process is about to fill RAM with pages it will hardly read again.

    Loading and first running a model on a graphics card does that. Only Windows takes such pages out on request.
    """
    if sys.platform == 'win32':
        _unused_pages.set()


def is_kept() -> bool:
    """Whether there is memory to give back. The C library on Linux keeps all that was freed until it is asked."""
    return sys.platform.startswith('linux') or _unused_pages.is_set()


def give_back() -> None:
    """Takes 1 to 13 ms on Linux and about 0.1 s on Windows, where the next work then waits for the pages it needs."""
    with contextlib.suppress(OSError, AttributeError):  # another C library, such as musl, has no such call
        if sys.platform.startswith('linux'):
            trim = ctypes.CDLL(None).malloc_trim
            trim.argtypes = [ctypes.c_size_t]
            trim(0)
        elif _unused_pages.is_set():
            _unused_pages.clear()
            empty = ctypes.WinDLL('kernel32').K32EmptyWorkingSet
            empty.argtypes = [ctypes.c_void_p]
            empty(ctypes.c_void_p(-1))  # Windows reads -1 as the calling process
