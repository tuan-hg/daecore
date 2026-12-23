"""Freed memory that a process still holds, and how to give it back to the system."""
from __future__ import annotations

import contextlib
import ctypes
import sys


def is_kept() -> bool:
    """Whether the C library holds freed memory until it is asked to return it, as the one on Linux does."""
    return sys.platform.startswith('linux')


def give_back() -> None:
    """Takes 1 to 13 ms."""
    if not is_kept():
        return
    with contextlib.suppress(OSError, AttributeError):  # another C library, such as musl, has no such call
        trim = ctypes.CDLL(None).malloc_trim
        trim.argtypes = [ctypes.c_size_t]
        trim(0)
