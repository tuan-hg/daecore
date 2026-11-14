"""Which environment an installer's console wrapper runs, read from the wrapper's bytes without running it."""
from __future__ import annotations

import os
import shlex
from pathlib import Path


def launcher_seed_venv(launcher: Path) -> tuple[Path | None, bool, str]:
    """Resolve a console wrapper's interpreter and owner from its bytes.

    Distlib's Windows launcher stores the shebang immediately before its zip
    payload; POSIX console scripts put the same shebang on line one. Anchor the
    Windows marker to the zip header instead of searching from the end: arbitrary
    zip metadata may contain the two bytes ``#!``.
    """
    try:
        payload = launcher.read_bytes()
    except OSError as exc:
        return None, False, f'launcher is unreadable: {exc}'
    wrapper_current = b'_daecore_entry' in payload
    if os.name == 'nt' and payload.startswith(b'MZ'):
        # uv stores its interpreter in a PE resource, not a distlib shebang.
        # LOAD_LIBRARY_AS_DATAFILE reads resources without executing the binary.
        import pywintypes
        import win32api
        import win32con

        module = None
        try:
            module = win32api.LoadLibraryEx(str(launcher), 0, win32con.LOAD_LIBRARY_AS_DATAFILE)
            kind = win32api.LoadResource(module, 10, 'UV_TRAMPOLINE_KIND')
            raw = win32api.LoadResource(module, 10, 'UV_PYTHON_PATH')
            if kind != b'\x01':
                return None, False, 'uv launcher is not a console script'
            python = Path(raw.decode('utf-8'))
            if not python.is_absolute():
                python = launcher.parent / python
            return python.resolve().parent.parent, wrapper_current, 'uv launcher interpreter resolved'
        except pywintypes.error:
            pass  # distlib launchers have no uv resources; inspect their shebang below.
        except (UnicodeError, ValueError, OSError):
            return None, False, 'uv launcher interpreter is malformed'
        finally:
            if module is not None:
                win32api.FreeLibrary(module)
    if payload.startswith(b'#!/bin/sh\n'):
        # Distlib uses this exact trampoline for spaces and long shebangs.
        lines = payload.splitlines()
        prefix, suffix = b"'''exec' ", b' "$0" "$@"'
        if (len(lines) < 3 or lines[2] != b"' '''"
                or not lines[1].startswith(prefix) or not lines[1].endswith(suffix)):
            return None, wrapper_current, 'launcher interpreter trampoline is malformed'
        try:
            command = shlex.split(lines[1][len(prefix):-len(suffix)].decode('utf-8'))
        except (UnicodeDecodeError, ValueError):
            return None, wrapper_current, 'launcher interpreter trampoline is malformed'
        if not command:
            return None, wrapper_current, 'launcher interpreter path is empty'
        return Path(command[0]).parent.parent, wrapper_current, 'launcher interpreter resolved'
    if payload.startswith(b'#!'):
        marker = 0
        end = payload.find(b'\n', marker)
    else:
        zip_header = payload.find(b'PK\x03\x04')
        marker = payload.rfind(b'#!', 0, zip_header) if zip_header >= 0 else -1
        end = payload.find(b'\n', marker) if marker >= 0 else -1
        # Windows distlib can append CRLF to a shebang already ending in LF.
        # Accept its extra line ending, but no intervening script or metadata.
        if end < 0 or end >= zip_header or payload[end + 1:zip_header] not in (b'', b'\r\n'):
            marker = -1
    if marker < 0:
        return None, wrapper_current, 'launcher interpreter marker is missing'
    if end < 0:
        return None, wrapper_current, 'launcher interpreter marker is incomplete'
    try:
        raw_python = payload[marker + 2:end].decode('utf-8').strip().strip('"')
    except UnicodeDecodeError:
        return None, wrapper_current, 'launcher interpreter marker is not UTF-8'
    if not raw_python:
        return None, wrapper_current, 'launcher interpreter path is empty'
    python = Path(raw_python)
    return python.parent.parent, wrapper_current, 'launcher interpreter resolved'
