"""Which environment an installer's console wrapper runs, read from the wrapper's bytes without running it."""
from __future__ import annotations

import os
import shlex
from pathlib import Path


def launcher_seed_venv(launcher: Path) -> tuple[Path | None, bool, str]:
    """Resolve a console wrapper's interpreter and owner from its bytes.

    uv's Windows launcher names its interpreter in a resource. Distlib's Windows launcher stores the shebang
    immediately before its zip payload; POSIX console scripts put the same shebang on line one, or distlib's
    ``/bin/sh`` trampoline. Returns the interpreter's environment (None when it cannot be read), whether the
    wrapper runs ``_daecore_entry``, and what was found.
    """
    try:
        payload = launcher.read_bytes()
    except OSError as exc:
        return None, False, f'launcher is unreadable: {exc}'
    wrapper_current = b'_daecore_entry' in payload
    if os.name == 'nt' and payload.startswith(b'MZ'):
        uv = _uv_interpreter(launcher)
        if uv is not None:
            owner, detail = uv
            if owner is None:
                return None, False, detail
            return owner, wrapper_current, detail
    if payload.startswith(b'#!/bin/sh\n'):
        owner, detail = _trampoline_interpreter(payload)
    else:
        owner, detail = _shebang_interpreter(payload)
    return owner, wrapper_current, detail


def _uv_interpreter(launcher: Path) -> tuple[Path | None, str] | None:
    """The environment a uv launcher names, or None when the file has no uv resources.

    uv stores its interpreter in a PE resource, not a distlib shebang.
    LOAD_LIBRARY_AS_DATAFILE reads resources without executing the binary.
    """
    import pywintypes
    import win32api
    import win32con

    module = None
    try:
        module = win32api.LoadLibraryEx(str(launcher), 0, win32con.LOAD_LIBRARY_AS_DATAFILE)
        kind = win32api.LoadResource(module, 10, 'UV_TRAMPOLINE_KIND')
        raw = win32api.LoadResource(module, 10, 'UV_PYTHON_PATH')
        if kind != b'\x01':
            return None, 'uv launcher is not a console script'
        python = Path(raw.decode('utf-8'))
        if not python.is_absolute():
            python = launcher.parent / python
        return python.resolve().parent.parent, 'uv launcher interpreter resolved'
    except pywintypes.error:
        return None  # distlib launchers have no uv resources; their shebang is read instead.
    except (UnicodeError, ValueError, OSError):
        return None, 'uv launcher interpreter is malformed'
    finally:
        if module is not None:
            win32api.FreeLibrary(module)


def _trampoline_interpreter(payload: bytes) -> tuple[Path | None, str]:
    """The environment distlib's ``/bin/sh`` trampoline runs; distlib uses it for spaces and long shebangs."""
    lines = payload.splitlines()
    prefix, suffix = b"'''exec' ", b' "$0" "$@"'
    if (len(lines) < 3 or lines[2] != b"' '''"
            or not lines[1].startswith(prefix) or not lines[1].endswith(suffix)):
        return None, 'launcher interpreter trampoline is malformed'
    try:
        command = shlex.split(lines[1][len(prefix):-len(suffix)].decode('utf-8'))
    except (UnicodeDecodeError, ValueError):
        return None, 'launcher interpreter trampoline is malformed'
    if not command:
        return None, 'launcher interpreter path is empty'
    return Path(command[0]).parent.parent, 'launcher interpreter resolved'


def _shebang_span(payload: bytes) -> tuple[int, int]:
    """Where the shebang starts and where its line ends; a start of -1 means there is none.

    A script's shebang is its first line. A Windows launcher's sits directly before its zip payload: anchoring it
    to the zip header, instead of searching from the end, keeps zip metadata that holds the two bytes ``#!`` from
    passing for it.
    """
    if payload.startswith(b'#!'):
        return 0, payload.find(b'\n', 0)
    zip_header = payload.find(b'PK\x03\x04')
    marker = payload.rfind(b'#!', 0, zip_header) if zip_header >= 0 else -1
    end = payload.find(b'\n', marker) if marker >= 0 else -1
    # Windows distlib can append CRLF to a shebang already ending in LF.
    # Accept its extra line ending, but no intervening script or metadata.
    if end < 0 or end >= zip_header or payload[end + 1:zip_header] not in (b'', b'\r\n'):
        marker = -1
    return marker, end


def _shebang_interpreter(payload: bytes) -> tuple[Path | None, str]:
    """The environment a shebang names."""
    marker, end = _shebang_span(payload)
    if marker < 0:
        return None, 'launcher interpreter marker is missing'
    if end < 0:
        return None, 'launcher interpreter marker is incomplete'
    try:
        raw_python = payload[marker + 2:end].decode('utf-8').strip().strip('"')
    except UnicodeDecodeError:
        return None, 'launcher interpreter marker is not UTF-8'
    if not raw_python:
        return None, 'launcher interpreter path is empty'
    return Path(raw_python).parent.parent, 'launcher interpreter resolved'
