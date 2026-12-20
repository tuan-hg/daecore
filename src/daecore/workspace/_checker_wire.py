"""Exchange bounded folder observations using the platform's native path bytes."""
from __future__ import annotations

import json
import os
import secrets
from pathlib import Path

from daecore.workspace.filesystem import RootObservation, parse_root_identity, replacement

_LIMIT = 66_560
_MAGIC = b'DCF1'


def _encode(path):
    return path.encode('utf-16le', 'surrogatepass') if os.name == 'nt' else os.fsencode(path)


def _decode(raw):
    text = raw.decode('utf-16le', 'surrogatepass') if os.name == 'nt' else os.fsdecode(raw)
    if '\0' in text or not Path(text).is_absolute():
        raise ValueError('invalid file checker path')
    return text


def _read(stream):
    header = stream.read(4)
    size = int.from_bytes(header, 'little')
    if len(header) != 4 or not 0 < size <= _LIMIT:
        raise ValueError('invalid file checker frame')
    data = stream.read(size)
    if len(data) != size:
        raise ValueError('incomplete file checker frame')
    return data


def ready(stream):
    if _read(stream) != _MAGIC + b'\tready':
        raise ValueError('incompatible file checker')


def _identity(data):
    device, file_id, birth, volume = data.decode('ascii').split(',')
    numbers = (device, file_id, birth)
    if any(not value.isdecimal() or len(value) > 39 for value in numbers):
        raise ValueError('invalid file checker identity')
    parts = [*map(int, numbers), volume]
    if parts[0] >= 1 << 64 or parts[2] >= 1 << 64:
        raise ValueError('invalid file checker metadata')
    token = json.dumps(parts, separators=(',', ':'))
    parse_root_identity(token)
    return token


def _diagnostic(code, root):
    if not code.isdigit() or len(code) > 9:
        raise ValueError('invalid file checker error')
    number = int(code)
    path = str(Path(root))
    if not number:
        return f'workspace root cannot be read or traversed: {path}'
    if os.name == 'nt':
        import ctypes

        return str(OSError(0, ctypes.FormatError(number).rstrip('. \r\n'), path, number))
    return str(OSError(number, os.strerror(number), path))


def _unavailable(root, state, value, can_be_missing):
    if value:
        raise ValueError('unexpected file checker identity')
    if state == b'unverified':
        return RootObservation('inaccessible', root, detail='original storage is unavailable or unverified')
    if state == b'missing' and can_be_missing:
        return RootObservation('missing', root)
    raise ValueError('invalid file checker absence')


def _present(value, path, expected):
    token = _identity(value)
    if expected and parse_root_identity(token) != expected:
        raise ValueError('file checker returned a different workspace')
    return RootObservation('present', _decode(path), token)


def _replacement(root, value, expected):
    token = _identity(value)
    if not expected or parse_root_identity(token) == expected:
        raise ValueError('invalid file checker replacement')
    return replacement(root, token)


def _moved(value, path, expected, identity):
    if not expected or not all(expected[1:3]):
        raise ValueError('unverified file checker move')
    result = _present(value, path, expected)
    return RootObservation('present', result.path, identity)


def _observation(response, root, identity, folder):
    prior = parse_root_identity(identity) if identity else None
    state, value, path = response.split(b'\t', 2)
    expected = None if folder else prior
    if state == b'present':
        return _present(value, path, expected)
    if state == b'moved':
        return _moved(value, path, expected, identity)
    if state == b'error':
        return RootObservation('inaccessible', root, detail=_diagnostic(value, _decode(path) if path else root))
    if path:
        raise ValueError('unexpected file checker path')
    if state == b'replaced':
        return _replacement(root, value, expected)
    return _unavailable(root, state, value, folder or prior)


def check(child, root, identity, *, folder):
    prior = parse_root_identity(identity) if identity else None
    mode = b'folder' if folder else b'workspace'
    key = b'\t'.join((_MAGIC, secrets.token_hex(16).encode(), mode, b''))
    token = ','.join(map(str, prior)).encode('ascii') if prior else b''
    path = os.path.abspath(str(Path(root))) if not Path(root).is_absolute() else str(Path(root))
    frame = key + token + b'\t' + _encode(path)
    if len(frame) > _LIMIT:
        raise ValueError('file checker request exceeds its bound')
    child.stdin.write(len(frame).to_bytes(4, 'little') + frame)
    child.stdin.flush()
    reply = _read(child.stdout)
    if not reply.startswith(key):
        raise ValueError('file checker response does not match the request')
    return _observation(reply[len(key):], root, identity, folder)
