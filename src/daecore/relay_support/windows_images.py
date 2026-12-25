"""The display metadata of a private Windows interpreter, shared by setup and launch.

Rebuild the expected file in memory from the selected Python on every use.
Only the version resource of the unsigned, managed x64 build can differ.
There is no manifest of executable hashes to trust and no write on startup.
"""
from __future__ import annotations

import stat
import struct
from pathlib import Path

WINDOWS_SERVICE = 'Daecore'
WINDOWS_CONNECTION = 'Daecore Agent Connection'  # The relay's build reads it.
_MAX_IMAGE_BYTES = 1024 * 1024


def _version_field(key: str, value: str) -> bytes:
    """One DWORD-aligned Windows VERSIONINFO String, including both terminators."""
    name = (key + '\0').encode('utf-16-le')
    text = (value + '\0').encode('utf-16-le')
    payload = name + bytes(-(6 + len(name)) % 4) + text
    size = 6 + len(payload)
    return struct.pack('<HHH', size, len(text) // 2, 1) + payload + bytes(-size % 4)


def _version_resource(python: Path, image: bytes) -> bytes | None:
    import ctypes

    # The PE32+ certificate directory follows four other data directories.
    # Never invalidate a signature or guess a resource offset in an unknown file.
    pe = int.from_bytes(image[60:64], 'little')
    directory = pe + 24 + 112
    if (image[:2] != b'MZ' or image[pe:pe + 6] != b'PE\0\0\x64\x86'
            or image[pe + 24:pe + 26] != b'\x0b\x02'
            or image[directory + 32:directory + 40] != bytes(8)):
        return None
    version = ctypes.WinDLL('version')
    size = version.GetFileVersionInfoSizeW(str(python), None)
    if not 0 < size <= 65536:
        return None
    data = ctypes.create_string_buffer(size)
    if not version.GetFileVersionInfoW(str(python), 0, size, data):
        return None
    block = data.raw[:int.from_bytes(data.raw[:2], 'little')]
    return block if block and image.count(block) == 1 else None


def labeled_interpreter(python: Path, title: str) -> bytes | None:
    """Derive the exact bytes for a role. Unknown resource layouts keep Python."""
    info = python.lstat()
    if (not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400
            or not 0 < info.st_size <= _MAX_IMAGE_BYTES):
        return None
    with python.open('rb') as stream:
        image = stream.read(_MAX_IMAGE_BYTES + 1)
    if len(image) != info.st_size:
        return None
    resource = _version_resource(python, image)
    if resource is None:
        return None

    # The private Python ships one neutral Unicode string table. Preserve
    # its versions, attribution, copyright, original file name and translation.
    company = _version_field('CompanyName', 'Python Software Foundation')
    old = company + _version_field('FileDescription', 'Python')
    new = _version_field('CompanyName', 'Daecore') + _version_field('FileDescription', title)
    product = _version_field('ProductName', 'Python')
    # VS_VERSION_INFO, StringFileInfo and its only StringTable.
    containers = ((0, 'VS_VERSION_INFO'), (92, 'StringFileInfo'), (128, '000004b0'))
    if (any(not resource.startswith((key + '\0').encode('utf-16-le'), start + 6)
            for start, key in containers) or not resource.startswith(old, 152)
            or resource.count(old) != 1 or resource.count(product) != 1 or len(new) > len(old)):
        return None
    changed = bytearray(resource.replace(old, new, 1).replace(product, _version_field('ProductName', 'Daecore'), 1))
    # Keep every other PE byte at the same offset, including the code and imports.
    saved = len(resource) - len(changed)
    for start, _key in containers:
        length = int.from_bytes(resource[start:start + 2], 'little')
        if length <= saved or start + length > len(resource):
            return None
        struct.pack_into('<H', changed, start, length - saved)
    return image.replace(resource, changed + bytes(saved), 1)


def matches_image(path: Path, expected: bytes) -> bool:
    """Compare the whole file, including length. Never follow a link."""
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400
            or info.st_size != len(expected)):
        return False
    with path.open('rb') as stream:
        return stream.read(len(expected) + 1) == expected
