"""Small real wheels, so a test can have uv install them the way it installs a release."""
from __future__ import annotations

import base64
import hashlib
import zipfile
from pathlib import Path


def minimal_wheel(folder: Path, name: str, version: str, *, files: dict[str, str] | None = None,
                  programs: frozenset[str] = frozenset(), compression: int = zipfile.ZIP_STORED) -> Path:
    """Write a one-package wheel holding ``files`` beside its version. ``programs`` install as executable."""
    folder.mkdir(parents=True, exist_ok=True)
    info = f'{name}-{version}.dist-info'
    contents = {
        f'{name}/__init__.py': f'VERSION = {version!r}\n',
        **(files or {}),
        f'{info}/METADATA': f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n',
        f'{info}/WHEEL': 'Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n',
    }
    record = []
    for path, text in contents.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b'=').decode()
        record.append(f'{path},sha256={digest},{len(text.encode())}')
    contents[f'{info}/RECORD'] = '\n'.join([*record, f'{info}/RECORD,,']) + '\n'
    wheel = folder / f'{name}-{version}-py3-none-any.whl'
    with zipfile.ZipFile(wheel, 'w', compression) as archive:
        for path, text in contents.items():
            archive.writestr(path, text)
            if path in programs:
                archive.getinfo(path).external_attr = 0o755 << 16
    return wheel
