"""A package index on disk, so a real `daecore update` can run before anything is published.

The product takes its packages from uv's own index settings and has no override of its
own. A run points ``UV_INDEX`` here, which uv asks before its default index: a package
this folder holds comes only from here, and anything else still comes from PyPI.
"""
from __future__ import annotations

import hashlib
import html
import re
import shutil
from collections.abc import Iterable
from pathlib import Path

NAME = 'verifier'


def _project(wheel: Path) -> str:
    return re.sub(r'[-_.]+', '-', wheel.name.split('-', 1)[0]).lower()


def write_index(root: Path, wheels: Iterable[Path]) -> str:
    """Lay ``wheels`` out as a simple index under ``root``; returns its ``UV_INDEX`` value."""
    root.mkdir(parents=True, exist_ok=False)
    projects: dict[str, list[str]] = {}
    for wheel in wheels:
        project = root / _project(wheel)
        project.mkdir(exist_ok=True)
        with shutil.copyfile(wheel, project / wheel.name).open('rb') as copied:
            digest = hashlib.file_digest(copied, 'sha256').hexdigest()
        projects.setdefault(project.name, []).append(
            f'<a href="{html.escape(wheel.name)}#sha256={digest}">{html.escape(wheel.name)}</a>'
        )
    for name, links in projects.items():
        body = '\n'.join(sorted(links))
        (root / name / 'index.html').write_text(
            f'<!DOCTYPE html><html><body>\n{body}\n</body></html>\n', encoding='utf-8',
        )
    return f'{NAME}={root.as_uri()}'


__all__ = ['NAME', 'write_index']
