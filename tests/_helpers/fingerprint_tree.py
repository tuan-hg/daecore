"""A fixed source tree whose fingerprints are pinned by value.

Every hashed name is lowercase so the path order, and with it each digest, is
the same on Windows and POSIX. Excluded material (bytecode, ``__pycache__``,
``.DS_Store``, a nested ``.git`` and the compiler's ``target`` tree) is present
so the pins also prove what a fingerprint ignores.
"""
from __future__ import annotations

from pathlib import Path

SOURCE_TREE_HASH = 'c732160a74666a6efe9e1c9e198f96d975b42deb860f1caa670b280f86499051'
# Seeded with the interpreter tag ``cpython-312`` and machine ``AMD64``.
NATIVE_CORE_IDENTITY = '4f8536983de0e1d2f70a29a35a063a89c0e07579d7cd9ec7dc14d697797575d5'


def write_fingerprint_tree(root: Path) -> Path:
    """Materialise the fixture under ``root`` and return ``root``."""
    (root / 'src' / 'daecore' / 'templates').mkdir(parents=True)
    (root / 'src' / 'daecore' / '__pycache__').mkdir()
    (root / 'native' / 'src').mkdir(parents=True)
    (root / 'native' / 'target' / 'release').mkdir(parents=True)
    (root / 'native' / '.git').mkdir()
    (root / 'pyproject.toml').write_bytes(b'[project]\nname = "daecore"\n')
    (root / 'src' / 'daecore' / '__init__.py').write_bytes(b'"""pkg"""\n')
    (root / 'src' / 'daecore' / 'templates' / 'agents.md').write_bytes(b'v1\n')
    (root / 'src' / 'daecore' / '.DS_Store').write_bytes(b'noise')
    (root / 'src' / 'daecore' / '__pycache__' / 'x.cpython-312.pyc').write_bytes(b'\x00bytecode')
    (root / 'src' / 'daecore' / 'stale.pyc').write_bytes(b'\x00stale')
    (root / 'native' / 'pyproject.toml').write_bytes(b'[project]\nname = "daecore-core"\n')
    (root / 'native' / 'src' / 'lib.rs').write_bytes(b'fn a() {}\n')
    (root / 'native' / 'target' / 'release' / 'core.dll').write_bytes(b'output')
    (root / 'native' / '.git' / 'HEAD').write_bytes(b'ref: refs/heads/main\n')
    return root
