"""A fixed source tree whose fingerprints are pinned by value.

Every hashed name is lowercase so the path order, and with it each digest, is
the same on Windows and POSIX. Excluded material (bytecode, ``__pycache__``,
``.DS_Store``, a nested ``.git`` and the compiler's ``target`` tree) is present
so the pins also prove what a fingerprint ignores. The core's ``changelog.md``
counts toward the source tree hash but is not a declared build input, so the
core identity ignores it.
"""
from __future__ import annotations

from pathlib import Path

SOURCE_TREE_HASH = 'b9623feb901da74ed74e99dafc12bb32ea92ed3c0356fbe7608378c539415097'
# Seeded with the interpreter tag ``cpython-312`` and machine ``AMD64``.
NATIVE_CORE_IDENTITY = '2074e0491181fff04f0884aeb2b3a704c478f22a678a8ac0393f4c3021761f02'


def write_fingerprint_tree(root: Path) -> Path:
    """Materialise the fixture under ``root`` and return ``root``."""
    (root / 'src' / 'daecore' / 'templates').mkdir(parents=True)
    (root / 'src' / 'daecore' / '__pycache__').mkdir()
    (root / 'core' / 'src').mkdir(parents=True)
    (root / 'core' / 'target' / 'release').mkdir(parents=True)
    (root / 'core' / '.git').mkdir()
    (root / 'pyproject.toml').write_bytes(b'[project]\nname = "daecore"\n')
    (root / 'src' / 'daecore' / '__init__.py').write_bytes(b'"""pkg"""\n')
    (root / 'src' / 'daecore' / 'templates' / 'agents.md').write_bytes(b'v1\n')
    (root / 'src' / 'daecore' / '.DS_Store').write_bytes(b'noise')
    (root / 'src' / 'daecore' / '__pycache__' / 'x.cpython-312.pyc').write_bytes(b'\x00bytecode')
    (root / 'src' / 'daecore' / 'stale.pyc').write_bytes(b'\x00stale')
    (root / 'core' / 'pyproject.toml').write_bytes(
        b'[project]\nname = "daecore-core"\n[tool.daecore-core]\nbuild-inputs = ["pyproject.toml", "src/"]\n')
    (root / 'core' / 'src' / 'lib.rs').write_bytes(b'fn a() {}\n')
    (root / 'core' / 'changelog.md').write_bytes(b'## 0.1.0\n')
    (root / 'core' / 'target' / 'release' / 'core.dll').write_bytes(b'output')
    (root / 'core' / '.git' / 'HEAD').write_bytes(b'ref: refs/heads/main\n')
    return root
