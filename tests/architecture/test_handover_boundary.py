"""What a handover may import, at each of its two stages.

``_handover.py`` runs on whatever Python a launcher has, which holds nothing but uv. The rest
of an install runs on the managed Python, in a small environment holding ``handover.lock``.
Imports sit inside functions and platform branches, so importing these modules proves little:
a missing package fails only when its line first runs, on that platform. These tests read the
source instead, every import at any depth.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / 'src'
HANDOVER = SRC / 'daecore' / '_handover.py'
#: What ``handover.lock`` provides: packaging, psutil, and on Windows pywin32's modules.
LOCKED_MODULES = frozenset({
    'ntsecuritycon', 'packaging', 'psutil', 'pywintypes', 'win32api', 'win32con', 'win32file', 'win32security',
})


def _imported(path: Path) -> set[str]:
    """Every absolute module name ``path`` imports, nested ones included."""
    package = path.relative_to(SRC).parent.parts
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_bytes())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[:len(package) - node.level + 1] if node.level else ()
            module = '.'.join((*base, *(node.module or '').split('.'))).rstrip('.')
            names.add(module)
            names.update(f'{module}.{alias.name}' for alias in node.names)
    return names


def _source_of(module: str) -> Path | None:
    """The file behind a first-party module name, or ``None`` for a name that is not one."""
    base = SRC.joinpath(*module.split('.'))
    return next((path for path in (base / '__init__.py', base.with_suffix('.py')) if path.is_file()), None)


def _reachable_imports(start: str) -> dict[str, set[str]]:
    """Every outside top-level package reachable from ``start``, and which files import it."""
    outside: dict[str, set[str]] = {}
    seen: set[Path] = set()
    pending = [start]
    while pending:
        path = _source_of(pending.pop())
        if path is None or path in seen:
            continue
        seen.add(path)
        for name in _imported(path):
            parts = name.split('.')
            if parts[0] in ('daecore', '_daecore_entry'):
                pending.extend('.'.join(parts[:depth]) for depth in range(1, len(parts) + 1))
            else:
                outside.setdefault(parts[0], set()).add(path.relative_to(SRC).as_posix())
    return outside


def test_the_handover_file_imports_only_the_standard_library():
    outside = {name.split('.')[0] for name in _imported(HANDOVER)} - set(sys.stdlib_module_names)
    assert not outside, 'this file runs on a Python that holds nothing but uv'


def test_the_handover_file_parses_as_python_3_12():
    ast.parse(HANDOVER.read_bytes(), feature_version=(3, 12))


def test_the_install_imports_only_what_its_environment_holds():
    outside = _reachable_imports('daecore.release_install')
    unexpected = {name: sorted(files) for name, files in outside.items()
                  if name not in sys.stdlib_module_names and name not in LOCKED_MODULES}
    assert not unexpected, 'the handover environment holds the standard library and handover.lock alone'
