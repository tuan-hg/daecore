"""A process started in another runtime's Python runs a stable entry, never an internal module.

An update, a hand-over and setup start work in another runtime: the candidate an update built, the runtime it
replaces, the runtime an interrupted update pinned, or the runtime setup verifies. That runtime can belong to
another release, so these starts run ``python -m daecore.entry <entry>`` or a public command (the command line
or the MCP launcher), never one of its modules by path. A command written out with ``-m``, and a module command
built for another interpreter (``python_module_command(..., python=...)``), must name one of those. A child of
this same Python runs this process's own code, so ``python_module_command`` without an interpreter may name any
module.

The entries are a contract between releases: ``CONTRACT`` may only grow, and every start names an entry the
module holds.
"""
from __future__ import annotations

import ast
from pathlib import Path

from daecore import entry
from tests.architecture import _census

#: Every entry a release has offered. Other releases call them by name, so none may be renamed or removed.
CONTRACT = frozenset({
    'activate', 'candidate-check', 'doctor', 'finish-update', 'status-snapshot', 'update', 'update-protocol',
})
ENTRY_MODULE = 'daecore.entry'
#: Modules other releases and hosts start by path, as public as the command line itself.
PUBLIC_MODULES = frozenset({'daecore.cli', 'daecore.scripts.mcp_launcher'})
_BUILDER = 'python_module_command'
_UNNAMED = '<not a literal module name>'


def _literal(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _starts(tree: ast.AST) -> list[tuple[str, str | None]]:
    """Each (module, entry) a source starts in another interpreter; the entry is the argument after the module."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, 'attr', None)
            other = any(keyword.arg == 'python'
                        and not (isinstance(keyword.value, ast.Constant) and keyword.value.value is None)
                        for keyword in node.keywords)
            if name == _BUILDER and other:
                arguments = [*node.args, None]
                found.append((_literal(arguments[0]) or _UNNAMED, _literal(arguments[1])))
            items = node.args
        elif isinstance(node, ast.List | ast.Tuple):
            items = node.elts
        else:
            continue
        for position, item in enumerate(items):
            if _literal(item) == '-m':
                following = [*items[position + 1:position + 3], None, None]
                found.append((_literal(following[0]) or _UNNAMED, _literal(following[1])))
    return found


def _census_of_starts(root: Path) -> dict[str, list[tuple[str, str | None]]]:
    found = {}
    for path in sorted((root / 'src').rglob('*.py')):
        if '__pycache__' not in path.parts:
            starts = _starts(ast.parse(path.read_bytes()))
            if starts:
                found[path.relative_to(root).as_posix()] = starts
    return found


def test_the_entries_only_grow():
    assert set(entry.ENTRIES) == CONTRACT, (
        'an entry is a contract with other releases: add a new one to CONTRACT, and never rename or remove one'
    )


def test_another_runtime_is_started_only_through_an_entry_or_a_public_command():
    found = _census_of_starts(_census.REPO)
    internal = sorted(f'{path}: {module}' for path, starts in found.items() for module, _entry in starts
                      if module != ENTRY_MODULE and module not in PUBLIC_MODULES)
    assert internal == [], f'start these through an entry of {ENTRY_MODULE}, not by module path: {internal}'
    unknown = sorted(f'{path}: {name}' for path, starts in found.items() for module, name in starts
                     if module == ENTRY_MODULE and name not in entry.ENTRIES)
    assert unknown == [], f'these starts name no entry of {ENTRY_MODULE}: {unknown}'
    started = {name for starts in found.values() for module, name in starts if module == ENTRY_MODULE}
    assert started, 'the census found no start of an entry, so it no longer reads the sources it should'


def test_a_start_by_module_path_is_found(tmp_path):
    source = tmp_path / 'src' / 'daecore' / 'example.py'
    source.parent.mkdir(parents=True)
    source.write_text(
        'def probe(python, run, python_module_command):\n'
        "    run([python, '-I', '-m', 'daecore.daemon.status'])\n"
        "    run([python, '-m', __name__, '--flag'])\n"
        "    run(python_module_command('daecore.daemon.status', python=python))\n"
        "    run(python_module_command('daecore.transfer._verify'))\n"
        "    run(python_module_command('daecore.transfer._verify', python='C:/other/python.exe'))\n"
        "    run(python_module_command('daecore.transfer._verify', python=None))\n"
        "    run([python, '-m', 'daecore.entry', 'no-such-entry'])\n",
        encoding='utf-8',
    )
    assert _census_of_starts(tmp_path) == {'src/daecore/example.py': [
        ('daecore.daemon.status', None), (_UNNAMED, '--flag'), ('daecore.daemon.status', None),
        ('daecore.transfer._verify', None), ('daecore.entry', 'no-such-entry'),
    ]}
