"""No ordinary product writer can mint a retired assessment event."""
from __future__ import annotations

import ast
from pathlib import Path

from daecore.memory.sqlcipher_backend import SqlcipherBackend
from daecore.memory.store import MemoryStore

_SRC = Path(__file__).resolve().parents[2] / 'src' / 'daecore'
_RETIRED_NAMES = {'USED', 'VALIDATED', 'CONTRADICTED'}
_RETIRED_VALUES = {'used', 'validated', 'contradicted'}


def _event_type_aliases(tree: ast.Module) -> tuple[set[str], set[str]]:
    names = {'MemoryEventType'}
    modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in {
            'daecore.memory',
            'daecore.memory.schema',
        }:
            names.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name == 'MemoryEventType'
            )
        elif isinstance(node, ast.Import):
            modules.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name == 'daecore.memory.schema'
            )
    return names, modules


def _is_event_type(value: ast.expr, names: set[str], modules: set[str]) -> bool:
    if isinstance(value, ast.Name):
        return value.id in names
    return (
        isinstance(value, ast.Attribute)
        and value.attr == 'MemoryEventType'
        and isinstance(value.value, ast.Name)
        and value.value.id in modules
    )


def _mentions_retired_event(tree: ast.Module) -> bool:
    names, modules = _event_type_aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in _RETIRED_NAMES and _is_event_type(
                node.value, names, modules,
            ):
                return True
        elif isinstance(node, ast.Call) and _is_event_type(
            node.func, names, modules,
        ):
            if any(
                isinstance(arg, ast.Constant) and arg.value in _RETIRED_VALUES
                for arg in node.args
            ):
                return True
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == 'getattr'
            and len(node.args) >= 2
            and _is_event_type(node.args[0], names, modules)
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in _RETIRED_NAMES
        ):
            return True
    return False


def test_no_public_single_event_writer_survives() -> None:
    for owner in (MemoryStore, SqlcipherBackend):
        assert not hasattr(owner, 'append_event')
        assert not hasattr(owner, 'append_event_type')


def test_only_reader_vocabulary_names_retired_assessments() -> None:
    references = set()
    for path in _SRC.rglob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        if _mentions_retired_event(tree):
            references.add(path.relative_to(_SRC).as_posix())

    assert references == {'memory/lifecycle.py', 'memory/schema.py'}
