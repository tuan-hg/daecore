"""The registered work kinds are exactly the kinds the source creates.

Status reports held work of an unregistered kind as orphaned, so a kind missing
from the list would raise a false alarm and a stale entry would hide a real one.
"""
from __future__ import annotations

import ast
from collections import defaultdict

from daecore.operation_files.work_area import WORK_KINDS
from tests.architecture import _census

# Calls whose kind is a parameter, filled in by callers this census reads directly.
_KIND_FORWARDERS = frozenset({'operation_files/work_area.py', 'operations/rollback_snapshot.py'})


def _module_strings(tree: ast.Module) -> dict[str, str]:
    return {
        statement.targets[0].id: statement.value.value
        for statement in tree.body
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
        and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str)
    }


def _created_kinds() -> tuple[set[str], set[str]]:
    """Kinds passed to a work allocation or pin, and the files whose kind is not static."""
    trees = {path: ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
             for path in _census.source_python_files()}
    everywhere = defaultdict(set)
    for tree in trees.values():
        for name, value in _module_strings(tree).items():
            everywhere[name].add(value)
    kinds, dynamic = set(), set()
    for path, tree in trees.items():
        local = _module_strings(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, 'attr', getattr(node.func, 'id', None))
            if name == 'RollbackSnapshotFamily':
                label = node.args[0] if node.args else next(k.value for k in node.keywords if k.arg == 'label')
                kinds.add(f'{label.value}-rollback')
            elif name in {'allocate', 'pin'} and node.args and any(k.arg == 'reason' for k in node.keywords):
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    kinds.add(first.value)
                elif isinstance(first, ast.Name) and first.id in local:
                    kinds.add(local[first.id])
                elif isinstance(first, ast.Name) and len(everywhere[first.id]) == 1:
                    kinds.update(everywhere[first.id])
                else:
                    dynamic.add(path.relative_to(_census.SRC).as_posix())
    return kinds, dynamic


def test_registered_work_kinds_match_what_the_source_creates():
    kinds, dynamic = _created_kinds()
    assert dynamic == _KIND_FORWARDERS
    assert sorted(kinds - WORK_KINDS) == [], 'register these kinds in operation_files/work_area.py'
    assert sorted(WORK_KINDS - kinds) == [], 'no source creates these registered kinds any more'
