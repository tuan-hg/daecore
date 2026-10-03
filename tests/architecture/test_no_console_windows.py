"""Nothing Daecore starts may open a visible window.

Every process start in the shipped package and the launcher stub names its
Windows no-window policy (``no_window_kwargs()`` or ``CREATE_NO_WINDOW``).
Interactive starts may share a console only after checking one exists; the
conditional policy is exercised by the console handoff tests, with no blanket
exemptions here. ``DETACHED_PROCESS`` is refused outright: a console program
started detached gets a new visible console of its own, and a windowless
interpreter needs no flag to stay hidden.

The check is lexical. A start that passes its arguments through ``**kwargs``
counts as windowless when its enclosing function names one of the no-window
spellings, because that function decides the flags.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCES = (ROOT / 'src' / '_daecore_entry.py', *sorted((ROOT / 'src' / 'daecore').rglob('*.py')))

_STARTERS = {
    'subprocess': {'Popen', 'run', 'call', 'check_call', 'check_output'},
    'os': {
        'system', 'popen', 'startfile', 'execv', 'execve', 'execvp', 'execvpe',
        'spawnl', 'spawnle', 'spawnlp', 'spawnv', 'spawnve', 'spawnvp', 'posix_spawn',
    },
    'asyncio': {'create_subprocess_exec', 'create_subprocess_shell'},
}
_NO_WINDOW = ('no_window_kwargs', 'CREATE_NO_WINDOW')

def _starts(
    sources: tuple[Path, ...] = SOURCES, *, root: Path = ROOT,
) -> dict[str, list[tuple[ast.Call, str]]]:
    """Every Windows-reachable start, keyed by ``file::qualified function``."""
    found: dict[str, list[tuple[ast.Call, str]]] = {}
    for path in sources:
        source = path.read_text(encoding='utf-8')
        tree = ast.parse(source, filename=str(path))
        relative = path.relative_to(root).as_posix()
        imported = {
            alias.asname or alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module in _STARTERS
            for alias in node.names
            if alias.name in _STARTERS[node.module]
        }

        class Visitor(ast.NodeVisitor):
            def __init__(self, source, tree, relative, imported) -> None:
                self.source = source
                self.tree = tree
                self.relative = relative
                self.imported = imported
                self.scope: list[str] = []
                self.functions: list[ast.AST] = []

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                self.scope.append(node.name)
                self.generic_visit(node)
                self.scope.pop()

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self.scope.append(node.name)
                self.functions.append(node)
                self.generic_visit(node)
                self.functions.pop()
                self.scope.pop()

            visit_AsyncFunctionDef = visit_FunctionDef

            def visit_If(self, node: ast.If) -> None:
                test = node.test
                if (
                    isinstance(test, ast.Compare)
                    and ast.unparse(test.left) == 'os.name'
                    and len(test.ops) == 1
                    and isinstance(test.ops[0], ast.Eq | ast.NotEq)
                    and isinstance(test.comparators[0], ast.Constant)
                    and test.comparators[0].value == 'nt'
                ):
                    # Only a proven platform branch is excluded. Unknown guards
                    # and every reachable Windows start remain subject to policy.
                    self.visit(test)
                    branch = node.body if isinstance(test.ops[0], ast.Eq) else node.orelse
                    for statement in branch:
                        self.visit(statement)
                else:
                    self.generic_visit(node)

            def visit_Call(self, node: ast.Call) -> None:
                func = node.func
                starter = (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.attr in _STARTERS.get(func.value.id, ())
                ) or (isinstance(func, ast.Name) and func.id in self.imported)
                if starter:
                    owner = self.functions[-1] if self.functions else self.tree
                    key = f"{self.relative}::{'.'.join(self.scope) or '<module>'}"
                    found.setdefault(key, []).append(
                        (node, ast.get_source_segment(self.source, owner) or ''),
                    )
                self.generic_visit(node)

        Visitor(source, tree, relative, imported).visit(tree)
    return found


def _windowless(call: ast.Call, owner_source: str) -> bool:
    for keyword in call.keywords:
        text = ast.unparse(keyword.value)
        if keyword.arg == 'creationflags' and 'CREATE_NO_WINDOW' in text:
            return True
        if keyword.arg is None and (
            any(name in text for name in _NO_WINDOW)
            or any(name in owner_source for name in _NO_WINDOW)
        ):
            return True
    return False


def test_every_process_start_opens_no_window() -> None:
    offenders = sorted(
        site
        for site, calls in _starts().items()
        for call, owner in calls
        if not _windowless(call, owner)
    )
    assert offenders == []


def test_a_bare_console_start_has_no_implicit_exemption() -> None:
    source = 'subprocess.run(argv, env=env)'
    assert not _windowless(ast.parse(source).body[0].value, source)


@pytest.mark.parametrize(('source', 'expected'), [
    (
        "if os.name == 'nt':\n    subprocess.run(argv)\nelse:\n    os.execve(*args)",
        ['subprocess.run'],
    ),
    (
        "if os.name != 'nt':\n    os.execve(*args)\nelse:\n    subprocess.run(argv)",
        ['subprocess.run'],
    ),
    (
        'if unknown_guard:\n    subprocess.run(argv)\nelse:\n    os.execve(*args)',
        ['subprocess.run', 'os.execve'],
    ),
    ('subprocess.run(argv)\nos.execve(*args)', ['subprocess.run', 'os.execve']),
])
def test_only_proven_non_windows_branches_are_excluded(tmp_path, source, expected):
    path = tmp_path / 'platform_branches.py'
    path.write_text(source, encoding='utf-8')
    calls = [call for values in _starts((path,), root=tmp_path).values() for call, _ in values]
    assert [ast.unparse(call.func) for call in calls] == expected
    assert all(not _windowless(call, source) for call in calls)


def test_no_process_is_started_detached() -> None:
    detached = sorted(
        path.relative_to(ROOT).as_posix()
        for path in SOURCES
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8')))
        if isinstance(node, ast.Attribute | ast.Name)
        and (getattr(node, 'attr', None) or getattr(node, 'id', None)) == 'DETACHED_PROCESS'
    )
    assert detached == []
