"""Nothing Daecore starts may open a visible window.

Every process start in the shipped package and the launcher stub either asks
Windows for no window (``no_window_kwargs()`` or ``CREATE_NO_WINDOW``) or is
named in ``CONSOLE_SHARING`` with the reason it deliberately shares the
caller's console. ``DETACHED_PROCESS`` is refused outright: a console program
started detached gets a new visible console of its own, and a windowless
interpreter needs no flag to stay hidden.

The check is lexical. A start that passes its arguments through ``**kwargs``
counts as windowless when its enclosing function names one of the no-window
spellings, because that function decides the flags.
"""
from __future__ import annotations

import ast
from pathlib import Path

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

# Starts that share the caller's console on purpose. Each runs only where a
# console already exists, so no new window can appear.
CONSOLE_SHARING = {
    'src/_daecore_entry.py::main': (
        'hands the command to the selected runtime in the same terminal so '
        'prompts, Ctrl-C and the exit code reach the operator'
    ),
    'src/daecore/cli/update_commands.py::_run': (
        "streams a step's live output to the operator's terminal from inside the console CLI"
    ),
}


def _starts() -> dict[str, list[tuple[ast.Call, str]]]:
    """Every process start, keyed by ``file::qualified function``."""
    found: dict[str, list[tuple[ast.Call, str]]] = {}
    for path in SOURCES:
        source = path.read_text(encoding='utf-8')
        tree = ast.parse(source, filename=str(path))
        relative = path.relative_to(ROOT).as_posix()
        imported = {
            alias.asname or alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module in _STARTERS
            for alias in node.names
            if alias.name in _STARTERS[node.module]
        }

        class Visitor(ast.NodeVisitor):
            def __init__(self) -> None:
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

            def visit_Call(self, node: ast.Call) -> None:
                func = node.func
                starter = (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.attr in _STARTERS.get(func.value.id, ())
                ) or (isinstance(func, ast.Name) and func.id in imported)
                if starter:
                    owner = self.functions[-1] if self.functions else tree
                    key = f"{relative}::{'.'.join(self.scope) or '<module>'}"
                    found.setdefault(key, []).append(
                        (node, ast.get_source_segment(source, owner) or ''),
                    )
                self.generic_visit(node)

        Visitor().visit(tree)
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
        if site not in CONSOLE_SHARING
        for call, owner in calls
        if not _windowless(call, owner)
    )
    assert offenders == []


def test_console_sharing_exceptions_name_real_starts() -> None:
    assert set(CONSOLE_SHARING) <= set(_starts())


def test_no_process_is_started_detached() -> None:
    detached = sorted(
        path.relative_to(ROOT).as_posix()
        for path in SOURCES
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8')))
        if isinstance(node, (ast.Attribute, ast.Name))
        and (getattr(node, 'attr', None) or getattr(node, 'id', None)) == 'DETACHED_PROCESS'
    )
    assert detached == []
