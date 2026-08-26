"""Static census helpers for the architecture guards.

Every scan runs against the working tree when the calling test executes — the
guarded surfaces are live properties of the tree, not frozen lists, so the
guards stay current as eval and tests evolve. ``eval/private`` is the
domain-owned evidence store; retrieval still owns the legacy ``eval/results``
output root. Both are excluded everywhere.
"""
from __future__ import annotations

import ast
import re
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / 'src' / 'daecore'

_EVAL_ROOTS = (REPO / 'eval', REPO / 'tests' / 'eval')
# private/results/worktrees: ignored evidence stores. _archive/experiments:
# sealed historical experiment code that binds pre-refactor module paths
# (e.g. daecore.lora_embedder from before the inference/ package) — history,
# not live surface; re-include a directory only if the operator still runs it.
_EXCLUDED_PARTS = frozenset({
    'private', 'results', 'worktrees', '_archive', 'experiments', '__pycache__',
})


def static_string_call_arguments(
    path: Path,
    function_names: frozenset[str],
) -> set[str]:
    """Resolve literal or module-constant first arguments for named calls."""
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    constants: dict[str, str] = {}
    for statement in tree.body:
        targets = (
            statement.targets
            if isinstance(statement, ast.Assign)
            else (statement.target,)
            if isinstance(statement, ast.AnnAssign)
            else ()
        )
        value = getattr(statement, 'value', None)
        if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
            continue
        constants.update(
            (target.id, value.value) for target in targets if isinstance(target, ast.Name)
        )

    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        name = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else node.func.attr
            if isinstance(node.func, ast.Attribute)
            else None
        )
        if name not in function_names:
            continue
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            found.add(first.value)
        elif isinstance(first, ast.Name) and first.id in constants:
            found.add(constants[first.id])
    return found


def eval_python_files() -> list[Path]:
    files = []
    for root in _EVAL_ROOTS:
        if not root.exists():
            continue
        for path in root.rglob('*.py'):
            rel = path.relative_to(REPO)
            if _EXCLUDED_PARTS.intersection(rel.parts):
                continue
            files.append(path)
    return sorted(files)


# ---------------------------------------------------------------------------
# Name-level import bindings (real AST nodes + code-string payloads)
# ---------------------------------------------------------------------------

def harvest_daecore_bindings() -> tuple[set[tuple[str, str | None]], list[str]]:
    """Every (module, name) that public eval code binds from daecore.

    ``name`` is None for plain and star module imports. Sources: import nodes
    at any nesting depth (function-level imports included), plus import
    statements inside string literals — code payloads later executed via
    ``python -c`` are invisible to plain AST import harvesting.
    """
    pairs: set[tuple[str, str | None]] = set()
    unparseable: list[str] = []
    for path in eval_python_files():
        text = path.read_text(encoding='utf-8', errors='replace')
        try:
            tree = ast.parse(text)
        except SyntaxError:
            unparseable.append(path.relative_to(REPO).as_posix())
            continue
        _collect_imports(tree, pairs)
        for literal in _code_string_literals(tree):
            try:
                sub = ast.parse(textwrap.dedent(literal))
            except SyntaxError:
                continue  # prose that merely mentions imports
            _collect_imports(sub, pairs)
    return pairs, unparseable


def _collect_imports(tree: ast.AST, pairs: set[tuple[str, str | None]]) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                continue
            if node.module == 'daecore' or node.module.startswith('daecore.'):
                for alias in node.names:
                    name = None if alias.name == '*' else alias.name
                    pairs.add((node.module, name))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == 'daecore' or alias.name.startswith('daecore.'):
                    pairs.add((alias.name, None))


def _code_string_literals(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
            if 'import' in text and 'daecore' in text:
                yield text


# ---------------------------------------------------------------------------
# Source-identity provenance contracts (hash pins, __file__ checks)
# ---------------------------------------------------------------------------

_SRC_PATH_LITERAL = re.compile(r'src[/\\]+daecore[/\\][\w./\\-]+?\.py')


def harvest_provenance_path_literals() -> set[str]:
    """Full ``src/daecore/...py`` path literals in public eval code.

    These are source-identity contracts (implementation hash pins), not
    imports. Composed references (path built from parts) cannot be derived
    mechanically and live in the guard's manual register section.
    """
    found: set[str] = set()
    for path in eval_python_files():
        text = path.read_text(encoding='utf-8', errors='replace')
        for match in _SRC_PATH_LITERAL.finditer(text):
            found.add(match.group(0).replace('\\', '/'))
    return found


# ---------------------------------------------------------------------------
# Module-level import graph over src/daecore (runtime edges only)
# ---------------------------------------------------------------------------

def _module_name_for(path: Path) -> str:
    rel = path.relative_to(SRC.parent).with_suffix('')
    parts = list(rel.parts)
    if parts[-1] == '__init__':
        parts.pop()
    return '.'.join(parts)


def _iter_module_level_stmts(body):
    for stmt in body:
        if isinstance(stmt, ast.If):
            test = ast.dump(stmt.test)
            if 'TYPE_CHECKING' in test:
                continue  # typing-only edges are not runtime edges
            yield from _iter_module_level_stmts(stmt.body)
            yield from _iter_module_level_stmts(stmt.orelse)
        elif isinstance(stmt, ast.Try):
            yield from _iter_module_level_stmts(stmt.body)
            for handler in stmt.handlers:
                yield from _iter_module_level_stmts(handler.body)
            yield from _iter_module_level_stmts(stmt.orelse)
            yield from _iter_module_level_stmts(stmt.finalbody)
        else:
            yield stmt


def module_level_import_graph() -> dict[str, set[str]]:
    modules: dict[str, Path] = {}
    for path in SRC.rglob('*.py'):
        if '__pycache__' in path.parts:
            continue
        modules[_module_name_for(path)] = path

    known = set(modules)

    def _resolve(target: str) -> str | None:
        candidate = target
        while candidate:
            if candidate in known:
                return candidate
            candidate = candidate.rpartition('.')[0]
        return None

    graph: dict[str, set[str]] = {name: set() for name in known}
    for name, path in modules.items():
        tree = ast.parse(path.read_text(encoding='utf-8', errors='replace'))
        for stmt in _iter_module_level_stmts(tree.body):
            targets: list[str] = []
            if isinstance(stmt, ast.ImportFrom) and not stmt.level and stmt.module:
                if stmt.module == 'daecore' or stmt.module.startswith('daecore.'):
                    targets.append(stmt.module)
            elif isinstance(stmt, ast.Import):
                targets.extend(
                    alias.name for alias in stmt.names
                    if alias.name == 'daecore' or alias.name.startswith('daecore.')
                )
            for target in targets:
                resolved = _resolve(target)
                if resolved and resolved != name:
                    graph[name].add(resolved)
    return graph


def strongly_connected_components(graph: dict[str, set[str]]) -> list[frozenset[str]]:
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    counter = [0]
    components: list[frozenset[str]] = []

    def _connect(root: str) -> None:
        work = [(root, iter(sorted(graph.get(root, ()))))]
        index[root] = lowlink[root] = counter[0]
        counter[0] += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, children = work[-1]
            advanced = False
            for child in children:
                if child not in index:
                    index[child] = lowlink[child] = counter[0]
                    counter[0] += 1
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(sorted(graph.get(child, ())))))
                    advanced = True
                    break
                if child in on_stack:
                    lowlink[node] = min(lowlink[node], index[child])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index[node]:
                component = set()
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.add(member)
                    if member == node:
                        break
                if len(component) > 1:
                    components.append(frozenset(component))

    for node in sorted(graph):
        if node not in index:
            _connect(node)
    return components


# ---------------------------------------------------------------------------
# Test-portfolio hygiene scans
# ---------------------------------------------------------------------------

def test_files() -> list[Path]:
    return sorted(
        p for p in (REPO / 'tests').rglob('test_*.py')
        if '__pycache__' not in p.parts
    )


def physical_line_counts() -> dict[str, int]:
    return {
        p.relative_to(REPO).as_posix():
            len(p.read_text(encoding='utf-8', errors='replace').splitlines())
        for p in test_files()
    }


def duplicate_test_names_by_scope() -> list[str]:
    """Same-scope duplicate ``def test_*`` — the earlier definition never runs."""
    problems: list[str] = []
    for path in test_files():
        tree = ast.parse(path.read_text(encoding='utf-8', errors='replace'))
        scopes: list[tuple[str, list[ast.stmt]]] = [('<module>', tree.body)]
        scopes.extend(
            (node.name, node.body)
            for node in tree.body if isinstance(node, ast.ClassDef)
        )
        for scope_name, body in scopes:
            seen: dict[str, int] = {}
            for stmt in body:
                if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
                    if not stmt.name.startswith('test_'):
                        continue
                    if stmt.name in seen:
                        problems.append(
                            f'{path.relative_to(REPO).as_posix()}::{scope_name}.'
                            f'{stmt.name} (lines {seen[stmt.name]} and {stmt.lineno})'
                        )
                    seen[stmt.name] = stmt.lineno
    return problems


def test_body_fingerprint(
    statement: ast.FunctionDef | ast.AsyncFunctionDef,
) -> str:
    """Fingerprint one test without erasing sync-vs-async semantics."""
    executable = list(statement.body)
    if (
        executable
        and isinstance(executable[0], ast.Expr)
        and isinstance(executable[0].value, ast.Constant)
        and isinstance(executable[0].value.value, str)
    ):
        executable.pop(0)
    normalized = type(statement)(
        name='test',
        args=statement.args,
        body=executable,
        decorator_list=statement.decorator_list,
        returns=statement.returns,
        type_comment=statement.type_comment,
        type_params=getattr(statement, 'type_params', []),
    )
    return ast.dump(normalized, include_attributes=False)


def duplicate_test_bodies() -> list[tuple[str, ...]]:
    """Tests with the same decorators, signature, and executable body.

    Function names, locations, and docstrings are deliberately excluded. A
    second label or explanation does not make an identical proof exercise a
    different behavior.
    """
    fingerprints: dict[str, list[str]] = {}
    for path in test_files():
        tree = ast.parse(path.read_text(encoding='utf-8', errors='replace'))
        scopes: list[tuple[str, list[ast.stmt]]] = [('', tree.body)]
        scopes.extend(
            (node.name, node.body)
            for node in tree.body if isinstance(node, ast.ClassDef)
        )
        for scope_name, body in scopes:
            for statement in body:
                if not isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
                    continue
                if not statement.name.startswith('test_'):
                    continue
                fingerprint = test_body_fingerprint(statement)
                scope = f'{scope_name}::' if scope_name else ''
                node_id = (
                    f'{path.relative_to(REPO).as_posix()}::{scope}'
                    f'{statement.name}'
                )
                fingerprints.setdefault(fingerprint, []).append(node_id)
    return sorted(
        tuple(sorted(node_ids))
        for node_ids in fingerprints.values()
        if len(node_ids) > 1
    )


def test_surface_directories() -> list[Path]:
    """Immediate test directories that contain repository-relevant files."""
    surfaces: list[Path] = []
    for directory in sorted(path for path in (REPO / 'tests').iterdir() if path.is_dir()):
        meaningful_files = [
            path
            for path in directory.rglob('*')
            if path.is_file() and '__pycache__' not in path.parts
        ]
        if meaningful_files:
            surfaces.append(directory)
    return surfaces


def empty_test_packages() -> list[str]:
    """Package directories containing no behavior or fixture data beyond markers."""
    empty: list[str] = []
    for marker in sorted((REPO / 'tests').rglob('__init__.py')):
        directory = marker.parent
        meaningful_files = [
            path
            for path in directory.rglob('*')
            if path.is_file()
            and path.name != '__init__.py'
            and '__pycache__' not in path.parts
        ]
        if not meaningful_files:
            empty.append(directory.relative_to(REPO).as_posix())
    return empty


def string_constant_locations(root: Path, fragment: str) -> list[str]:
    """Return one source location for every string constant containing fragment."""
    locations: list[str] = []
    for path in sorted(root.rglob('*.py')):
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and fragment in node.value
            ):
                locations.append(path.relative_to(REPO).as_posix())
    return locations
