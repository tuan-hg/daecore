"""Module import graph over src/daecore for the loop and route guards.

Edges come from every import statement except those inside ``if TYPE_CHECKING:``
blocks: module level and deferred (inside a function body; decorators and
default values run with the ``def``), absolute and relative.
``from package import name`` names the submodule when ``name`` is one, and a
module outside a package also depends on that package's ``__init__``, which the
import runs first. Every ``daecore`` name an import spells must be a module in
the tree or a name its module binds, so a move that leaves a stale import fails
here instead of quietly becoming an edge to the parent package.

The deliberate string routes add their edges: the recovery adapters registered
in ``operations/recovery.py``, the CLI's lazy handlers, and literal
``import_module`` calls such as the MCP tool loading, each module level or
deferred where its load runs. Every other dynamic import site (a computed or
relative target, a call that passes more than the name, or an importer passed
on uncalled, aliases included) must be registered in ``DYNAMIC_IMPORT_SITES``
with the route it serves, so a new string route cannot hide an edge.

Importers are recognized by name: ``import_module`` or ``__import__`` called
directly, as an attribute, or under any name an import gives it. An importer
reached some other way (through ``getattr``, evaluated code, or the loader
APIs) is outside what a reading of the source can see.

Commands and code strings that another process runs (``-m daecore.cli``, a
``python -c`` probe) are recorded as cross-runtime references, not edges: they
never load their target into the importing process.
"""
from __future__ import annotations

import ast
import textwrap
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from tests.architecture import _census

_DYNAMIC_IMPORT_CALLS = frozenset({'import_module', '__import__'})

# Dynamic import sites whose target is computed at run time, keyed by
# (module, enclosing qualified name), with the route that supplies their
# targets. ``None`` marks a site that only locates the package itself.
DYNAMIC_IMPORT_SITES: dict[tuple[str, str], str | None] = {
    ('daecore.operations.recovery', '_adapter_for'): 'recovery_adapters',
    ('daecore.operations.recovery', 'operation_recovery_config'): 'recovery_adapters',
    ('daecore.operations.recovery', 'recovery_work_releaser'): 'recovery_adapters',
    ('daecore.operations.recovery', 'recovery_work_home'): 'recovery_adapters',
    ('daecore.cli.handlers', 'LazyHandler.__call__'): 'cli_lazy_handlers',
    ('daecore.setup.render', 'source_tree_project_location'): None,
}

_RECOVERY_MODULE = 'daecore.operations.recovery'
_RECOVERY_SPECS = '_ADAPTER_SPECS'
_LAZY_HANDLER_OWNER = 'daecore.cli.handlers'
_LAZY_HANDLER_CLASS = 'LazyHandler'
_LAZY_HANDLER_PACKAGE = 'daecore.cli'


@dataclass(frozen=True)
class ImportGraph:
    """The census: modules, edges with their kinds, and routes."""

    modules: dict[str, Path]
    # source -> target -> kinds: 'module' or 'deferred' for when the load
    # runs, plus 'string' for an edge a string route supplies
    edges: dict[str, dict[str, frozenset[str]]]
    # route name -> (source, target) edges it contributes
    string_routes: dict[str, frozenset[tuple[str, str]]]
    # source -> modules another process imports on its behalf
    cross_runtime: dict[str, frozenset[str]]
    # dynamic import sites found in the tree: (module, qualified name)
    dynamic_sites: frozenset[tuple[str, str]]


def _is_daecore(name: str) -> bool:
    return name == 'daecore' or name.startswith('daecore.')


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == 'TYPE_CHECKING') or (
        isinstance(test, ast.Attribute) and test.attr == 'TYPE_CHECKING'
    )


from_base = _census.absolute_from_module


def _bind_targets(target: ast.expr, names: set[str]) -> None:
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, ast.Tuple | ast.List):
        for element in target.elts:
            _bind_targets(element, names)
    elif isinstance(target, ast.Starred):
        _bind_targets(target.value, names)


# Attributes the import system gives every module.
_MODULE_ATTRIBUTES = frozenset({
    '__builtins__', '__cached__', '__doc__', '__file__', '__loader__', '__name__',
    '__package__', '__path__', '__spec__',
})


@cache
def _module_bindings(path: Path) -> frozenset[str] | None:
    """Names a module binds at run time outside functions and classes.

    ``None`` when any name may resolve: a module ``__getattr__`` or a star
    import. Typing-only blocks bind nothing at run time.
    """
    names: set[str] = set(_MODULE_ATTRIBUTES)

    def walk(statements) -> bool:
        for node in statements:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                if node.name == '__getattr__' and not isinstance(node, ast.ClassDef):
                    return False
                names.add(node.name)
            elif isinstance(node, ast.Import):
                names.update(alias.asname or alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if any(alias.name == '*' for alias in node.names):
                    return False
                names.update(alias.asname or alias.name for alias in node.names)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    _bind_targets(target, names)
            elif isinstance(node, ast.AugAssign) or (
                isinstance(node, ast.AnnAssign) and node.value is not None
            ):
                # A bare annotation (``name: int``) binds nothing at run time.
                _bind_targets(node.target, names)
            elif isinstance(node, ast.If):
                if not ((_is_type_checking(node.test) or walk(node.body)) and walk(node.orelse)):
                    return False
            elif isinstance(node, ast.Try):
                blocks = [node.body, node.orelse, node.finalbody, *(h.body for h in node.handlers)]
                if not all(walk(block) for block in blocks):
                    return False
            elif isinstance(node, ast.For | ast.While | ast.With):
                for item in getattr(node, 'items', ()):
                    if item.optional_vars is not None:
                        _bind_targets(item.optional_vars, names)
                if isinstance(node, ast.For):
                    _bind_targets(node.target, names)
                if not (walk(node.body) and walk(getattr(node, 'orelse', []))):
                    return False
        return True

    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    return frozenset(names) if walk(tree.body) else None


def import_targets(
    path: Path, node: ast.Import | ast.ImportFrom, known,
) -> tuple[list[str], list[str]]:
    """``(modules one import statement loads, daecore names it spells that are no module)``.

    ``known`` maps module names to their files; a ``from`` import of a name
    that is no submodule must be a name the imported module binds.
    """
    if isinstance(node, ast.Import):
        spelled = [alias.name for alias in node.names if _is_daecore(alias.name)]
        return (
            [name for name in spelled if name in known],
            [name for name in spelled if name not in known],
        )
    base = from_base(path, node)
    if base is None or not _is_daecore(base):
        return [], []
    if base not in known:
        return [], [base]
    loaded, stale = [], []
    for alias in node.names:
        submodule = f'{base}.{alias.name}'
        if submodule in known:
            loaded.append(submodule)
            continue
        bound = _module_bindings(known[base])
        if alias.name == '*' or bound is None or alias.name in bound:
            loaded.append(base)
        else:
            stale.append(submodule)
    return loaded, stale


def _enclosing_packages(target: str, source: str, known) -> list[str]:
    """Package ``__init__`` modules an import of *target* runs first.

    A module's own parent packages are already initialized when it runs, so
    only the packages it does not live in count.
    """
    parts = target.split('.')
    found = []
    for length in range(2, len(parts)):
        package = '.'.join(parts[:length])
        if package in known and not (source == package or source.startswith(package + '.')):
            found.append(package)
    return found


def _importer_aliases(tree: ast.Module) -> frozenset[str]:
    """Local names that call a dynamic importer: an importer imported under
    another name counts whichever module it comes from (``importlib``,
    ``builtins`` or the interpreter's own import machinery)."""
    names = set(_DYNAMIC_IMPORT_CALLS)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.update(
                alias.asname for alias in node.names
                if alias.name in _DYNAMIC_IMPORT_CALLS and alias.asname
            )
    return frozenset(names)


class _ImportCollector(ast.NodeVisitor):
    """Import statements with their timing, and dynamic import calls and references."""

    def __init__(self, importers: frozenset[str] = _DYNAMIC_IMPORT_CALLS) -> None:
        self.imports: list[tuple[ast.Import | ast.ImportFrom, bool]] = []
        self.dynamic_calls: list[tuple[ast.Call, str, bool]] = []
        # scopes that pass a dynamic importer on without calling it
        self.importer_references: list[str] = []
        self._importers = importers
        self._scope: list[str] = []
        self._functions = 0

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        # Decorators and default values run when the ``def`` runs. Annotations
        # count with them, which errs strict where their evaluation is
        # postponed. Only the body waits for a call.
        for decorator in node.decorator_list:
            self.visit(decorator)
        self.visit(node.args)
        if node.returns is not None:
            self.visit(node.returns)
        self._scope.append(node.name)
        self._functions += 1
        try:
            for statement in (*node.type_params, *node.body):
                self.visit(statement)
        finally:
            self._functions -= 1
            self._scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope.append(node.name)
        try:
            self.generic_visit(node)
        finally:
            self._scope.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        # Default values run where the lambda is created.
        self.visit(node.args)
        self._functions += 1
        try:
            self.visit(node.body)
        finally:
            self._functions -= 1

    def visit_If(self, node: ast.If) -> None:
        if _is_type_checking(node.test):
            # Typing-only imports never run; the else branch does.
            for statement in node.orelse:
                self.visit(statement)
            return
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        self.imports.append((node, self._functions > 0))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.imports.append((node, self._functions > 0))

    def _is_importer(self, node: ast.expr) -> bool:
        return (isinstance(node, ast.Name) and node.id in self._importers) or (
            isinstance(node, ast.Attribute) and node.attr in _DYNAMIC_IMPORT_CALLS
        )

    def visit_Call(self, node: ast.Call) -> None:
        if not self._is_importer(node.func):
            self.generic_visit(node)
            return
        self.dynamic_calls.append((node, '.'.join(self._scope), self._functions > 0))
        if isinstance(node.func, ast.Attribute):
            self.visit(node.func.value)
        for argument in (*node.args, *node.keywords):
            self.visit(argument)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and self._is_importer(node):
            self.importer_references.append('.'.join(self._scope))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.ctx, ast.Load) and self._is_importer(node):
            self.importer_references.append('.'.join(self._scope))
        self.generic_visit(node)


def _collect(tree: ast.Module) -> _ImportCollector:
    collector = _ImportCollector(_importer_aliases(tree))
    collector.visit(tree)
    return collector


def _string(node: ast.AST) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _docstring_nodes(tree: ast.Module) -> set[int]:
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and _string(body[0].value) is not None:
                found.add(id(body[0].value))
    return found


def _code_text(node: ast.AST) -> str | None:
    """Source text of a string literal or f-string, placeholders made names."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        pieces = []
        for value in node.values:
            text = _string(value)
            pieces.append(text if text is not None else '_placeholder')
        return ''.join(pieces)
    return None


def _cross_runtime_targets(name: str, tree: ast.Module, known) -> tuple[set[str], set[str]]:
    """``(modules another process imports, daecore names there that are no module)``.

    The other process is started with ``-m`` or given a code string;
    ``-m __name__`` is the module starting itself in another interpreter.
    """
    found: set[str] = set()
    missing: set[str] = set()
    docstrings = _docstring_nodes(tree)
    for node in ast.walk(tree):
        sequence = (
            node.elts if isinstance(node, ast.List | ast.Tuple)
            else node.args if isinstance(node, ast.Call)
            else None
        )
        if sequence:
            for first, second in zip(sequence, sequence[1:], strict=False):
                if _string(first) != '-m':
                    continue
                if isinstance(second, ast.Name) and second.id == '__name__':
                    found.add(name)
                    continue
                target = _string(second)
                if target and _is_daecore(target):
                    (found if target in known else missing).add(target)
        if id(node) in docstrings:
            continue
        text = _code_text(node)
        if text is None or 'import' not in text or 'daecore' not in text:
            continue
        try:
            code = ast.parse(textwrap.dedent(text))
        except SyntaxError:
            continue
        for statement in ast.walk(code):
            if isinstance(statement, ast.Import):
                spelled = [alias.name for alias in statement.names if _is_daecore(alias.name)]
            elif (
                isinstance(statement, ast.ImportFrom)
                and not statement.level
                and statement.module
                and _is_daecore(statement.module)
            ):
                spelled = [statement.module]
                found.update(
                    f'{statement.module}.{alias.name}' for alias in statement.names
                    if f'{statement.module}.{alias.name}' in known
                )
            else:
                continue
            for module in spelled:
                (found if module in known else missing).add(module)
    return found, missing


def _module_constants(tree: ast.Module) -> dict[str, ast.AST]:
    constants: dict[str, ast.AST] = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = statement.value
        elif (
            isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
            and statement.value is not None
        ):
            constants[statement.target.id] = statement.value
    return constants


def recovery_adapter_modules(tree: ast.Module) -> list[str]:
    """Adapter modules in the recovery registry; its keys are operation ids."""
    constants = _module_constants(tree)
    specs = constants.get(_RECOVERY_SPECS)
    if not isinstance(specs, ast.Dict):
        raise AssertionError(f'{_RECOVERY_MODULE}.{_RECOVERY_SPECS} is not a dict literal')
    modules = []
    for value in specs.values:
        if isinstance(value, ast.Name):
            value = constants.get(value.id)
        if not (isinstance(value, ast.Tuple) and value.elts and _string(value.elts[0])):
            raise AssertionError(f'unreadable recovery adapter spec in {_RECOVERY_SPECS}')
        modules.append(_string(value.elts[0]))
    return modules


def lazy_handler_modules(path: Path, tree: ast.Module) -> list[str]:
    """``daecore.cli.<module>`` targets of LazyHandler registrations in one file.

    A registration is a call of the class, by an imported name or as an
    attribute, with its module positional or as ``module=``. A registration
    whose module is not a string literal fails: its route could not be read.
    """
    local_names = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and from_base(path, node) == _LAZY_HANDLER_OWNER
        for alias in node.names
        if alias.name == _LAZY_HANDLER_CLASS
    }
    targets = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if not (
            (isinstance(function, ast.Name) and function.id in local_names)
            or (isinstance(function, ast.Attribute) and function.attr == _LAZY_HANDLER_CLASS)
        ):
            continue
        module = node.args[0] if node.args else next(
            (keyword.value for keyword in node.keywords if keyword.arg == 'module'), None,
        )
        text = _string(module) if module is not None else None
        if text is None:
            raise AssertionError(
                f'{path}:{node.lineno}: a LazyHandler registration must name its module '
                'as a string literal'
            )
        targets.append(f'{_LAZY_HANDLER_PACKAGE}.{text}')
    return targets


def _file_routes(
    name: str, path: Path, tree: ast.Module, collector: _ImportCollector,
) -> tuple[list[tuple[str, str, bool]], set[tuple[str, str]]]:
    """``([(route, target, deferred)], dynamic sites)`` one module contributes.

    Registry routes load their targets at call time; a literal import is
    deferred only when it sits inside a function. A relative or computed
    target, a call that passes more than the name, and an importer passed on
    uncalled, make a dynamic site.
    """
    routes: list[tuple[str, str, bool]] = []
    sites: set[tuple[str, str]] = {(name, scope) for scope in collector.importer_references}
    for call, scope, deferred in collector.dynamic_calls:
        # Another argument can change what loads: ``__import__``'s fromlist
        # loads submodules, and its level makes the name relative.
        literal = _string(call.args[0]) if len(call.args) == 1 and not call.keywords else None
        if literal is not None and not literal.startswith('.'):
            if _is_daecore(literal):
                routes.append(('literal_imports', literal, deferred))
            continue
        sites.add((name, scope))
    if name == _RECOVERY_MODULE:
        routes.extend(
            ('recovery_adapters', target, True) for target in recovery_adapter_modules(tree)
        )
    routes.extend(
        ('cli_lazy_handlers', target, True) for target in lazy_handler_modules(path, tree)
    )
    return routes, sites


def string_route_edges() -> list[tuple[str, Path, str, bool]]:
    """``(route, source file, target module, deferred)`` for every string route.

    The layering guard reads these for the routes that start in a root leaf.
    """
    found = []
    for path in _census.source_python_files():
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        routes, _sites = _file_routes(_census._module_name_for(path), path, tree, _collect(tree))
        found.extend((route, path, target, deferred) for route, target, deferred in routes)
    return found


def build_import_graph() -> ImportGraph:
    modules = {_census._module_name_for(path): path for path in _census.source_python_files()}
    edges: dict[str, dict[str, set[str]]] = {name: {} for name in modules}
    routes: dict[str, set[tuple[str, str]]] = {
        'recovery_adapters': set(), 'cli_lazy_handlers': set(), 'literal_imports': set(),
    }
    cross_runtime: dict[str, frozenset[str]] = {}
    dynamic_sites: set[tuple[str, str]] = set()
    missing: list[str] = []

    def add(source: str, target: str, *kinds: str) -> None:
        for module in (*_enclosing_packages(target, source, modules), target):
            if module != source:
                edges[source].setdefault(module, set()).update(kinds)

    for name, path in modules.items():
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        collector = _collect(tree)
        for node, deferred in collector.imports:
            loaded, stale = import_targets(path, node, modules)
            missing.extend(f'import at {name}:{node.lineno}: {spelled}' for spelled in stale)
            for target in loaded:
                add(name, target, 'deferred' if deferred else 'module')
        file_routes, sites = _file_routes(name, path, tree, collector)
        dynamic_sites |= sites
        for route, target, deferred in file_routes:
            if target not in modules:
                missing.append(f'{route}: {name} -> {target}')
                continue
            routes[route].add((name, target))
            add(name, target, 'string', 'deferred' if deferred else 'module')
        references, stale_references = _cross_runtime_targets(name, tree, modules)
        missing.extend(f'process target in {name}: {spelled}' for spelled in sorted(stale_references))
        if references:
            cross_runtime[name] = frozenset(references)

    if missing:
        raise AssertionError(
            'imports and strings name modules that do not exist (a move left a stale '
            'import or string):\n' + '\n'.join(sorted(missing))
        )
    return ImportGraph(
        modules=modules,
        edges={source: {target: frozenset(kinds) for target, kinds in targets.items()}
               for source, targets in edges.items()},
        string_routes={route: frozenset(pairs) for route, pairs in routes.items()},
        cross_runtime=cross_runtime,
        dynamic_sites=frozenset(dynamic_sites),
    )


import_graph = cache(build_import_graph)


def package_of(module: str) -> str:
    """Top-level package of a module; root modules and ``daecore`` itself are ``(root)``."""
    parts = module.split('.')
    if len(parts) < 2:
        return '(root)'
    return parts[1] if (_census.SRC / parts[1]).is_dir() else '(root)'


def loop_components_by_package(graph: ImportGraph | None = None) -> dict[str, list[list[str]]]:
    """``{package: [[modules in one strongly connected component]]}``.

    Each top-level package is its own subgraph: edges between its modules,
    the package's own ``__init__`` included, with deferred and string edges.
    Loops that cross packages belong to the package-level guards.
    """
    graph = graph or import_graph()
    packages: dict[str, set[str]] = {}
    for module in graph.modules:
        packages.setdefault(package_of(module), set()).add(module)
    members: dict[str, list[list[str]]] = {}
    for package, modules in sorted(packages.items()):
        subgraph = {
            module: {target for target in graph.edges[module] if target in modules}
            for module in modules
        }
        looped = sorted(sorted(component) for component in _census.strongly_connected_components(subgraph))
        if looped:
            members[package] = looped
    return members


def _layering_unit(module: str) -> str:
    """A module's top-level package or root module, the layering table's unit."""
    parts = module.split('.')
    return parts[1] if len(parts) > 1 else '(root)'


def unit_of_file(relative: str) -> str:
    """The layering unit of a source file named relative to the package root."""
    parts = Path(relative).parts
    if len(parts) > 1:
        return parts[0]
    return '(root)' if parts[0] == '__init__.py' else Path(parts[0]).stem


def deferred_package_loop_files(graph: ImportGraph | None = None) -> dict[str, list[str]]:
    """``{"a->b": [files]}``: package pairs joined only by deferred imports that close a package loop.

    The package graph has one node per top-level package or root module and
    an edge wherever a module of one imports a module of the other, at any
    time. A pair counts when no import behind it runs at module level and its
    two ends share a loop of that graph: the lazy import closes a loop that
    the module-level guards never see. Each pair lists the source files that
    carry it, relative to the package root.
    """
    graph = graph or import_graph()
    kinds_of: dict[tuple[str, str], set[str]] = {}
    carriers: dict[tuple[str, str], set[str]] = {}
    for source, targets in graph.edges.items():
        for target, kinds in targets.items():
            ends = (_layering_unit(source), _layering_unit(target))
            if ends[0] != ends[1]:
                kinds_of.setdefault(ends, set()).update(kinds)
                carriers.setdefault(ends, set()).add(graph.modules[source].relative_to(_census.SRC).as_posix())
    successors: dict[str, set[str]] = {}
    for start, end in kinds_of:
        successors.setdefault(start, set()).add(end)
        successors.setdefault(end, set())
    loop_of = {
        unit: index
        for index, component in enumerate(_census.strongly_connected_components(successors))
        for unit in component
    }
    return {
        f'{start}->{end}': sorted(carriers[(start, end)])
        for (start, end), kinds in sorted(kinds_of.items())
        if 'module' not in kinds and start in loop_of and loop_of[start] == loop_of.get(end)
    }


def deferred_package_loop_pairs(graph: ImportGraph | None = None) -> list[str]:
    """The ``"a->b"`` pairs :func:`deferred_package_loop_files` records, without their files."""
    return sorted(deferred_package_loop_files(graph))


def module_level_loops_across_packages(graph: ImportGraph | None = None) -> list[list[str]]:
    """Loops of module-level edges whose modules sit in more than one top-level package."""
    graph = graph or import_graph()
    subgraph = {
        module: {target for target, kinds in targets.items() if 'module' in kinds}
        for module, targets in graph.edges.items()
    }
    return sorted(
        sorted(component)
        for component in _census.strongly_connected_components(subgraph)
        if len({package_of(module) for module in component}) > 1
    )
