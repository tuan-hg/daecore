"""Static census helpers for the architecture guards.

Every scan runs against the working tree when the calling test executes — the
guarded surfaces are live properties of the tree, not frozen lists, so the
guards stay current as eval and tests evolve. ``eval/private`` is the
domain-owned evidence store and is excluded everywhere; the legacy
``eval/results`` output root was migrated into it on 2026-09-04.
"""
from __future__ import annotations

import ast
import re
import textwrap
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / 'src' / 'daecore'

_EVAL_ROOTS = (REPO / 'eval', REPO / 'tests' / 'eval')
# private/worktrees: ignored evidence stores. The sealed historical experiment
# code that binds pre-refactor module paths (e.g. daecore.lora_embedder from
# before the inference/ package) now lives under private/ as well, so one
# exclusion covers it.
_EXCLUDED_PARTS = frozenset({'private', 'worktrees', '__pycache__'})
# Generated from authored sources (scripts/relay_bundle.py); the census reads those sources, and
# the checks that must see the generated relay itself name it explicitly.
GENERATED_SOURCES = frozenset({'src/daecore/relay.py'})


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


def source_python_files() -> list[Path]:
    """Live package Python files under the shared census exclusions."""
    return sorted(
        path
        for path in SRC.rglob('*.py')
        if not _EXCLUDED_PARTS.intersection(path.relative_to(REPO).parts)
        and path.relative_to(REPO).as_posix() not in GENERATED_SOURCES
    )


def literal_environment_keys_in_file(path: Path) -> set[str]:
    """Literal ``DAECORE_*`` keys read or written through environment APIs."""
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    constants: dict[str, str] = {}
    for statement in _iter_module_level_stmts(tree.body):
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
            (target.id, value.value)
            for target in targets
            if isinstance(target, ast.Name)
        )

    def resolve(node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return constants.get(node.id)
        return None

    def is_os_environ(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == 'os'
            and node.attr == 'environ'
        )

    def is_environment_mapping(node: ast.AST) -> bool:
        if is_os_environ(node):
            return True
        if not isinstance(node, ast.Name):
            return False
        lowered = node.id.lower()
        return (
            lowered == 'env'
            or lowered.startswith('env_')
            or lowered.endswith('_env')
            or 'environ' in lowered
        )

    names: set[str] = set()

    def add(node: ast.AST) -> None:
        value = resolve(node)
        if value is not None and value.startswith('DAECORE_'):
            names.add(value)

    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and is_environment_mapping(node.value):
            add(node.slice)
            continue
        if isinstance(node, ast.Call) and node.args:
            function = node.func
            if (
                isinstance(function, ast.Attribute)
                and isinstance(function.value, ast.Name)
                and function.value.id == 'os'
                and function.attr == 'getenv'
            ):
                add(node.args[0])
                continue
            if (
                isinstance(function, ast.Attribute)
                and function.attr in {'get', 'pop', 'setdefault'}
                and (
                    is_environment_mapping(function.value)
                    or (
                        isinstance(function.value, ast.Name)
                        and function.value.id == 'envconf'
                    )
                )
            ):
                add(node.args[0])
                continue
        if isinstance(node, ast.Compare):
            operands = (node.left, *node.comparators)
            for index, operation in enumerate(node.ops):
                if not isinstance(operation, ast.In | ast.NotIn):
                    continue
                left, right = operands[index:index + 2]
                if is_environment_mapping(right):
                    add(left)
                if is_environment_mapping(left):
                    add(right)
    return names


def eval_python_files() -> list[Path]:
    files = []
    for root in _EVAL_ROOTS:
        if not root.exists():
            continue
        for directory, subdirs, names in root.walk():
            # Evidence and build caches can contain millions of files. They
            # are outside this census, so exclude them before descending.
            subdirs[:] = [name for name in subdirs if name not in _EXCLUDED_PARTS]
            files.extend(directory / name for name in names if Path(name).match('*.py'))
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
# Module names, module-level statements, and graph components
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


# ---------------------------------------------------------------------------
# Version-contract inventory
# ---------------------------------------------------------------------------

_VERSION_NAME = re.compile(
    r'(?:SCHEMA|VERSION|PROTOCOL|CONTRACT|REVISION)',
    re.IGNORECASE,
)
_VERSION_FIELD_NAMES = frozenset({
    'schema', 'schema_version', 'protocol', 'protocol_version', 'revision',
    'version', 'v',
})
_IDENTITY_VERSION = re.compile(
    r'^(?:daecore\.)?[A-Za-z0-9_-]+'
    # A hyphen is already a segment character, so only a dot separates
    # segments: one split per name keeps matching linear.
    r'(?:\.[A-Za-z0-9_-]+)*\.v\d+(?:[.:_-].*)?$'
)


@dataclass(frozen=True, slots=True)
class VersionContractCensus:
    named: tuple[tuple[str, object], ...]
    literal_counts: tuple[tuple[str, int], ...]
    identities: tuple[tuple[str, tuple[str, ...]], ...]


def _is_version_field_name(value: object) -> bool:
    if not isinstance(value, str):
        return False
    lowered = value.lower()
    return lowered in _VERSION_FIELD_NAMES or lowered.endswith((
        '_schema', '_schema_version', '_protocol', '_protocol_version',
        '_revision', '_version',
    ))


def _literal(node: ast.AST) -> int | str | None:
    if isinstance(node, ast.Constant) and type(node.value) in (int, str):
        return node.value
    return None


def _field(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name) and _is_version_field_name(node.id):
        return node.id
    if isinstance(node, ast.Attribute) and _is_version_field_name(node.attr):
        return node.attr
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and _is_version_field_name(node.slice.value)
    ):
        return str(node.slice.value)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'get'
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and _is_version_field_name(node.args[0].value)
    ):
        return str(node.args[0].value)
    return None


def _version_candidates_for_tree(tree: ast.Module) -> dict[str, object]:
    found: dict[str, object] = {}
    for statement in _iter_module_level_stmts(tree.body):
        targets = (
            statement.targets
            if isinstance(statement, ast.Assign)
            else (statement.target,)
            if isinstance(statement, ast.AnnAssign)
            else ()
        )
        for target in targets:
            if not isinstance(target, ast.Name) or not _VERSION_NAME.search(target.id):
                continue
            value = getattr(statement, 'value', None)
            try:
                resolved = ast.literal_eval(value)
            except (TypeError, ValueError):
                resolved = None
            found[target.id] = resolved
    return found


def version_candidates_in_file(path: Path) -> dict[str, object]:
    """Version-shaped authorities in one module, including guarded imports."""
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    return _version_candidates_for_tree(tree)


def _literal_counts_for_tree(
    tree: ast.Module,
    rel: str,
    module_level: set[ast.stmt],
) -> Counter[str]:
    found: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if not (
                    isinstance(key, ast.Constant)
                    and isinstance(key.value, str)
                    and _is_version_field_name(key.value)
                ):
                    continue
                resolved = _literal(value)
                if resolved is None or (
                    isinstance(resolved, str)
                    and _IDENTITY_VERSION.fullmatch(resolved)
                ):
                    continue
                found[f'{rel}:writer:{key.value}={resolved!r}'] += 1
        elif isinstance(node, ast.Call):
            for keyword in node.keywords:
                resolved = _literal(keyword.value)
                if (
                    _is_version_field_name(keyword.arg)
                    and resolved is not None
                    and not (
                        isinstance(resolved, str)
                        and _IDENTITY_VERSION.fullmatch(resolved)
                    )
                ):
                    found[f'{rel}:constructor:{keyword.arg}={resolved!r}'] += 1
        elif isinstance(node, ast.Compare) and (
            len(node.ops) == 1 and len(node.comparators) == 1
        ):
            left, right = node.left, node.comparators[0]
            for field, resolved in (
                (_field(left), _literal(right)),
                (_field(right), _literal(left)),
            ):
                if field is not None and resolved is not None:
                    found[f'{rel}:reader:{field}={resolved!r}'] += 1
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            if node in module_level:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            resolved = _literal(node.value)
            if resolved is None:
                continue
            for target in targets:
                field = _field(target)
                if field is not None:
                    found[f'{rel}:default:{field}={resolved!r}'] += 1
    return found


def version_literal_counts_in_file(path: Path) -> dict[str, int]:
    """Stable literal fingerprints for one module, retaining multiplicity."""
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    module_level = set(_iter_module_level_stmts(tree.body))
    return dict(_literal_counts_for_tree(tree, path.name, module_level))


@cache
def _version_contract_census() -> VersionContractCensus:
    named: dict[str, object] = {}
    literal_counts: Counter[str] = Counter()
    identities: dict[str, set[str]] = {}
    for path in source_python_files():
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        rel = path.relative_to(REPO).as_posix()
        module_level = set(_iter_module_level_stmts(tree.body))
        for name, value in _version_candidates_for_tree(tree).items():
            named[f'{rel}:{name}'] = value
        literal_counts.update(_literal_counts_for_tree(tree, rel, module_level))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and _IDENTITY_VERSION.fullmatch(node.value)
            ):
                identities.setdefault(node.value, set()).add(rel)
    return VersionContractCensus(
        named=tuple(sorted(named.items())),
        literal_counts=tuple(sorted(literal_counts.items())),
        identities=tuple(
            (token, tuple(sorted(paths)))
            for token, paths in sorted(identities.items())
        ),
    )


def top_level_version_candidates() -> dict[str, object]:
    """Named version-contract authorities across the current source tree."""
    return dict(_version_contract_census().named)


def version_literal_counts() -> dict[str, int]:
    """Module-stable version literals with multiplicity preserved."""
    return dict(_version_contract_census().literal_counts)


def version_identity_literals() -> dict[str, tuple[str, ...]]:
    """Every version-shaped semantic identity and its owning modules."""
    return dict(_version_contract_census().identities)


# ---------------------------------------------------------------------------
# Package-level import edges, module-level and function-local
# ---------------------------------------------------------------------------

# Root modules that import no package: at module level only the leaves the
# layering guard lets other leaves import, and at call time only leaves. They
# are neither sources nor targets of layering edges. The layering guard binds
# this same set.
ROOT_LEAVES = frozenset({
    '_durable_file', '_error_mode', '_exclusive_lock', '_version', 'artifact_observation',
    'chunk_identity', 'classifier_facets', 'classifier_inputs', 'cpu_capacity', 'daemon_lock', 'document_formats',
    'digests', 'disk_capacity', 'documents', 'envconf', 'evidence_identity', 'exception_text', 'exit_codes', 'file_hash', 'file_probe', 'file_read',
    'filesystem_walk', 'input_budget', 'source_capture',
    'health_readiness', 'held_lock', 'ignore_policy', 'json_records', 'lifecycle_gate', 'live_output', 'local_zone',
    'model_ids', 'named_references', 'name_presence', 'name_coverage', 'runtime_contracts',
    'path_lock', 'paths', 'private_files', 'read_posture', 'relay_support', 'runtime_use', 'schema_versions', 'source_identity', 'sqlite_identity', 'sqlite_space',
    'term', 'time_utils', 'tree_copy',
})


def resolve_import_target(path: Path, node: ast.Import | ast.ImportFrom) -> list[str]:
    """Absolute ``daecore.*`` targets of one import node, relative forms included.

    ``from ..cli import data`` inside ``daecore/setup/cli.py`` names
    ``daecore.cli.data``; the relative spelling is the same architecture edge
    as the absolute one and is resolved here so no guard can miss it.
    """
    if isinstance(node, ast.Import):
        return [
            alias.name for alias in node.names
            if alias.name == 'daecore' or alias.name.startswith('daecore.')
        ]
    if node.level:
        package_parts = list(path.relative_to(SRC.parent).parent.parts)
        base = package_parts[:len(package_parts) - (node.level - 1)]
        if not base or base[0] != 'daecore':
            return []
        prefix = '.'.join(base)
        if node.module:
            return [f'{prefix}.{node.module}']
        return [f'{prefix}.{alias.name}' for alias in node.names]
    module = node.module or ''
    if module == 'daecore':
        return [f'daecore.{alias.name}' for alias in node.names]
    if module.startswith('daecore.'):
        return [module]
    return []


def absolute_from_module(path: Path, node: ast.ImportFrom) -> str | None:
    """The absolute module a ``from`` clause names, relative forms resolved."""
    if not node.level:
        return node.module
    package_parts = list(path.relative_to(SRC.parent).parent.parts)
    if node.level - 1 > len(package_parts):
        return None
    base = package_parts[:len(package_parts) - (node.level - 1)]
    if not base:
        return None
    return '.'.join(base) + (f'.{node.module}' if node.module else '')


_COMPOUND_BLOCKS = (
    ast.If, ast.Try, ast.TryStar, ast.With, ast.AsyncWith, ast.For, ast.AsyncFor,
    ast.While, ast.Match, ast.ClassDef,
)


def iter_module_level_statements(body):
    """Statements governed by module-level package layering: the module body and every
    block nested in it through ``if``/``try``/``with``/``for``/``while``/
    ``match`` and class bodies (``TYPE_CHECKING`` and guarded imports included),
    never a function or method body. Both the layering guard and the function-local
    edge ratchet walk with this, so one definition of "module level" holds."""
    for stmt in body:
        yield stmt
        if not isinstance(stmt, _COMPOUND_BLOCKS):
            continue
        for field in ('body', 'orelse', 'finalbody'):
            yield from iter_module_level_statements(getattr(stmt, field, ()) or ())
        for handler in getattr(stmt, 'handlers', ()):
            yield from iter_module_level_statements(handler.body)
        for case in getattr(stmt, 'cases', ()):
            yield from iter_module_level_statements(case.body)


def source_package_of(path: Path) -> str:
    rel = path.relative_to(SRC)
    return rel.parts[0] if len(rel.parts) > 1 else rel.stem


def target_package_of(target: str) -> str:
    parts = target.split('.')
    return parts[1] if len(parts) > 1 else '(root)'


def _is_leaf_package(package: str) -> bool:
    return package in ROOT_LEAVES


def package_import_edges() -> tuple[
    dict[tuple[str, str], set[str]], dict[tuple[str, str], set[str]],
]:
    """``(module-level, function-local)`` package edges with their source files.

    A function-local edge is any import nested inside a function or method
    body; module-level edges include class bodies and ``if``/``try`` guarded imports, the
    ``TYPE_CHECKING`` blocks among them, exactly as the layering guard counts
    them, so the two guards describe one module-level order. The registered
    string routes (``_import_graph``) count too: registry routes load their
    target at call time, and a literal import counts where its call sits.
    """
    from tests.architecture import _import_graph  # builds on this module

    module_level: dict[tuple[str, str], set[str]] = {}
    function_local: dict[tuple[str, str], set[str]] = {}

    def add(bucket, path: Path, target: str) -> None:
        src_pkg = source_package_of(path)
        dst_pkg = target_package_of(target)
        if dst_pkg == src_pkg or _is_leaf_package(dst_pkg) or dst_pkg == '(root)':
            return
        bucket.setdefault((src_pkg, dst_pkg), set()).add(path.relative_to(SRC).as_posix())

    for path in source_python_files():
        if _is_leaf_package(source_package_of(path)):
            continue
        tree = ast.parse(path.read_text(encoding='utf-8', errors='replace'))
        top_level = set(iter_module_level_statements(tree.body))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Import | ast.ImportFrom):
                continue
            bucket = module_level if node in top_level else function_local
            for target in resolve_import_target(path, node):
                add(bucket, path, target)
    for _route, path, target, deferred in _import_graph.string_route_edges():
        if not _is_leaf_package(source_package_of(path)):
            add(function_local if deferred else module_level, path, target)
    return module_level, function_local


def _reachable(graph: dict[str, set[str]], start: str) -> set[str]:
    seen: set[str] = set()
    frontier = [start]
    while frontier:
        node = frontier.pop()
        for child in graph.get(node, ()):
            if child not in seen:
                seen.add(child)
                frontier.append(child)
    return seen


def reverse_function_local_edges() -> dict[str, list[str]]:
    """Function-local package edges that run against the module-level order.

    A pair that exists only inside function bodies, ``A -> B``, while ``A`` is
    reachable from ``B`` through module-level edges closes a cycle the
    module-level layering guard cannot see. Pairs that also exist at module
    level are that guard's concern, not this one's. Keyed ``"A->B"`` with the
    source files that carry the hidden direction.
    """
    module_level, function_local = package_import_edges()
    graph: dict[str, set[str]] = {}
    for src, dst in module_level:
        graph.setdefault(src, set()).add(dst)
    return {
        f'{src}->{dst}': sorted(files)
        for (src, dst), files in sorted(function_local.items())
        if (src, dst) not in module_level and src in _reachable(graph, dst)
    }


# ---------------------------------------------------------------------------
# Private-name reach: where tests cross a module's interface
# ---------------------------------------------------------------------------

_REACH_ROOTS = ('daecore', '_daecore_entry', 'scripts', 'build_release')


def _is_private_name(name: str) -> bool:
    return name.startswith('_') and not (name.startswith('__') and name.endswith('__'))


def _is_constant_name(name: str) -> bool:
    stripped = name.lstrip('_')
    return bool(stripped) and stripped.isupper()


def _module_of(dotted: str) -> str:
    """Strip trailing class/function segments: the module is the run of
    segments that do not start with an uppercase letter."""
    keep = []
    for part in dotted.split('.'):
        if part and part[0].isupper():
            break
        keep.append(part)
    return '.'.join(keep) if keep else dotted


def _string(node: ast.AST) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


class _PrivateReachVisitor(ast.NodeVisitor):
    """Private names of source modules that one test file patches, imports, or
    reads as attributes. Resolution follows import aliases only; a module
    object obtained any other way (a file-loaded copy, a fixture) is not
    attributed, so this measures what the import graph can see."""

    def __init__(self) -> None:
        self.aliases: dict[str, str] = {}
        self.reach: set[tuple[str, str]] = set()
        self.class_enclosing: dict[str, str] | None = None

    def _visit_scope(self, node) -> None:
        # Decorators, defaults, annotations, and class bases are evaluated in
        # the defining scope, before parameters or body imports can shadow it.
        for field, value in ast.iter_fields(node):
            if field == 'body':
                continue
            if isinstance(value, ast.AST):
                self.visit(value)
            elif isinstance(value, list):
                for child in value:
                    if isinstance(child, ast.AST):
                        self.visit(child)
        outer = self.aliases
        enclosing = self.class_enclosing
        lexical = outer if enclosing is None else enclosing
        self.aliases = lexical.copy()
        # A class namespace is not a closure for its methods or nested classes.
        self.class_enclosing = lexical if isinstance(node, ast.ClassDef) else None
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            args = node.args
            parameters = [*args.posonlyargs, *args.args, *args.kwonlyargs]
            parameters.extend(arg for arg in (args.vararg, args.kwarg) if arg is not None)
            for arg in parameters:
                self.aliases.pop(arg.arg, None)
        try:
            for statement in node.body:
                self.visit(statement)
        finally:
            self.aliases = outer
            self.class_enclosing = enclosing

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_scope(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_scope(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_scope(node)

    def _record(self, target: str | None, name: str | None) -> None:
        if not target:
            return
        if name is None:
            target, _, name = target.rpartition('.')
        if not target or not name or not target.startswith(_REACH_ROOTS):
            return
        if _is_private_name(name) and not _is_constant_name(name):
            self.reach.add((_module_of(target), name))

    @staticmethod
    def _unparse(node: ast.AST) -> str:
        try:
            return ast.unparse(node)
        except Exception:  # noqa: BLE001 - an unparseable target is not module reach
            return ''

    def _resolve(self, node: ast.AST) -> str | None:
        text = self._unparse(node)
        if not text:
            return None
        head, _, rest = text.partition('.')
        if head in self.aliases:
            base = self.aliases[head]
            return f'{base}.{rest}' if rest else base
        return None

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            local = alias.asname or alias.name.split('.')[0]
            self.aliases[local] = alias.name if alias.asname else alias.name.split('.')[0]
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ''
        if node.level:
            module = '.' * node.level + module
        for alias in node.names:
            local = alias.asname or alias.name
            self.aliases[local] = f'{module}.{alias.name}' if module else alias.name
            if module.startswith(_REACH_ROOTS):
                self._record(module, alias.name)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        # Only the few call shapes that can patch a name are unparsed; the
        # attribute or name of the callee is the cheap filter for everything
        # else in the tree.
        func = node.func
        attr = (
            func.attr if isinstance(func, ast.Attribute)
            else func.id if isinstance(func, ast.Name) else ''
        )
        if isinstance(func, ast.Name) and func.id in self.aliases:
            attr = self.aliases[func.id].rsplit('.', 1)[-1]
        args = node.args
        if attr in {'setattr', 'delattr'} and isinstance(func, ast.Attribute) and args:
            literal = _string(args[0])
            if literal is not None:
                self._record(literal, None)
            elif len(args) >= 2 and _string(args[1]) is not None:
                self._record(self._resolve(args[0]), _string(args[1]))
        elif attr == 'setattr' and isinstance(func, ast.Name) and len(args) >= 2:
            if _string(args[1]) is not None:
                self._record(self._resolve(args[0]), _string(args[1]))
        elif attr == 'patch' and args and _string(args[0]) is not None:
            if (self._resolve(func) or self._unparse(func)).endswith('patch'):
                self._record(_string(args[0]), None)
        elif attr == 'object' and len(args) >= 2 and _string(args[1]) is not None:
            if (self._resolve(func) or self._unparse(func)).endswith('patch.object'):
                self._record(self._resolve(args[0]), _string(args[1]))
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _is_private_name(node.attr):
            base = self._resolve(node.value)
            if base and base.startswith(_REACH_ROOTS) and _module_of(base) == base:
                self._record(base, node.attr)
        self.generic_visit(node)


class _SourceCrossingVisitor(_PrivateReachVisitor):
    """Private names one source module reaches in any module.

    Relative imports resolve against the module's package first. A private
    module imported by name is a module, not a reached name. Constants count:
    a private constant shared across packages couples them all the same.
    """

    def __init__(self, path: Path, modules: frozenset[str]) -> None:
        super().__init__()
        self._path = path
        self._modules = modules

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            module = absolute_from_module(self._path, node)
            if module is None:
                return
            node = ast.copy_location(ast.ImportFrom(module=module, names=node.names, level=0), node)
        super().visit_ImportFrom(node)

    def _record(self, target: str | None, name: str | None) -> None:
        if not target:
            return
        if name is None:
            target, _, name = target.rpartition('.')
        if not target or not name or not (target == 'daecore' or target.startswith('daecore.')):
            return
        if _is_private_name(name) and f'{target}.{name}' not in self._modules:
            self.reach.add((_module_of(target), name))


def private_crossings_by_owner() -> dict[str, dict[str, list[str]]]:
    """``{owner module: {private name: [consumer modules]}}`` across top-level packages.

    A consumer in the owner's own top-level package is not a crossing; root
    modules are each their own package, as in the layering guard.
    """
    paths = source_python_files()
    modules = frozenset(_module_name_for(path) for path in paths)
    found: dict[str, dict[str, set[str]]] = {}
    for path in paths:
        consumer = _module_name_for(path)
        visitor = _SourceCrossingVisitor(path, modules)
        visitor.visit(ast.parse(path.read_text(encoding='utf-8'), filename=str(path)))
        for owner, name in visitor.reach:
            if target_package_of(owner) != target_package_of(consumer):
                found.setdefault(owner, {}).setdefault(name, set()).add(consumer)
    return {
        owner: {name: sorted(consumers) for name, consumers in sorted(names.items())}
        for owner, names in sorted(found.items())
    }


def private_reach_by_module() -> dict[str, dict[str, list[str]]]:
    """``{source module: {private name: [test files]}}`` across ``tests/``.

    Behaviour-level names only: uppercase constants are excluded because
    ``docs/development/tests.md`` permits pinning costs and timeouts.
    """
    reach: dict[str, dict[str, set[str]]] = {}
    for path in sorted((REPO / 'tests').rglob('*.py')):
        if '__pycache__' in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8', errors='replace'))
        visitor = _PrivateReachVisitor()
        visitor.visit(tree)
        rel = path.relative_to(REPO).as_posix()
        for module, name in visitor.reach:
            reach.setdefault(module, {}).setdefault(name, set()).add(rel)
    return {
        module: {name: sorted(files) for name, files in sorted(names.items())}
        for module, names in sorted(reach.items())
    }
