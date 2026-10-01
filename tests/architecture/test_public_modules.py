"""Code outside a package imports only the modules that package publishes.

A package switches its list on when it becomes one deep module; its
interface then lives in ``__init__`` and every other module in it is private.
The check reads source, every test (the package's own included), scripts, and
eval code. It follows imports at any depth, relative imports, names bound to
the package and the attributes read through them, ``getattr``,
``import_module`` and ``__import__`` (called by name or through an alias, with
their arguments bound as Python binds them, literal ``*`` and ``**`` unpacking
included, and relative names resolved as Python resolves them), import
statements inside code strings, and dotted string targets such as patch paths.
Names composed at run time are beyond a static check.

Each package's ``assurance`` and ``assurance_provider`` modules are plug-ins
the assurance package loads by name, so they stay public to that package and
its tests only.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import textwrap
from pathlib import Path

import pytest

from tests.architecture import _census

# Package -> the modules code outside it may import.
PUBLIC_MODULES = {
    'daecore.config': frozenset({'daecore.config'}),
}
PLUGIN_MODULES = frozenset({'assurance', 'assurance_provider'})
PLUGIN_IMPORTERS = ('src/daecore/assurance/', 'tests/assurance/')
# A frozen copy of an older probe that runs inside the previous release, whose
# layout it imports; a test pins its hash.
EXEMPT_FILES = frozenset({'scripts/installation_verifier/predecessor_probe.py'})
# Files whose string literals are data, not code: their imports still count.
DATA_STRING_FILES = frozenset({
    # Rename-map fixtures: module paths as input for the baseline writer.
    'tests/architecture/test_baseline_renames.py',
    # This guard's own refusal examples.
    'tests/architecture/test_public_modules.py',
})
_STRING_TARGET = re.compile(r'daecore(?:\.\w+)+(?::\w+)?')


def _package_of(module: str) -> str | None:
    for package in PUBLIC_MODULES:
        if module == package or module.startswith(package + '.'):
            return package
    return None


def _refusal(rel: str, module: str) -> str | None:
    """Why ``rel`` may not import ``module``, or None when it may."""
    package = _package_of(module)
    if package is None or module in PUBLIC_MODULES[package]:
        return None
    if rel.startswith('src/' + package.replace('.', '/') + '/'):
        return None
    submodule = module[len(package) + 1:].split('.')[0]
    if submodule in PLUGIN_MODULES and rel.startswith(PLUGIN_IMPORTERS):
        return None
    return f'{rel}: {module} is private to {package}; import from {package}'


def _literal(node: ast.AST | None) -> str | None:
    """A string the source fixes: a literal, an f-string without fields, or a sum of those."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        parts = [_literal(value) for value in node.values]
        return None if None in parts else ''.join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _literal(node.left), _literal(node.right)
        return None if left is None or right is None else left + right
    return None


_SIGNATURES = {
    'getattr': ('object', 'name', 'default'),
    'import_module': ('name', 'package'),
    '__import__': ('name', 'globals', 'locals', 'fromlist', 'level'),
}


def _bound(call: ast.Call, parameters: tuple[str, ...]) -> dict[str, ast.AST]:
    """A call's arguments by parameter, as far as the source fixes them.

    A literal ``*`` sequence or ``**`` mapping expands in place. Past any other ``*`` no
    position is known, and any other ``**`` leaves only the explicit keywords.
    """
    positional: list[ast.AST] = []
    for arg in call.args:
        if not isinstance(arg, ast.Starred):
            positional.append(arg)
        elif isinstance(arg.value, ast.List | ast.Tuple) and not any(
            isinstance(item, ast.Starred) for item in arg.value.elts
        ):
            positional.extend(arg.value.elts)
        else:
            break
    bound = dict(zip(parameters, positional, strict=False))
    for item in call.keywords:
        if item.arg is not None:
            bound.setdefault(item.arg, item.value)
        elif isinstance(item.value, ast.Dict):
            for key, value in zip(item.value.keys, item.value.values, strict=True):
                if _literal(key) is not None:
                    bound.setdefault(_literal(key), value)
    return bound


def _module_name(rel: str) -> str:
    parts = Path(rel).with_suffix('').parts
    parts = parts[1:] if parts[0] == 'src' else parts
    return '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)


def _package_name(rel: str) -> str:
    module = _module_name(rel)
    return module if rel.endswith('__init__.py') else module.rpartition('.')[0]


def _anchor(rel: str, node: ast.AST | None) -> str | None:
    """The package a relative name resolves against: a literal, or the file's own ``__package__``,
    ``__spec__.parent`` or ``__name__``."""
    if isinstance(node, ast.Name) and node.id == '__package__':
        return _package_name(rel)
    if isinstance(node, ast.Attribute) and node.attr == 'parent' and isinstance(node.value, ast.Name) \
            and node.value.id == '__spec__':
        return _package_name(rel)
    if isinstance(node, ast.Name) and node.id == '__name__':
        return _module_name(rel)
    return _literal(node)


def _resolved(name: str, package: str | None) -> str | None:
    try:
        return importlib.util.resolve_name(name, package)
    except (ImportError, ValueError):
        return None


def _dotted(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """``alias.a.b`` as a module path, when the chain starts at a bound package."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name) and node.id in aliases:
        return '.'.join([aliases[node.id], *reversed(parts)])
    return None


def _reached_modules(rel: str, tree: ast.AST) -> list[str]:
    path = _census.REPO / rel
    modules: list[str] = []
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets = _census.resolve_import_target(path, node) if rel.startswith('src/') else []
            for alias in node.names:
                modules.append(alias.name)
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    aliases[alias.name.split('.')[0]] = alias.name.split('.')[0]
            modules.extend(targets)
        elif isinstance(node, ast.ImportFrom):
            if rel.startswith('src/'):
                bases = _census.resolve_import_target(path, node)
                base = _census.absolute_from_module(path, node) if node.level else node.module
            else:
                bases, base = [node.module or ''], node.module
            modules.extend(bases)
            for alias in node.names:
                # `from package import submodule` reaches the submodule, and binds it.
                if base:
                    modules.append(f'{base}.{alias.name}')
                    aliases[alias.asname or alias.name] = f'{base}.{alias.name}'
    # Names bound to the import functions, so an alias reaches modules the same way.
    callables: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ('importlib', 'builtins'):
            for alias in node.names:
                if alias.name in _SIGNATURES:
                    callables[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            value = node.value
            source = value.attr if isinstance(value, ast.Attribute) else getattr(value, 'id', None)
            if source in _SIGNATURES:
                callables[node.targets[0].id] = source
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            dotted = _dotted(node, aliases)
            if dotted:
                modules.append(dotted)
            continue
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Call):
            # `getattr(importlib, 'import_module')(...)` calls the function it names.
            inner = func.func.attr if isinstance(func.func, ast.Attribute) else getattr(func.func, 'id', None)
            name = _literal(_bound(func, _SIGNATURES['getattr']).get('name')) \
                if callables.get(inner, inner) == 'getattr' else None
        else:
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', None)
        name = callables.get(name, name)
        if name not in _SIGNATURES:
            continue
        bound = _bound(node, _SIGNATURES[name])
        target = _literal(bound.get('name'))
        if target is None:
            continue
        if name == 'getattr':
            owner_node = bound.get('object')
            owner = _dotted(owner_node, aliases) or (
                aliases.get(owner_node.id) if isinstance(owner_node, ast.Name) else None
            )
            if owner and target:
                modules.append(f'{owner}.{target}')
        elif name == 'import_module':
            target = _resolved(target, _anchor(rel, bound.get('package')))
            if target:
                modules.append(target)
        else:
            level = bound.get('level')
            if isinstance(level, ast.Constant) and isinstance(level.value, int) and level.value > 0:
                # A positive level is relative to the importing module's package; the name may be empty.
                target = _resolved('.' * level.value + target, _package_name(rel))
            if not target:
                continue
            modules.append(target)
            fromlist = bound.get('fromlist')
            if isinstance(fromlist, ast.List | ast.Tuple):
                modules.extend(f'{target}.{item}' for item in map(_literal, fromlist.elts) if item)
    return modules


def _string_reaches(rel: str, tree: ast.AST) -> list[str]:
    modules: list[str] = []
    for node in ast.walk(tree):
        value = _literal(node)
        if value is None:
            continue
        if 'import' in value and 'daecore' in value:
            try:
                modules.extend(_reached_modules(rel, ast.parse(textwrap.dedent(value))))
            except SyntaxError:
                pass
        for match in _STRING_TARGET.finditer(value):
            parts = match.group(0).replace(':', '.').split('.')
            modules.extend('.'.join(parts[:depth]) for depth in range(2, len(parts) + 1))
    return modules


def violations_in_source(rel: str, text: str) -> list[str]:
    """Every private-module reach in one file's source."""
    if rel in EXEMPT_FILES:
        return []
    tree = ast.parse(text)
    modules = _reached_modules(rel, tree)
    if rel not in DATA_STRING_FILES:
        modules.extend(_string_reaches(rel, tree))
    found = []
    for module in modules:
        # Dotted names also name attributes; only real modules count.
        if not _is_module(module):
            continue
        refusal = _refusal(rel, module)
        if refusal and refusal not in found:
            found.append(refusal)
    return found


def _is_module(module: str) -> bool:
    relative = Path(*module.split('.'))
    base = _census.SRC.parent
    return (base / relative).with_suffix('.py').exists() or (base / relative / '__init__.py').exists()


def _checked_files() -> list[Path]:
    roots = [
        *_census.source_python_files(),
        *sorted((_census.REPO / 'tests').rglob('*.py')),
        *sorted((_census.REPO / 'scripts').rglob('*.py')),
        *_census.eval_python_files(),
    ]
    seen, files = set(), []
    for path in roots:
        if '__pycache__' in path.parts or path in seen:
            continue
        seen.add(path)
        files.append(path)
    return files


def test_outside_code_imports_only_published_modules():
    problems = []
    for path in _checked_files():
        rel = path.relative_to(_census.REPO).as_posix()
        problems.extend(violations_in_source(rel, path.read_text(encoding='utf-8')))
    assert problems == [], '\n'.join(problems)


@pytest.mark.parametrize(
    ('rel', 'source'),
    [
        ('src/daecore/cli/example.py', 'from daecore.config.loader import load_config\n'),
        ('src/daecore/cli/example.py', 'def f():\n    from daecore.config import loader\n'),
        ('src/daecore/cli/example.py', 'from ..config.schema import Config\n'),
        ('src/daecore/cli/example.py', 'import daecore.config as c\nloader = c.loader\n'),
        ('src/daecore/cli/example.py', 'import daecore.config\ndaecore.config.loader.load_config()\n'),
        ('src/daecore/cli/example.py', "from daecore import config\ngetattr(config, 'loader')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('.loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('.loader', package='daecore.config')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module(name='.loader', package='daecore.config')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('..config.loader', 'daecore.cli')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('..config.loader', __package__)\n"),
        ('src/daecore/cli/example.py', "__import__('daecore.config', fromlist=['loader'])\n"),
        ('src/daecore/cli/example.py', "__import__('daecore.config', globals(), locals(), ['loader'])\n"),
        ('src/daecore/cli/example.py', "__import__('config.loader', globals(), locals(), [], 2)\n"),
        ('src/daecore/cli/example.py', "__import__('', globals(), locals(), ['config.loader'], 2)\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('.loader', *(), package='daecore.config')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module(*('.loader', 'daecore.config'))\n"),
        ('src/daecore/cli/example.py', "importlib.import_module(**{'name': '.loader', 'package': 'daecore.config'})\n"),
        ('src/daecore/cli/example.py', "from importlib import import_module as load\nload('.loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py', "load = __import__\nload('daecore.config', fromlist=['loader'])\n"),
        ('src/daecore/cli/example.py', "importlib.import_module(f'.loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('.' + 'loader', 'daecore.config')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('..config.loader', __spec__.parent)\n"),
        ('src/daecore/cli/example.py', "getattr(importlib, 'import_module')('.loader', 'daecore.config')\n"),
        ('tests/cli/test_example.py', "mock.patch('daecore.config.' + 'loader.load_config')\n"),
        ('tests/architecture/test_baseline_renames.py', "importlib.import_module('daecore.config.loader')\n"),
        ('src/daecore/cli/example.py', "pkgutil.resolve_name('daecore.config:loader')\n"),
        ('tests/config/test_example.py', "mock.patch('daecore.config.loader.load_config')\n"),
        ('tests/cli/test_example.py', "CODE = 'import daecore.config.authority'\n"),
        ('tests/cli/test_example.py', "CODE = '''\n    from daecore.config import loader\n'''\n"),
        ('tests/architecture/test_baseline_renames.py', 'from daecore.config.loader import load_config\n'),
        ('src/daecore/daemon/example.py', 'from daecore.config.assurance import assurance_declarations\n'),
    ],
)
def test_a_private_module_reach_is_refused(rel, source):
    assert violations_in_source(rel, source)


@pytest.mark.parametrize(
    ('rel', 'source'),
    [
        ('src/daecore/cli/example.py', 'from daecore.config import load_config\n'),
        ('src/daecore/cli/example.py', 'import daecore.config as c\nc.load_config()\n'),
        ('src/daecore/cli/example.py', "importlib.import_module('daecore.config')\n"),
        ('src/daecore/cli/example.py', "importlib.import_module('..config', __package__)\n"),
        ('src/daecore/config/example.py', "importlib.import_module('.loader', __package__)\n"),
        # The second list is `locals`; the fromlist is empty.
        ('src/daecore/cli/example.py', "__import__('daecore.config', *(), globals(), ['loader'], [], 0)\n"),
        ('src/daecore/cli/example.py', "importlib.import_module(*names)\n"),
        ('tests/cli/test_example.py', "mock.patch('daecore.config.load_config')\n"),
        ('src/daecore/config/example.py', 'from daecore.config.loader import load_config\n'),
        ('src/daecore/assurance/example.py', 'from daecore.config.assurance_provider import X\n'),
        ('tests/assurance/test_example.py', 'from daecore.config.assurance import assurance_declarations\n'),
        ('tests/architecture/test_baseline_renames.py', "RENAMES = {'daecore.config.loader': ['x']}\n"),
    ],
)
def test_the_interface_and_plugins_stay_reachable(rel, source):
    assert violations_in_source(rel, source) == []
