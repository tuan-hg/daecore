"""Reject hidden module aliases and undeclared forwarding interfaces."""
from __future__ import annotations

import ast

import pytest

from tests.architecture import _census
from tests.architecture._boundary_contracts import approved_boundaries


def _module_statements(node):
    """Global bindings include guarded blocks, but not class or function bodies."""
    for child in ast.iter_child_nodes(node):
        yield child
        if not isinstance(child, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            yield from _module_statements(child)


def _module_getattr(tree):
    for node in _module_statements(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == '__getattr__':
            return True
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == '__getattr__':
            return True
        if isinstance(node, ast.Import | ast.ImportFrom):
            if any((name.asname or name.name) == '__getattr__' for name in node.names):
                return True
    return False


class _ModuleTableWrites(_census._PrivateReachVisitor):
    """Reuse lexical import scopes, and follow local table aliases and rebinding."""

    def __init__(self):
        super().__init__()
        self.writes = False

    def _record(self, _target, _name):
        pass  # This visitor records table writes, not private-name reach.

    def _bind(self, target, value):
        if isinstance(target, ast.Name):
            if value is None:
                self.aliases.pop(target.id, None)
            else:
                self.aliases[target.id] = value
        elif isinstance(target, ast.Tuple | ast.List):
            for item in target.elts:
                self._bind(item, None)
        elif isinstance(target, ast.Attribute) and self._resolve(target) == 'sys.modules':
            self.writes = True

    def visit_Assign(self, node):
        value = self._resolve(node.value)
        self.generic_visit(node)
        for target in node.targets:
            self._bind(target, value)

    def visit_AnnAssign(self, node):
        value = self._resolve(node.value) if node.value is not None else None
        self.generic_visit(node)
        if node.value is not None:
            self._bind(node.target, value)

    def visit_AugAssign(self, node):
        self.writes |= self._resolve(node.target) == 'sys.modules'
        self.generic_visit(node)

    def visit_Subscript(self, node):
        self.writes |= isinstance(node.ctx, ast.Store) and self._resolve(node.value) == 'sys.modules'
        self.generic_visit(node)

    def visit_Call(self, node):
        self.writes |= self._resolve(node.func) in {
            'sys.modules.update', 'sys.modules.setdefault', 'sys.modules.__setitem__',
        }
        self.generic_visit(node)


def _module_aliases(tree):
    visitor = _ModuleTableWrites()
    visitor.visit(tree)
    return visitor.writes


def _transparent_wrapper(node, imported):
    if node.decorator_list:
        return False
    body = [item for item in node.body if not (
        isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant) and isinstance(item.value.value, str)
    )]
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        return False
    value = body[0].value
    if isinstance(node, ast.AsyncFunctionDef):
        if not isinstance(value, ast.Await):
            return False
        value = value.value
    if not isinstance(value, ast.Call):
        return False
    args = node.args
    positional = [arg.arg for arg in (*args.posonlyargs, *args.args)]
    names = set(positional) | {arg.arg for arg in args.kwonlyargs}
    names.update(arg.arg for arg in (args.vararg, args.kwarg) if arg is not None)
    target = value.func
    while isinstance(target, ast.Attribute):
        target = target.value
    if not isinstance(target, ast.Name) or target.id not in imported - names - {node.name}:
        return False
    passed = list(value.args)
    if args.vararg is not None:
        if not passed or not isinstance(passed[-1], ast.Starred) or not isinstance(passed[-1].value, ast.Name):
            return False
        if passed.pop().value.id != args.vararg.arg:
            return False
    if not all(isinstance(arg, ast.Name) for arg in passed):
        return False
    if [arg.id for arg in passed] != positional[:len(passed)] or len(passed) < len(args.posonlyargs):
        return False
    keywords = list(value.keywords)
    if args.kwarg is not None:
        if not keywords or keywords[-1].arg is not None or not isinstance(keywords[-1].value, ast.Name):
            return False
        if keywords.pop().value.id != args.kwarg.arg:
            return False
    remaining = set(positional[len(passed):]) | {arg.arg for arg in args.kwonlyargs}
    return len(keywords) == len(remaining) and {arg.arg for arg in keywords} == remaining and all(
        isinstance(arg.value, ast.Name) and arg.value.id == arg.arg for arg in keywords
    )


def _forwarding_only(tree):
    imported = set()

    def forwarded(value):
        while isinstance(value, ast.Attribute):
            value = value.value
        return isinstance(value, ast.Name) and value.id in imported

    def forwarding(node):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return True
        if isinstance(node, ast.ImportFrom) and node.module == '__future__':
            return True
        if isinstance(node, ast.Import | ast.ImportFrom):
            imported.update(name.asname or name.name.split('.')[0] for name in node.names)
            return True
        if isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if all(isinstance(target, ast.Name) and target.id == '__all__' for target in targets):
                return True
            if forwarded(node.value) and all(isinstance(target, ast.Name) for target in targets):
                imported.update(target.id for target in targets)
                return True
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            return _transparent_wrapper(node, imported)
        if isinstance(node, ast.If | ast.Try | ast.TryStar):
            blocks = [*node.body, *node.orelse, *getattr(node, 'finalbody', [])]
            blocks.extend(statement for handler in getattr(node, 'handlers', []) for statement in handler.body)
            return all(forwarding(statement) for statement in blocks)
        return isinstance(node, ast.Pass)

    return all(forwarding(node) for node in tree.body) and bool(imported)


def test_no_hidden_module_compatibility_routes():
    problems, forwarders = [], set()
    for path in _census.source_python_files():
        module = _census._module_name_for(path)
        tree = ast.parse(path.read_text(encoding='utf-8'))
        if _module_getattr(tree):
            problems.append(f'{module}: module-level __getattr__ hides its import interface')
        if _module_aliases(tree):
            problems.append(f'{module}: writes aliases into sys.modules')
        if _forwarding_only(tree):
            forwarders.add(module)
    approved = set(approved_boundaries('forwarding_modules'))
    problems.extend(f'{module}: unapproved forwarding-only module' for module in sorted(forwarders - approved))
    problems.extend(f'{module}: remove obsolete forwarding exception' for module in sorted(approved - forwarders))
    assert not problems, '\n'.join(problems)


def test_every_boundary_exception_has_an_owner_and_removal_condition():
    for section in ('module_loops', 'deferred_pairs', 'private_names', 'forwarding_modules'):
        for name, entry in approved_boundaries(section).items():
            for field in ('owner', 'reason', 'remove_when'):
                assert isinstance(entry.get(field), str) and entry[field].strip(), f'{section}/{name}: missing {field}'


@pytest.mark.parametrize('source', [
    'def __getattr__(name):\n    return getattr(other, name)\n',
    'if enabled:\n    def __getattr__(name):\n        return other[name]\n',
    '__getattr__ = other.__getattr__\n',
    'from .other import __getattr__\n',
])
def test_global_getattr_forwarding_is_found(source):
    assert _module_getattr(ast.parse(source))


def test_instance_getattr_is_not_a_module_forwarder():
    assert not _module_getattr(ast.parse('class Wrapper:\n    def __getattr__(self, name):\n        return self.inner\n'))


@pytest.mark.parametrize('source', [
    "import sys\nsys.modules[__name__] = other\n",
    "import sys as system\nsystem.modules['old'] = other\n",
    "from sys import modules as registry\nregistry['old'] = other\n",
    "import sys\ndef install():\n    registry = sys.modules\n    registry.setdefault('old', other)\n",
    "import sys\nregistry: dict = sys.modules\nregistry['old'] = other\n",
    "import sys\nsys.modules.update({'old': other})\n",
    "import sys\nsys.modules |= {'old': other}\n",
])
def test_module_table_aliases_are_found(source):
    assert _module_aliases(ast.parse(source))


def test_inspecting_the_module_table_is_allowed():
    assert not _module_aliases(ast.parse("import sys\nloaded = 'model' in sys.modules\n"))


@pytest.mark.parametrize('source', [
    "import sys\ndef inspect():\n    registry = sys.modules\ndef local():\n    registry = {}\n    registry['a'] = 1\n",
    "import sys\ndef local(sys):\n    sys.modules['a'] = 1\n",
    "import sys\nregistry = sys.modules\nregistry = {}\nregistry['a'] = 1\n",
])
def test_unrelated_scopes_and_rebound_names_are_not_module_aliases(source):
    assert not _module_aliases(ast.parse(source))


@pytest.mark.parametrize('source', [
    'from .other import Public\n',
    "from .other import Public as Public\n__all__ = ['Public']\n",
    'from . import other\nPublic = other.Public\n',
    'try:\n    from .new import Public\nexcept ImportError:\n    from .old import Public\n',
    'from .new import operation as _operation\ndef operation(*args, **kwargs):\n    return _operation(*args, **kwargs)\n',
    'from .new import operation as _operation\nasync def operation(*args, **kwargs):\n    return await _operation(*args, **kwargs)\n',
    'from .new import operation as _operation\ndef operation(value, *, flag):\n    return _operation(value, flag=flag)\n',
])
def test_forwarding_only_modules_are_found(source):
    assert _forwarding_only(ast.parse(source))


@pytest.mark.parametrize('source', [
    '"""Purpose only."""\nfrom __future__ import annotations\n',
    'from .other import read\ndef read_checked(value):\n    return read(value) + 1\n',
    'from .other import read\ndef changed(left, right):\n    return read(right, left)\n',
    'from .other import read\ndef changed(value):\n    return read(value, flag=True)\n',
    'from .other import read\ndef callback(read):\n    return read()\n',
])
def test_purpose_only_and_implemented_interfaces_are_allowed(source):
    assert not _forwarding_only(ast.parse(source))
