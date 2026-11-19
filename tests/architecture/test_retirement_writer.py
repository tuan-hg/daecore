"""One module writes a memory's retirement state.

A memory's ``invalid_at``, ``closed_by``, ``superseded_by`` and ``succession``
change only through ``memory/records/retirement.py``; the record type itself
may decode and normalize them, and only the record-row module may write their
columns in SQL. Erasure, repair and replay also bind the closing decision's local key.
Anything else that sets them is a second writer, which is how
the stored copies of a correction drift apart.

The census reads every source file. It counts attribute assignment, ``setattr``
and ``__setattr__`` with a literal name, a name bound by a loop over literal
names, or a module constant; writes into ``__dict__`` or ``vars()``; and
``replace`` or ``MemoryRecord`` calls under any imported or assigned alias, with
literal keywords or a literal ``**`` mapping that is never changed after it is
built. A dynamic name or mapping it cannot resolve counts in the packages that
hold records (memory and transfer). Other
types whose fields share a name are allowed by the exact object they rebuild.
Stored preimages inside correction history are dictionaries owned by that
history and are out of scope.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

from tests.architecture import _census

FIELDS = frozenset({'invalid_at', 'closed_by', 'superseded_by', 'succession'})
OWNERS = frozenset({'memory/records/retirement.py', 'memory/records/schema.py'})
SQL_OWNER = 'memory/canonical/_rows.py'
CLOSING_KEY_WRITERS = {
    'memory/canonical/_erasure.py': '_abandon_staging',
    'memory/canonical/correction_integrity.py': '_apply_repairs',
    'memory/canonical/correction_rows.py': 'bind_derived_closings',
}
RECORD_PACKAGES = ('memory/', 'transfer/')
CONSTRUCTORS = frozenset({'replace', 'MemoryRecord'})
# Other types sharing a field name, allowed by the exact object each module rebuilds.
OTHER_TYPES = {
    ('memory/records/correction_history/derivation.py', 'self'): "the derivation's expected state",
    ('memory/records/correction_history/derivation.py', 'terminal.before'): "the derivation's expected state",
    ('memory/records/correction_history/derivation.py', 'current.state'): "the derivation's expected state",
    ('memory/records/exclusions.py', 'proofs[identity]'): "an erasure ledger proof",
    ('memory/records/exclusions.py', 'proof'): "an erasure ledger proof",
    ('memory/records/exclusions.py', 'left'): "an erasure ledger proof",
}
_SQL_WRITE = re.compile(r'\b(?:UPDATE|INSERT\s+(?:OR\s+\w+\s+)?INTO|REPLACE\s+INTO)\s+records\b', re.IGNORECASE)
_SQL_FIELD = re.compile(r'\b(?:invalid_at|closed_by|superseded_by|route_state|route_incarnation_id|closing_operation_key)\b', re.I)
UNRESOLVED = '<unresolved>'


def _name(node: ast.AST) -> str | None:
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None


def _mapping_keys(node: ast.AST) -> list[str] | None:
    """The keys of a literal dict, or of a conditional choosing between literal dicts; None otherwise."""
    if isinstance(node, ast.IfExp):
        body, orelse = _mapping_keys(node.body), _mapping_keys(node.orelse)
        return None if body is None or orelse is None else [*body, *orelse]
    if isinstance(node, ast.Dict) and all(
            isinstance(key, ast.Constant) and isinstance(key.value, str) for key in node.keys):
        return [key.value for key in node.keys]
    return None


_MUTATORS = frozenset({'update', 'setdefault', '__setitem__', '__ior__'})


def _local_mappings(function: ast.AST) -> dict[str, list[str] | None]:
    """Names a function binds exactly once to a literal mapping it never changes, with that mapping's keys."""
    bound: dict[str, list[str] | None] = {}
    changed: set[str] = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            bound[name] = _mapping_keys(node.value) if name not in bound else None
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Name):
            changed.add(node.value.id)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            changed.add(node.target.id)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _MUTATORS
              and isinstance(node.func.value, ast.Name)):
            changed.add(node.func.value.id)
    return {name: None if name in changed else keys for name, keys in bound.items()}


def _strings(node: ast.AST) -> list[str] | None:
    """The literal strings a tuple, list or set literal holds, or None when it holds anything else."""
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)) and all(
            isinstance(item, ast.Constant) and isinstance(item.value, str) for item in node.elts):
        return [item.value for item in node.elts]
    return None


class _Scan(ast.NodeVisitor):
    def __init__(self, relative: str, tree: ast.Module) -> None:
        self.relative = relative
        self.strict = relative.startswith(RECORD_PACKAGES)
        self.found: list[tuple[str, int, str]] = []
        self.constructors = set(CONSTRUCTORS)
        self.constants: dict[str, str] = {}
        self.sequences: dict[str, list[str]] = {}
        self.loop_names: list[dict[str, list[str]]] = [{}]
        self.mappings: list[dict[str, list[str] | None]] = [{}]
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self.constructors.update(alias.asname for alias in node.names
                                         if alias.asname and alias.name in CONSTRUCTORS)
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    self.constants[node.targets[0].id] = node.value.value
                elif (names := _strings(node.value)) is not None:
                    self.sequences[node.targets[0].id] = names
        # An alias assigned anywhere, at module level or inside a function, and aliases of aliases.
        aliases = [node for node in ast.walk(tree) if isinstance(node, ast.Assign) and len(node.targets) == 1
                   and isinstance(node.targets[0], ast.Name)]
        while added := {node.targets[0].id for node in aliases
                        if _name(node.value) in self.constructors} - self.constructors:
            self.constructors |= added

    def _record(self, node: ast.AST, field: str) -> None:
        if field in FIELDS or field == UNRESOLVED and self.strict:
            self.found.append((self.relative, node.lineno, field))

    def _literal_name(self, node: ast.AST) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            for scope in reversed(self.loop_names):
                if node.id in scope:
                    hits = [value for value in scope[node.id] if value in FIELDS]
                    return hits[0] if hits else ''
            if node.id in self.constants:
                return self.constants[node.id]
        return UNRESOLVED

    def visit_FunctionDef(self, node: ast.AST) -> None:
        self.mappings.append(_local_mappings(node))
        self.generic_visit(node)
        self.mappings.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_For(self, node: ast.For) -> None:
        names = (self.sequences.get(node.iter.id) if isinstance(node.iter, ast.Name) else None) or _strings(node.iter)
        scope = {node.target.id: names} if isinstance(node.target, ast.Name) and names is not None else {}
        self.loop_names.append(scope)
        self.generic_visit(node)
        self.loop_names.pop()

    def _visit_targets(self, node: ast.AST, targets: list[ast.AST]) -> None:
        for target in targets:
            for part in ast.walk(target):
                if isinstance(part, ast.Attribute) and part.attr in FIELDS:
                    self._record(node, part.attr)
                if isinstance(part, ast.Subscript) and self._is_namespace(part.value):
                    self._record(node, self._literal_name(part.slice))

    def visit_Assign(self, node: ast.Assign) -> None:
        self._visit_targets(node, node.targets)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._visit_targets(node, [node.target])
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._visit_targets(node, [node.target])
        self.generic_visit(node)

    @staticmethod
    def _is_namespace(node: ast.AST) -> bool:
        return (isinstance(node, ast.Attribute) and node.attr == '__dict__'
                or isinstance(node, ast.Call) and _name(node.func) == 'vars')

    def visit_Call(self, node: ast.Call) -> None:
        callee = _name(node.func)
        if callee == 'setattr' and len(node.args) >= 2:
            self._record(node, self._literal_name(node.args[1]))
        elif callee == '__setattr__' and isinstance(node.func, ast.Attribute):
            position = 1 if _name(node.func.value) == 'object' else 0
            if len(node.args) > position:
                self._record(node, self._literal_name(node.args[position]))
        elif callee == 'update' and isinstance(node.func, ast.Attribute) and self._is_namespace(node.func.value):
            self._keywords(node, node.keywords, node.args)
        elif callee in self.constructors:
            subject = ast.unparse(node.args[0]) if node.args else ''
            if (self.relative, subject) not in OTHER_TYPES:
                self._keywords(node, node.keywords, [])
        self.generic_visit(node)

    def _keywords(self, node: ast.Call, keywords: list[ast.keyword], mappings: list[ast.AST]) -> None:
        for keyword in keywords:
            if keyword.arg is not None:
                self._record(node, keyword.arg)
            else:
                mappings = [*mappings, keyword.value]
        for mapping in mappings:
            keys = (self.mappings[-1].get(mapping.id) if isinstance(mapping, ast.Name)
                    else _mapping_keys(mapping))
            for key in keys if keys is not None else [UNRESOLVED]:
                self._record(node, key)


def _writes(path: Path) -> list[tuple[str, int, str]]:
    relative = path.relative_to(_census.SRC).as_posix()
    tree = ast.parse(path.read_text(encoding='utf-8'))
    scan = _Scan(relative, tree)
    if relative not in OWNERS:
        scan.visit(tree)
    key_owner = CLOSING_KEY_WRITERS.get(relative)
    allowed = {node for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name == key_owner
               for node in ast.walk(fn)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str) or not _SQL_WRITE.search(node.value):
            continue
        fields = {field.lower() for field in _SQL_FIELD.findall(node.value)}
        if relative == SQL_OWNER:
            fields &= {'closing_operation_key'}
        if node in allowed:
            fields.discard('closing_operation_key')
        if fields:
            scan.found.append((relative, node.lineno, 'sql'))
    return scan.found


def test_only_the_retirement_module_writes_retirement_state() -> None:
    writes = [write for path in _census.source_python_files() for write in _writes(path)]
    assert writes == [], writes


def test_the_census_sees_each_kind_of_write(tmp_path, monkeypatch) -> None:
    planted = tmp_path / 'daecore' / 'memory' / 'planted.py'
    planted.parent.mkdir(parents=True)
    planted.write_text(
        'from dataclasses import replace as clone\n'
        "FIELD = 'superseded_by'\n"
        'record.invalid_at = now\n'
        'record.closed_by += ""\n'
        "setattr(record, 'superseded_by', None)\n"
        'replace(record, succession=None)\n'
        'MemoryRecord(id=1, closed_by=None)\n'
        "object.__setattr__(record, 'invalid_at', now)\n"
        "record.__setattr__('closed_by', None)\n"
        "record.__dict__['succession'] = None\n"
        'vars(record).update(superseded_by=None)\n'
        'clone(record, invalid_at=now)\n'
        "replace(record, **{'closed_by': None})\n"
        'setattr(record, FIELD, None)\n'
        "for name in ('tier_mode', 'succession'):\n"
        '    setattr(record, name, None)\n'
        'setattr(record, computed, None)\n'
        'replace(record, **changes)\n'
        "SQL = 'UPDATE records SET invalid_at = ? WHERE id = ?'\n"
        'replace(self, superseded_by=None)\n'
        'def build(chosen):\n'
        "    identity = {'closed_by': None} if chosen else {}\n"
        '    return MemoryRecord(**identity)\n'
        'def fresh(chosen):\n'
        "    identity = {'incarnation_id': '0' * 64} if chosen else {}\n"
        '    return MemoryRecord(**identity)\n'
        'def local_alias(record):\n'
        '    rebuild = replace\n'
        '    return rebuild(record, invalid_at=now)\n'
        'def changed_mapping(record):\n'
        '    changes = {}\n'
        "    changes['invalid_at'] = now\n"
        '    return replace(record, **changes)\n'
        "ROUTE = 'UPDATE records SET route_state = ? WHERE id = ?'\n"
        "INSTANCE = 'UPDATE records SET route_incarnation_id = ? WHERE id = ?'\n"
        "CLOSING = 'UPDATE records SET closing_operation_key = ? WHERE id = ?'\n",
        encoding='utf-8',
    )
    monkeypatch.setattr(_census, 'SRC', tmp_path / 'daecore')
    assert [(line, field) for _path, line, field in _writes(planted)] == [
        (3, 'invalid_at'), (4, 'closed_by'), (5, 'superseded_by'), (6, 'succession'), (7, 'closed_by'),
        (8, 'invalid_at'), (9, 'closed_by'), (10, 'succession'), (11, 'superseded_by'), (12, 'invalid_at'),
        (13, 'closed_by'), (14, 'superseded_by'), (16, 'succession'), (17, UNRESOLVED), (18, UNRESOLVED),
        (20, 'superseded_by'), (23, 'closed_by'), (29, 'invalid_at'), (33, UNRESOLVED), (19, 'sql'),
        (34, 'sql'), (35, 'sql'), (36, 'sql')]


def test_other_types_are_allowed_only_for_the_object_they_rebuild(tmp_path, monkeypatch) -> None:
    planted = tmp_path / 'daecore' / 'memory' / 'records' / 'correction_history' / 'derivation.py'
    planted.parent.mkdir(parents=True)
    planted.write_text('replace(self, superseded_by=None)\nreplace(record, superseded_by=None)\n',
                       encoding='utf-8')
    monkeypatch.setattr(_census, 'SRC', tmp_path / 'daecore')
    assert [(line, field) for _path, line, field in _writes(planted)] == [(2, 'superseded_by')]
