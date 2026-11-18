"""One package names the fields of the history a correction keeps.

Correction and undo entries locate their participants in the decision tables. The historical field names still
used in the decision package describe captured states and dependency signatures. A production consumer must
never recover a retirement by decoding the old event metadata.

The census reads every source file outside the correction history package and counts:
- a string literal equal to a field only correction history uses;
- such a field passed as a keyword to ``update`` or ``dict``, or to a name bound to either;
- a JSON path into entry metadata, quoted or not, that names any correction field;
- a read or write of a correction field shared by name with unrelated data, such as ``snapshot`` or
  ``correction_id``, through ``.metadata`` or a variable named ``metadata``;
- any use of the package's key constants.

Generic attribution, session handles and lifecycle credit are ordinary event data. A citation change also
retains the correction ID used to calculate its citation revision. Assertions and citation edits are bound
to the decision that owns them by rows in the effects table.
A path whose field name is filled in at run time is beyond a static census; today's templates fill in record
metadata and event attribution fields.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

from tests.architecture import _census

OWNER_PACKAGE = 'memory/records/correction_history/'
# Fields that only correction history uses.
HISTORY_FIELDS = frozenset({
    'operation_head', 'operation_head_target', 'operation_head_erased', 'winner_incarnation_id', 'winner_erased',
    'erasure_succession', 'state_after', 'cancellation_commitment', 'canceled_at', 'inverse_effect_ids',
    'canceled_assertions', 'canceled_citations', 'winner_after', 'reopened_incarnation_id', 'replacement_created',
    'winner_activated', 'winner_before',
})
# Fields of a stored correction entry that unrelated data shares by name.
SHARED_FIELDS = frozenset({
    'correction_id', 'winner_id', 'winner_disposition', 'mode', 'merge', 'snapshot', 'operation', 'target_id',
    'target_ids', 'role', 'path', 'owned_event_ids', 'incoming_before', 'forgotten_targets',
})
ENTRY_FIELDS = HISTORY_FIELDS | SHARED_FIELDS
KEY_CONSTANTS = frozenset({'ERASURE_SUCCESSION_KEY', 'REOPENED_INCARNATION_KEY'})
_KEYWORD_WRITERS = frozenset({'update', 'dict'})
_METADATA_PATH = re.compile(r'\$\.(?:metadata|"metadata")\.(?:(\w+)|"(\w+)")')


def _callee(node: ast.Call) -> str | None:
    function = node.func
    return function.id if isinstance(function, ast.Name) else function.attr if isinstance(function, ast.Attribute) else None


def _keyword_writers(tree: ast.Module) -> set[str]:
    """``update`` and ``dict``, and every name bound to one of them, or to a name bound to one."""
    writers = set(_KEYWORD_WRITERS)
    bound = [node for node in ast.walk(tree) if isinstance(node, ast.Assign) and len(node.targets) == 1
             and isinstance(node.targets[0], ast.Name)]
    while added := {node.targets[0].id for node in bound
                    if isinstance(node.value, (ast.Name, ast.Attribute))
                    and (node.value.id if isinstance(node.value, ast.Name) else node.value.attr) in writers} - writers:
        writers |= added
    return writers


def _in_metadata(node: ast.AST) -> bool:
    """Whether an access chain starts at ``.metadata`` or at a variable named ``metadata``."""
    while True:
        if isinstance(node, ast.Subscript):
            node = node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            node = node.func.value
        else:
            return (isinstance(node, ast.Attribute) and node.attr == 'metadata'
                    or isinstance(node, ast.Name) and node.id == 'metadata')


def _metadata_key(node: ast.AST) -> str | None:
    """The literal field a subscript or ``get``-style call reads or writes on entry metadata."""
    if isinstance(node, ast.Subscript):
        key, base = node.slice, node.value
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
          and node.func.attr in {'get', 'pop', 'setdefault'} and node.args):
        key, base = node.args[0], node.func.value
    else:
        return None
    if isinstance(key, ast.Constant) and isinstance(key.value, str) and _in_metadata(base):
        return key.value
    return None


def _names(path: Path) -> list[tuple[str, int, str, str]]:
    """Each place a field is named: module, line, field, and the expression it appears in."""
    relative = path.relative_to(_census.SRC).as_posix()
    if relative.startswith(OWNER_PACKAGE):
        return []
    tree = ast.parse(path.read_text(encoding='utf-8'))
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    writers = _keyword_writers(tree)

    def context(node: ast.AST) -> str:
        while not isinstance(parents.get(node), ast.stmt) and node in parents:
            node = parents[node]
        return ast.unparse(node if isinstance(node, ast.expr) else parents.get(node, node))

    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in HISTORY_FIELDS:
                found.append((relative, node.lineno, node.value, context(node)))
            found.extend((relative, node.lineno, match.group(1) or match.group(2), node.value)
                         for match in _METADATA_PATH.finditer(node.value)
                         if (match.group(1) or match.group(2)) in ENTRY_FIELDS)
        if (key := _metadata_key(node)) in SHARED_FIELDS:
            found.append((relative, node.lineno, key, context(node)))
        if isinstance(node, ast.Call) and _callee(node) in writers:
            found.extend((relative, node.lineno, keyword.arg, context(node)) for keyword in node.keywords
                         if keyword.arg in HISTORY_FIELDS)
        name = (node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute)
                else node.name if isinstance(node, ast.alias) else None)
        if name in KEY_CONSTANTS:
            found.append((relative, getattr(node, 'lineno', 0), name, context(node)))
    return sorted(found, key=lambda entry: (entry[1], entry[2]))


def test_only_the_correction_history_owners_name_its_fields() -> None:
    found = [entry for path in _census.source_python_files() for entry in _names(path)]
    assert found == []


def test_the_census_sees_each_way_of_naming_a_field(tmp_path, monkeypatch) -> None:
    planted = tmp_path / 'daecore' / 'memory' / 'planted.py'
    owner = tmp_path / 'daecore' / 'memory' / 'records' / 'correction_history' / 'planted.py'
    sql_reader = tmp_path / 'daecore' / 'memory' / 'canonical' / 'correction_reads.py'
    owner.parent.mkdir(parents=True)
    sql_reader.parent.mkdir(parents=True)
    planted.write_text(
        "event.metadata.get('winner_after')\n"
        "SQL = \"SELECT json_extract(payload, '$.metadata.snapshot.incarnation_id') FROM events\"\n"
        'from .erasure import ERASURE_SUCCESSION_KEY\n'
        'metadata[history.REOPENED_INCARNATION_KEY]\n'
        "metadata.get('snapshot')\n"
        "'''A docstring that mentions state_after in passing.'''\n"
        "options = {'canceled_at': now}\n"
        'metadata.update(winner_erased=True)\n'
        'entry = dict(metadata, operation_head=None)\n'
        'capture(operation, canceled_at=now)\n'
        "event.metadata['operation']['incoming_before'] = []\n"
        "manifest = meta['path'] + record.metadata.get('tier_mode')\n"
        'build = dict\n'
        'make = build\n'
        'make(winner_after=None)\n'
        'put = event.metadata.update\n'
        'put(state_after={})\n'
        "QUOTED = '$.\"metadata\".\"winner_disposition\"'\n",
        encoding='utf-8',
    )
    owner.write_text("event.metadata.get('winner_after')\n", encoding='utf-8')
    sql_reader.write_text("event.metadata.get('winner_after')\n", encoding='utf-8')
    monkeypatch.setattr(_census, 'SRC', tmp_path / 'daecore')
    assert [(line, name) for _path, line, name, _where in _names(planted)] == [
        (1, 'winner_after'), (2, 'snapshot'), (3, 'ERASURE_SUCCESSION_KEY'), (4, 'REOPENED_INCARNATION_KEY'),
        (5, 'snapshot'), (7, 'canceled_at'), (8, 'winner_erased'), (9, 'operation_head'), (11, 'incoming_before'),
        (11, 'operation'), (15, 'winner_after'), (17, 'state_after'), (18, 'winner_disposition')]
    assert _names(owner) == []
    assert [name for _path, _line, name, _where in _names(sql_reader)] == ['winner_after']
