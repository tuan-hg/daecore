"""Every code a tool's failure can carry has a recorded next step, and every recorded step has a code.

A failed reply is built only for a code the next-step table holds, so a code
raised on a path no test reaches would turn that refusal into a crash. This
census reads the source rather than waiting for such a path to run, and also
keeps the table free of steps for codes nothing raises.
"""
from __future__ import annotations

import ast
import re
from collections import defaultdict

from daecore.server.refusals import failure_codes
from tests.architecture import _census

# Packages whose failures reach a tool reply. The HTTP retrieval API answers its own clients, never a tool.
_REACHING = ('server/', 'memory/', 'documents/', 'retrieval/', 'inference/', 'evidence_identity.py')
_OWN_CLIENTS = ('server/http/',)
# Raised and handled inside one package: undo turns it into correction_has_dependents before any reply.
_INTERNAL = frozenset({'correction_not_isolated'})
_CODE = re.compile(r'^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$')
# Calls that build a failure, or a coded exception, from a code argument.
_BUILDERS = re.compile(r'(?:Error|Refusal|Refused|Reference|Restart|failed|_error|ended|_refuse|__init__)$')


def _literals(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and _CODE.match(node.value):
        yield node.value
    elif isinstance(node, ast.IfExp):
        yield from _literals(node.body)
        yield from _literals(node.orelse)
    elif isinstance(node, (ast.Tuple, ast.Set, ast.List)):
        for element in node.elts:
            yield from _literals(element)
    elif isinstance(node, ast.Call) and getattr(node.func, 'id', '') in {'frozenset', 'set'} and node.args:
        yield from _literals(node.args[0])


def _name(node) -> str:
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ''


def _codes(node) -> list[str]:
    """The failure codes one node passes, assigns or declares."""
    if isinstance(node, ast.Call):
        codes = [code for keyword in node.keywords if keyword.arg == 'code' for code in _literals(keyword.value)]
        if _BUILDERS.search(_name(node.func)):
            # Messages hold spaces and codes never do, so a literal argument shaped like a code is one.
            codes += [code for argument in node.args if isinstance(argument, (ast.Constant, ast.IfExp))
                      for code in _literals(argument)]
        return codes
    if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        # A code attribute, an inspection's failure tuple, or a set of codes a tool treats alike.
        if any(_name(target) in {'code', 'failure'} or _name(target).endswith(('_CODES', '_FAILURES'))
               for target in targets):
            return [code for code in _literals(node.value) if code not in {'refused', 'error'}]
    if isinstance(node, ast.Dict):
        # An error object built by hand: it carries a code and whether a retry can help.
        fields = {key.value: value for key, value in zip(node.keys, node.values, strict=True)
                  if isinstance(key, ast.Constant)}
        return list(_literals(fields['code'])) if {'code', 'retryable'} <= fields.keys() else []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        arguments = node.args
        positional = [*arguments.posonlyargs, *arguments.args]
        defaults = [*zip(positional[len(positional) - len(arguments.defaults):], arguments.defaults, strict=True),
                    *zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)]
        return [code for argument, default in defaults if argument.arg == 'code' and default is not None
                for code in _literals(default)]
    return []


def _raised_codes() -> dict[str, set[str]]:
    raised = defaultdict(set)
    for path in _census.source_python_files():
        relative = path.relative_to(_census.SRC).as_posix()
        if not relative.startswith(_REACHING) or relative.startswith(_OWN_CLIENTS):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'), filename=str(path))):
            for code in _codes(node):
                raised[code].add(f'{relative}:{node.lineno}')
    return raised


def test_every_code_a_tool_failure_can_carry_has_a_next_step():
    raised = _raised_codes()
    missing = {code: sorted(sites) for code, sites in raised.items()
               if code not in failure_codes() and code not in _INTERNAL}
    assert not missing, f'codes a tool reply can carry with no next step in server/refusals.py: {missing}'
    assert _INTERNAL <= raised.keys(), 'an internal code is no longer raised; drop it from the exemption'


def test_every_recorded_step_belongs_to_a_code_the_source_raises():
    assert not failure_codes() - _raised_codes().keys()
