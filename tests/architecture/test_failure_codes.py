"""Every code a failed call can carry has a recorded next step, and every recorded step has a code.

A failure is built only for a code the next-step table holds, and an
invalid_request only with the argument it is about, so a code or field missing
on a path no test reaches would turn that refusal into a crash. This census
reads the source rather than waiting for such a path to run. It also keeps the
table free of steps for codes nothing raises, and keeps other places from
answering for a code what the table answers.
"""
from __future__ import annotations

import ast
import re
from collections import defaultdict

from daecore.relay_support.protocol import RELAY_REFUSALS
from daecore.server.refusals import failure_codes, next_step
from tests.architecture import _census

# Source whose failures reach a call's answer. The HTTP retrieval API answers its own clients, never a tool.
_REACHING = ('server/', 'memory/', 'documents/', 'retrieval/', 'inference/', 'evidence_identity.py', '_exclusive_lock.py')
_OWN_CLIENTS = ('server/http/',)
# Raised and handled inside one package: undo turns it into correction_has_dependents before any reply.
_INTERNAL = frozenset({'correction_not_isolated'})
_CODE = re.compile(r'^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$')
# Calls that build a failure, or a coded exception, from a code argument.
_BUILDERS = re.compile(r'(?:Error|Refusal|Refused|Reference|Restart|failed|failure|refused|_error|ended|_refuse|__init__)$')
# The one place that builds a protocol error, so that none leaves without its code and next step.
_PROTOCOL_ERRORS = 'server/refusals.py'
# Where a reply decides for itself whether a retry can work, because its code alone cannot say.
_KNOWS_BETTER = {
    'server/packet_contracts.py': 'reads the table unless its caller states an answer',
    'server/packets.py': 'repeats the answer of the reply it withdraws',
    'server/mutations.py': 'an identical call makes an acknowledgment of code references again',
    'server/reads/execution.py': 'model work knows whether its own fault can pass',
    'server/tools/recall.py': 'passes on what the search decided',
    'server/tools/_mutation_replies.py': 'one code covers a check that ran out of time and one that met unreadable memory',
}


def _literals(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and _CODE.match(node.value):
        yield node.value
    elif isinstance(node, ast.IfExp):
        yield from _literals(node.body)
        yield from _literals(node.orelse)
    elif isinstance(node, (ast.Tuple, ast.Set, ast.List)):
        for element in node.elts:
            yield from _literals(element)
    elif isinstance(node, ast.Dict):
        for value in node.values:
            yield from _literals(value)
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


def _reaching_nodes(*, without=_OWN_CLIENTS):
    """Every syntax node, with its place, in the source a tool reply can come from."""
    for path in _census.source_python_files():
        relative = path.relative_to(_census.SRC).as_posix()
        if relative.startswith(_REACHING) and not relative.startswith(without):
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'), filename=str(path))):
                yield f'{relative}:{getattr(node, "lineno", 0)}', node


def _raised_codes() -> dict[str, set[str]]:
    raised = defaultdict(set)
    for place, node in _reaching_nodes():
        for code in _codes(node):
            raised[code].add(place)
    return raised


def test_every_code_a_tool_failure_can_carry_has_a_next_step():
    raised = _raised_codes()
    missing = {code: sorted(sites) for code, sites in raised.items()
               if code not in failure_codes() and code not in _INTERNAL}
    assert not missing, f'codes a tool reply can carry with no next step in server/refusals.py: {missing}'
    assert _INTERNAL <= raised.keys(), 'an internal code is no longer raised; drop it from the exemption'


def test_every_recorded_step_belongs_to_a_code_the_source_raises():
    # The relay's own tests drive every cause that it names.
    assert not failure_codes() - _raised_codes().keys() - RELAY_REFUSALS.keys()


def test_one_place_builds_every_protocol_error():
    elsewhere = sorted(place for place, node in _reaching_nodes(without=())
                       if isinstance(node, ast.Call) and _name(node.func) == 'MCPError'
                       and not place.startswith(_PROTOCOL_ERRORS))
    assert not elsewhere, f'build these with protocol_error, which adds the code and the next step: {elsewhere}'


def _retry_answer(node):
    """What one node says about retrying the failure whose codes it holds, or None when it says nothing."""
    if isinstance(node, ast.Call):
        return next((keyword.value for keyword in node.keywords if keyword.arg == 'retryable'), None)
    if isinstance(node, ast.Dict):
        return next((value for key, value in zip(node.keys, node.values, strict=True)
                     if getattr(key, 'value', None) == 'retryable'), None)
    if isinstance(node, ast.ClassDef):
        return next((line.value for line in node.body if isinstance(line, ast.Assign)
                     and any(_name(target) == 'retryable' for target in line.targets)), None)
    return None


def _codes_of(node) -> list[str]:
    """The codes a retry answer is about; an exception class declares its own beside it."""
    return [code for line in node.body for code in _codes(line)] if isinstance(node, ast.ClassDef) else _codes(node)


def test_no_place_contradicts_the_recorded_answer_on_retrying():
    """The CLI and the HTTP API read an answer beside the code, where the table does not reach."""
    stated = [(place, code, answer.value) for place, node in _reaching_nodes(without=())
              if isinstance(answer := _retry_answer(node), ast.Constant)
              for code in _codes_of(node) if code in failure_codes()]
    assert len({place for place, _code, _answer in stated}) > 10
    wrong = [entry for entry in stated if entry[2] is not next_step(entry[1]).retryable]
    assert not wrong, f'a failure answers otherwise than server/refusals.py whether a retry can work: {wrong}'


def test_a_tool_leaves_the_answer_on_retrying_to_the_table():
    """Two tools once answered differently for one code, each from its own list of codes."""
    decides = {place.partition(':')[0] for place, node in _reaching_nodes()
               if place.startswith(('server/reads/', 'server/tools/', 'server/packet', 'server/mutations.py'))
               and isinstance(node, ast.Call) and _name(node.func) != 'retry_read'
               and not isinstance(_retry_answer(node), ast.Constant | None)}
    assert decides == _KNOWS_BETTER.keys()


def test_a_place_that_names_who_acts_also_says_whether_a_retry_can_work():
    """Else the operator's step could stand beside the retry its code usually means."""
    silent = [place for place, node in _reaching_nodes() if isinstance(node, ast.Call)
              and 'by' in (stated := {keyword.arg for keyword in node.keywords}) and 'retryable' not in stated]
    assert not silent, f'a reply names who acts but not whether a retry can work: {silent}'


def test_every_invalid_request_names_the_argument_it_is_about():
    unnamed = sorted(place for place, node in _reaching_nodes()
                     if isinstance(node, ast.Call) and 'invalid_request' in _codes(node)
                     and 'field' not in {keyword.arg for keyword in node.keywords})
    assert not unnamed, f'an invalid_request built without field=: {unnamed}'


def _assigned(node):
    """The names an assignment binds, with tuple targets unpacked."""
    found = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
    for target in found:
        yield from (target.elts if isinstance(target, ast.Tuple) else [target])


def _field_carriers() -> set[str]:
    """The exception classes, with their subclasses, whose instances can name the argument at fault."""
    bases, carriers = {}, set()
    for _place, node in _reaching_nodes():
        if isinstance(node, ast.ClassDef):
            bases[node.name] = {_name(base) for base in node.bases}
            if any(isinstance(target, ast.Attribute) and target.attr == 'field' and _name(target.value) == 'self'
                   for inner in ast.walk(node) for target in _assigned(inner)):
                carriers.add(node.name)
    while grown := {name for name, parents in bases.items() if name not in carriers and parents & carriers}:
        carriers |= grown
    return carriers


def test_a_handler_that_passes_on_a_failure_code_passes_on_its_field():
    # failed_from takes the exception itself and carries its field.
    carriers, dropped = _field_carriers(), []
    for place, node in _reaching_nodes():
        if not isinstance(node, ast.ExceptHandler) or node.name is None or node.type is None:
            continue
        caught = {_name(kind) for kind in (node.type.elts if isinstance(node.type, ast.Tuple) else [node.type])}
        if not caught & carriers:
            continue
        inner = [sub for statement in node.body for sub in ast.walk(statement)]
        # A code read only to decide, as in a comparison, passes nothing on: such a handler re-raises its own error.
        compared = {id(part) for sub in inner if isinstance(sub, ast.Compare) for part in ast.walk(sub)}
        read = {sub.attr for sub in inner if isinstance(sub, ast.Attribute) and _name(sub.value) == node.name
                and id(sub) not in compared}
        # A handler for several kinds may look the field up, since not every kind it catches carries one.
        read |= {'field' for sub in inner if isinstance(sub, ast.Call) and _name(sub.func) == 'getattr'
                 and len(sub.args) > 1 and _name(sub.args[0]) == node.name
                 and getattr(sub.args[1], 'value', None) == 'field'}
        passed = any(isinstance(sub, ast.Call) and _name(sub.func) == 'failed_from'
                     and any(_name(argument) == node.name for argument in sub.args) for sub in inner)
        if 'code' in read and 'field' not in read and not passed:
            dropped.append(place)
    assert not dropped, f'a handler passes on a code but drops the argument it names: {dropped}'
