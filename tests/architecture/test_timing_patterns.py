"""Timing-pattern ratchet: three ways a test passes on a fast machine and fails on a slow one.

``_baselines/timing_patterns.json`` records, per test file, how often each
pattern occurs. The record may only shrink.

``wall-clock bound``
    An assertion that elapsed time stays below a bound. A loaded machine takes
    longer for reasons the test does not measure. Count the work, or run the
    code on a clock the test controls. The ``perf`` mark is no exemption: a
    hosted runner is slow enough to break a bound that holds on a developer
    machine with nothing else running. A timeout on a wait for an event, a
    reading compared with a deadline taken from the same clock, is not this
    pattern: a wait must end somewhere.

``process list``
    ``psutil.pid_exists``, or an assertion that a process is not
    ``is_running()``, to tell whether a process ended. Windows can still
    list a process for a moment after its exit was observed. Read the exit from
    the process's own handle: ``Popen.returncode``, ``psutil.wait_procs``.

``launcher kill``
    ``kill()`` on a child started with ``sys.executable``. In a Windows virtual
    environment that is a launcher, and the interpreter it started outlives it
    for a moment, still holding its locks. Use
    ``tests._helpers.processes.kill_process_tree``.

The scan reads one file at a time. A time is a clock reading, arithmetic on
times, a collection of them, or a function of the same file that returns one; a
reading passed into another call does not make its result a time. So a time
kept inside another object, such as a request budget's remaining allowance, is
out of its view. The ratchet:
the current count must equal the baseline. Regenerate with

    python -m tests.architecture.test_timing_patterns --write

which refuses to raise a count or add a file.
"""
from __future__ import annotations

import ast
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
BASELINE_PATH = Path(__file__).parent / '_baselines' / 'timing_patterns.json'
_USAGE = 'usage: python -m tests.architecture.test_timing_patterns --write'
_CLOCKS = frozenset({'perf_counter', 'monotonic', 'time', 'perf_counter_ns', 'monotonic_ns', 'time_ns',
                     'process_time', 'thread_time'})
_UPPER_BOUND = {ast.Lt: 'left', ast.LtE: 'left', ast.Gt: 'right', ast.GtE: 'right'}
# Calls whose result is a time when an argument is one.
_KEEPS_TIME = frozenset({'abs', 'round', 'min', 'max', 'sum', 'sorted', 'float', 'int',
                         'statistics.mean', 'statistics.fmean', 'statistics.median'})


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return '.'.join(reversed([*parts, node.id])) if isinstance(node, ast.Name) else ''


def _holds_time(node: ast.AST, timed: set[str]) -> bool:
    """Whether the expression's value is a time: a clock reading, a name or same-file function in ``timed``,
    arithmetic on a time, or a collection of times."""
    if isinstance(node, ast.Name):
        return node.id in timed
    if isinstance(node, ast.Call):
        name = _dotted(node.func)
        if name in ('perf_counter', 'monotonic') or (name.startswith('time.') and name[5:] in _CLOCKS):
            return True
        return name in timed or (name in _KEEPS_TIME and any(_holds_time(arg, timed) for arg in node.args))
    if isinstance(node, ast.BinOp):
        return _holds_time(node.left, timed) or _holds_time(node.right, timed)
    if isinstance(node, ast.UnaryOp):
        return _holds_time(node.operand, timed)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return any(_holds_time(element, timed) for element in node.elts)
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        return _holds_time(node.elt, timed)
    if isinstance(node, ast.Subscript):
        return _holds_time(node.value, timed)
    return False


def _timed_names(function: ast.AST, timed: set[str]) -> set[str]:
    timed = set(timed)
    while True:
        found = {target.id for target, value in _assigned(function)
                 if isinstance(target, ast.Name) and _holds_time(value, timed)}
        if found <= timed:
            return timed
        timed |= found


def _timers(functions: list[ast.AST]) -> set[str]:
    """The file's functions that return a measured time."""
    return {function.name for function in functions
            if any(isinstance(node, ast.Return) and node.value is not None
                   and _holds_time(node.value, _timed_names(function, set()))
                   for node in ast.walk(function))}


def _assigned(function: ast.AST):
    for node in ast.walk(function):
        if isinstance(node, ast.Assign):
            yield from ((target, node.value) for target in node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and node.value is not None:
            yield node.target, node.value
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            yield node.optional_vars, node.context_expr


def _wall_clock_bounds(function: ast.AST, timers: set[str]) -> int:
    timed = _timed_names(function, timers)
    count = 0
    for node in ast.walk(function):
        if not isinstance(node, ast.Assert):
            continue
        for compare in (inner for inner in ast.walk(node.test) if isinstance(inner, ast.Compare)):
            sides = [compare.left, *compare.comparators]
            for operator, left, right in zip(compare.ops, sides, sides[1:], strict=False):
                side = _UPPER_BOUND.get(type(operator))
                elapsed, bound = (left, right) if side == 'left' else (right, left)
                if side and _holds_time(elapsed, timed) and not _holds_time(bound, timed):
                    count += 1
    return count


def _starts_the_launcher(node: ast.AST) -> bool:
    return isinstance(node, (ast.List, ast.Tuple)) and bool(node.elts) and _dotted(node.elts[0]) == 'sys.executable'


def _launcher_kills(function: ast.AST) -> int:
    assigned = list(_assigned(function))
    commands = {target.id for target, value in assigned if isinstance(target, ast.Name) and _starts_the_launcher(value)}
    children = set()
    for target, value in assigned:
        if (isinstance(target, ast.Name) and isinstance(value, ast.Call) and _dotted(value.func).endswith('Popen')
                and value.args and (_starts_the_launcher(value.args[0])
                                    or isinstance(value.args[0], ast.Name) and value.args[0].id in commands)):
            children.add(target.id)
    return sum(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'kill'
               and isinstance(node.func.value, ast.Name) and node.func.value.id in children
               for node in ast.walk(function))


def _process_list_checks(tree: ast.AST) -> int:
    """Calls of ``psutil.pid_exists``, and assertions that a ``psutil`` process is ``not`` running."""
    modules, names = set(), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.asname or alias.name for alias in node.names if alias.name == 'psutil'}
        elif isinstance(node, ast.ImportFrom) and node.module == 'psutil':
            names |= {alias.asname or alias.name: alias.name for alias in node.names}
    lookups = sum(isinstance(node, ast.Call) and (
        isinstance(node.func, ast.Name) and names.get(node.func.id) == 'pid_exists'
        or isinstance(node.func, ast.Attribute) and node.func.attr == 'pid_exists'
        and isinstance(node.func.value, ast.Name) and node.func.value.id in modules)
        for node in ast.walk(tree))
    claims = (node.test for node in ast.walk(tree) if (modules or names) and isinstance(node, ast.Assert))
    return lookups + sum(
        isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Call)
        and isinstance(node.operand.func, ast.Attribute) and node.operand.func.attr == 'is_running'
        for claim in claims for node in ast.walk(claim))


def _outer_functions(body: list[ast.stmt]):
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node
        elif isinstance(node, ast.ClassDef):
            yield from _outer_functions(node.body)


def patterns(source: str) -> Counter:
    """How often each pattern occurs in one test file's text."""
    tree = ast.parse(source)
    functions = list(_outer_functions(tree.body))
    timers = _timers(functions)
    found = Counter()
    found['process list'] = _process_list_checks(tree)
    for function in functions:
        found['wall-clock bound'] += _wall_clock_bounds(function, timers)
        found['launcher kill'] += _launcher_kills(function)
    return +found


def _current() -> dict[str, dict[str, int]]:
    census = {}
    for path in sorted((REPO / 'tests').rglob('*.py')):
        if '__pycache__' in path.parts:
            continue
        found = patterns(path.read_text(encoding='utf-8'))
        if found:
            census[path.relative_to(REPO).as_posix()] = dict(sorted(found.items()))
    return census


def _baseline() -> dict[str, dict[str, int]]:
    return json.loads(BASELINE_PATH.read_text(encoding='utf-8'))


def _growth(current: dict, baseline: dict) -> list[str]:
    return [f'{path}: {name} {baseline.get(path, {}).get(name, 0)} -> {count}'
            for path, found in current.items() for name, count in found.items()
            if count > baseline.get(path, {}).get(name, 0)]


def test_timing_patterns_match_the_baseline():
    current, baseline = _current(), _baseline()
    grown = _growth(current, baseline)
    assert not grown, ('a test gained a pattern that fails on a slow machine (this module names each and its '
                       f'replacement): {grown}')
    assert current == baseline, ('a recorded pattern is gone; shrink the baseline with '
                                 '`python -m tests.architecture.test_timing_patterns --write`')


@pytest.mark.parametrize(('source', 'expected'), [
    ('import time\ndef test_a():\n    started = time.perf_counter()\n    work()\n'
     '    assert time.perf_counter() - started < 1.0\n', {'wall-clock bound': 1}),
    ('import time\ndef test_a():\n    started = time.monotonic()\n    work()\n'
     '    elapsed = time.monotonic() - started\n    assert done and 2.0 >= elapsed\n', {'wall-clock bound': 1}),
    # Running alone in the perf phase does not make a hosted machine fast.
    ('import time, pytest\n@pytest.mark.perf\ndef test_a():\n    started = time.perf_counter()\n'
     '    assert time.perf_counter() - started < 1.0\n', {'wall-clock bound': 1}),
    # A time measured by a helper of the same file is still a time.
    ('import time\ndef _seconds(size):\n    started = time.thread_time()\n    work(size)\n'
     '    return time.thread_time() - started\n'
     'def test_a():\n    assert _seconds(8000) / _seconds(2000) < 8\n', {'wall-clock bound': 1}),
    # Order of two readings, a lower bound, and a deadline loop are not upper bounds on elapsed time.
    ('import time\ndef test_a():\n    first = time.monotonic()\n    second = time.monotonic()\n'
     '    assert first <= second\n    assert second - first >= 0\n    deadline = first + 5\n'
     '    while time.monotonic() < deadline:\n        pass\n', {}),
    # Times kept in a list and compared through min and max are still times.
    ('import time\ndef test_a():\n    times = [time.perf_counter() for _ in range(3)]\n'
     '    assert max(times) - min(times) < 1\n', {'wall-clock bound': 1}),
    # A clock reading passed into another call does not make that call's result a time.
    ('import json, time\ndef test_a(result):\n    sized = result.serialize(time.perf_counter() - 5)\n'
     '    wire = json.dumps(sized)\n    assert len(wire) <= 1000\n', {}),
    # A timeout on a wait for an event: a wait must end somewhere.
    ('import time\ndef test_a(waiting):\n    deadline = time.monotonic() + 15\n    while waiting():\n'
     '        assert time.monotonic() < deadline, "outlived"\n        time.sleep(0.05)\n', {}),
    ('import psutil\ndef test_a(pid):\n    assert not psutil.pid_exists(pid)\n', {'process list': 1}),
    ('from psutil import pid_exists\ndef test_a(pid):\n    assert not pid_exists(pid)\n', {'process list': 1}),
    ('def test_a(platform):\n    assert not platform.pid_exists(1)\n', {}),
    ('import psutil\ndef test_a(child, others):\n    child.wait()\n    assert done and not child.is_running()\n'
     '    assert all(not other.is_running() for other in others)\n', {'process list': 2}),
    ('def test_a(pid):\n    from psutil import Process\n    assert not Process(pid).is_running()\n', {'process list': 1}),
    # Still running, cleanup after a test and another object's method of that name are sound.
    ('import psutil\ndef test_a(child):\n    assert child.is_running()\n    if child.is_running():\n'
     '        child.kill()\n    while not child.is_running():\n        pass\n', {}),
    ('def test_a(service):\n    assert not service.is_running()\n', {}),
    ('import subprocess, sys\ndef test_a():\n'
     '    with subprocess.Popen([sys.executable, "-c", "pass"]) as child:\n        child.kill()\n'
     '    other = subprocess.Popen([sys.executable])\n    other.kill()\n', {'launcher kill': 2}),
    ('import subprocess, sys\ndef test_a():\n    command = [sys.executable, "-c", "pass"]\n'
     '    child = subprocess.Popen(command)\n    child.kill()\n', {'launcher kill': 1}),
    # The interpreter itself, and the helper that follows the launcher to it, are sound.
    ('import subprocess, sys\ndef test_a():\n    child = subprocess.Popen([sys._base_executable])\n    child.kill()\n'
     '    owned = subprocess.Popen([sys.executable])\n    kill_process_tree(owned)\n', {}),
])
def test_the_scan_names_each_pattern_and_leaves_sound_code_alone(source, expected):
    assert dict(patterns(source)) == expected


def write_baseline() -> int:
    current, baseline = _current(), _baseline() if BASELINE_PATH.is_file() else None
    if baseline is not None and (grown := _growth(current, baseline)):
        print('refusing to grow the baseline:\n  ' + '\n  '.join(grown), file=sys.stderr)
        return 1
    BASELINE_PATH.write_bytes((json.dumps(current, indent=1) + '\n').encode('utf-8'))
    print(f'wrote {BASELINE_PATH} ({sum(sum(found.values()) for found in current.values())} recorded patterns)')
    return 0


if __name__ == '__main__':
    if sys.argv[1:] != ['--write']:
        raise SystemExit(_USAGE)
    raise SystemExit(write_baseline())
