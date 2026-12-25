"""Daecore reads the date and time in one place: ``daecore.time_utils.utc_now``.

A test or a replay that sets that function sets the dates and times Daecore records, such as when a
memory was saved, a passage first indexed or a lock taken. A module that read the system clock itself,
with ``datetime.now`` or a ``time.gmtime()`` of the present moment, would keep the real time beside it.

Two places read the system clock on purpose. The TLS certificate's validity window is checked by the
TLS stack against the operating system's clock. The relay (``relay_support`` and the ``relay.py`` built
from it) runs in its own process and may import only the standard library.

Seconds read with ``time.time()`` are outside this test. Durations and timeouts read
``time.monotonic`` or ``time.perf_counter``.

Tests and tools set that function only through ``tests/_helpers/clock.py``. A module first imported while it
is replaced keeps the replacement, so one that never ends would date what later tests in the process do.
"""
from __future__ import annotations

import ast
from datetime import UTC, datetime
from pathlib import Path

from daecore import time_utils
from tests._helpers.clock import fixed_clock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src' / 'daecore'
OWNER = SRC / 'time_utils.py'
SYSTEM_CLOCK = {SRC / 'daemon' / 'tls.py'}
STANDALONE = {SRC / 'relay.py', *(SRC / 'relay_support').rglob('*.py')}


def _clock_reads(path: Path) -> list[int]:
    """Lines that read the present date or time from the system, however the module spelled it."""
    lines = []
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        owner = node.func.value
        name = owner.attr if isinstance(owner, ast.Attribute) else getattr(owner, 'id', None)
        if (name in {'datetime', 'date'} and node.func.attr in {'now', 'utcnow', 'today'}
                or name == 'time' and node.func.attr in {'gmtime', 'localtime'} and not node.args):
            lines.append(node.lineno)
    return lines


def test_only_the_time_owner_reads_the_system_clock():
    readers = {
        str(path.relative_to(SRC)): lines
        for path in sorted(SRC.rglob('*.py'))
        if path != OWNER and path not in STANDALONE and (lines := _clock_reads(path))
    }
    assert readers == {str(path.relative_to(SRC)): _clock_reads(path) for path in SYSTEM_CLOCK}, (
        'read the time with daecore.time_utils.utc_now(), so a clock set for a test or a replay reaches it')


def test_the_scan_sees_every_spelling_of_the_system_clock(tmp_path):
    sample = tmp_path / 'sample.py'
    sample.write_text(
        'import datetime\nimport datetime as _dt\nimport time\nfrom datetime import UTC, date\n'
        'datetime.datetime.now(datetime.UTC)\n_dt.datetime.now(_dt.UTC)\nfrom datetime import datetime\n'
        'datetime.now(UTC)\ndatetime.now(tz=UTC)\nutc_now()\n'
        'datetime.utcnow()\ndate.today()\ntime.gmtime()\ntime.gmtime(0)\ntime.localtime()\n',
        encoding='utf-8')
    assert _clock_reads(sample) == [5, 6, 8, 9, 11, 12, 13, 15]


def _clock_replacements(path: Path) -> list[int]:
    """Lines that replace ``time_utils.utc_now``: by name, by dotted path, in a loop over modules or by assignment."""
    text = path.read_text(encoding='utf-8')
    if 'utc_now' not in text:
        return []
    nodes = list(ast.walk(ast.parse(text)))

    def name(node: ast.AST) -> str | None:
        return node.attr if isinstance(node, ast.Attribute) else getattr(node, 'id', None)

    owners = {'time_utils'} | {
        name(node.target) for node in nodes
        if isinstance(node, ast.For) and any(name(item) == 'time_utils' for item in getattr(node.iter, 'elts', ()))}
    lines = []
    for node in nodes:
        if isinstance(node, ast.Call) and node.args:
            values = [getattr(argument, 'value', None) for argument in node.args[:2]]
            if values[0] == 'daecore.time_utils.utc_now' or values[1:] == ['utc_now'] and name(node.args[0]) in owners:
                lines.append(node.lineno)
        elif isinstance(node, ast.Assign):
            lines += [target.lineno for target in node.targets
                      if isinstance(target, ast.Attribute) and target.attr == 'utc_now' and name(target.value) in owners]
    return sorted(lines)


def test_tests_and_tools_set_the_clock_only_through_the_helper_that_ends_it():
    helper = ROOT / 'tests' / '_helpers' / 'clock.py'
    replaced = {
        path.relative_to(ROOT).as_posix(): lines
        for folder in ('tests', 'tools') for path in sorted((ROOT / folder).rglob('*.py'))
        if (lines := _clock_replacements(path))
    }
    assert replaced.pop(helper.relative_to(ROOT).as_posix(), None), 'the scan no longer sees the helper itself'
    assert not replaced, (
        f'set the date with the set_clock fixture, or fixed_clock from tests/_helpers/clock.py, not in {replaced}')


def test_the_scan_sees_every_way_to_replace_the_clock(tmp_path):
    sample = tmp_path / 'sample.py'
    sample.write_text(
        "monkeypatch.setattr(time_utils, 'utc_now', fake)\nmonkeypatch.setattr('daecore.time_utils.utc_now', fake)\n"
        "patch.object(daecore.time_utils, 'utc_now', fake)\npatch('daecore.time_utils.utc_now', fake)\n"
        "time_utils.utc_now = fake\nfor module in (time_utils, resources):\n    monkeypatch.setattr(module, 'utc_now', fake)\n"
        "monkeypatch.setattr(schema, 'utc_now', fake)\nmonkeypatch.setattr(time_utils, 'calendar', fake)\n",
        encoding='utf-8')
    assert _clock_replacements(sample) == [1, 2, 3, 4, 5, 7]


def test_a_clock_kept_from_a_test_reads_the_real_time_once_that_test_ends():
    first, second = datetime(2026, 1, 2, tzinfo=UTC), datetime(2026, 3, 4, tzinfo=UTC)
    with fixed_clock(first):
        kept = time_utils.utc_now
        with fixed_clock(second):
            assert (time_utils.utc_now(), kept()) == (second, first)
        assert time_utils.utc_now() == first
    with fixed_clock(second):
        assert abs((kept() - datetime.now(UTC)).total_seconds()) < 60
