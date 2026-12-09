"""Daecore reads the date and time in one place: ``daecore.time_utils.utc_now``.

A test or a replay that sets that function sets the dates and times Daecore records, such as when a
memory was saved, a passage first indexed or a lock taken. A module that read the system clock itself,
with ``datetime.now`` or a ``time.gmtime()`` of the present moment, would keep the real time beside it.

Two places read the system clock on purpose. The TLS certificate's validity window is checked by the
TLS stack against the operating system's clock. The relay (``relay_support`` and the ``relay.py`` built
from it) runs in its own process and may import only the standard library.

Seconds read with ``time.time()`` are outside this test. Durations and timeouts read
``time.monotonic`` or ``time.perf_counter``.
"""
from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / 'src' / 'daecore'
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
