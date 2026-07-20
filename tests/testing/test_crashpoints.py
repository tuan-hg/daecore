"""The crashpoint harness itself — inert unless armed, lethal when it is.

Every crash-boundary drill reads its verdict from the child's exit status, so
the harness is the measuring instrument for all of them. Two properties carry
that weight and are pinned here:

  - an unarmed process, and a process armed for some OTHER boundary, must run
    through a crashpoint as if the line were not there. A harness that could
    kill an unarmed process would make the facility unshippable;
  - an armed process must die with no cleanup at all. If ``finally`` blocks,
    ``atexit`` handlers or buffered output survived the call, the drills would
    be observing an orderly abort and would prove nothing about a power cut.

The lethal path is never exercised in-process: ``os._exit`` would take the test
session with it. Each lethal assertion runs a tiny child and reads its exit
status and captured output, which is also the only honest way to observe that
nothing was flushed.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest import mock

import pytest

from daecore import envconf
from daecore.testing.crashpoints import (
    CRASH_EXIT_CODE,
    armed_crashpoint,
    crashpoint,
)

_SRC = str(Path(__file__).resolve().parents[2] / 'src')

# Announces what it was armed for, then walks the boundary names it was given,
# printing after each one it survives. The transcript therefore records exactly
# which crashpoint stopped it.
_WALK_BOUNDARIES = textwrap.dedent(
    """
    import sys

    from daecore.testing.crashpoints import armed_crashpoint, crashpoint

    print('armed=' + repr(armed_crashpoint()), flush=True)
    for name in sys.argv[1:]:
        crashpoint(name)
        print('survived=' + name, flush=True)
    print('reached-end', flush=True)
    """
)

# Surrounds the crashpoint with every cleanup hook a normal interpreter exit
# would run, plus an unflushed write, so their absence is observable.
_CLEANUP_HOOKS = textwrap.dedent(
    """
    import atexit
    import sys
    from pathlib import Path

    from daecore.testing.crashpoints import crashpoint

    trail = Path(sys.argv[1])
    atexit.register(lambda: trail.write_text('atexit-ran', encoding='utf-8'))
    try:
        sys.stdout.write('buffered-output\\n')
        crashpoint('drill-boundary')
    finally:
        trail.write_text('finally-ran', encoding='utf-8')
    """
)


def _run(program: str, *args: str, armed: str | None = None) -> subprocess.CompletedProcess:
    """Run *program* in a child, optionally armed for one boundary."""
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(
        value for value in (_SRC, env.get('PYTHONPATH')) if value
    )
    # Block buffering must stay in force: an unflushed write surviving the
    # crash would otherwise be an artifact of the parent's environment.
    env.pop('PYTHONUNBUFFERED', None)
    if armed is None:
        env.pop('DAECORE_CRASHPOINT', None)
    else:
        env['DAECORE_CRASHPOINT'] = armed
    return subprocess.run(
        [sys.executable, '-c', program, *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


# --- inert unless armed -----------------------------------------------------

def test_unarmed_call_returns_normally_in_process() -> None:
    """A crashpoint in an unarmed process is an ordinary no-op call.

    Behavior: ``crashpoint(name)`` returns ``None`` and the process continues.
    Defect it catches: arming that keys on the variable being *present* rather
    than on the name matching, or a harness that dies whenever any name is
    passed. Why a suite without it misses the defect: every other harness test
    runs in a child, so an in-process regression would only surface as the
    whole session vanishing with an unexplained exit code.
    Killing mutation: ``if name != _ARMED_CRASHPOINT: os._exit(...)`` — this
    test would terminate the pytest process instead of passing.
    """
    assert armed_crashpoint() is None
    assert crashpoint('pointer-replace-mid') is None
    assert crashpoint('activation-marker-published') is None


def test_process_armed_for_another_boundary_walks_through_this_one() -> None:
    """Arming is per-name, not a global switch.

    Behavior: armed for ``bravo``, a call to ``alpha`` returns and the process
    reaches the end. Defect it catches: matching on a prefix, a substring, or
    on truthiness of the variable, any of which would kill a production path
    the drill never meant to interrupt.
    Killing mutation: ``if _ARMED_CRASHPOINT and name in _ARMED_CRASHPOINT``
    (or ``if _ARMED_CRASHPOINT``) — the child would die at ``alpha`` and the
    exit status would be ``CRASH_EXIT_CODE`` instead of 0.
    """
    done = _run(_WALK_BOUNDARIES, 'alpha', 'charlie', armed='drill:bravo')

    assert done.returncode == 0, done.stderr
    assert "armed='bravo'" in done.stdout
    assert 'survived=alpha' in done.stdout
    assert 'survived=charlie' in done.stdout
    assert 'reached-end' in done.stdout


def test_blank_arming_value_leaves_every_boundary_inert() -> None:
    """A whitespace-only setting arms nothing, including an empty name.

    Behavior: with ``DAECORE_CRASHPOINT='   '`` the harness reports itself
    unarmed and a call with the empty name survives. Defect it catches: an
    empty or blank value being stored verbatim so that some future call site
    with an empty name — or a name that strips to empty — becomes armed by
    accident on every machine that exports the variable blank.
    Killing mutation: dropping ``or None`` so the constant becomes ``''``; the
    child would die on ``crashpoint('')`` and return ``CRASH_EXIT_CODE``.
    """
    done = _run(_WALK_BOUNDARIES, '', 'alpha', armed='   ')

    assert done.returncode == 0, done.stderr
    assert 'armed=None' in done.stdout
    assert 'reached-end' in done.stdout


# --- lethal when armed ------------------------------------------------------

def test_armed_boundary_stops_the_process_with_the_reserved_status() -> None:
    """The armed name, and only it, ends the process at that exact line.

    Behavior: armed for ``bravo``, the child survives ``alpha``, dies at
    ``bravo``, and never reaches ``charlie`` or the end. Its status is the
    reserved code, which is what every drill asserts on to tell a boundary
    crash from an unrelated failure.
    Defect it catches: a crashpoint that raises, returns, or exits with a
    generic status — a drill would then read an ordinary build failure as a
    successful crash and its recovery assertions would be meaningless.
    Killing mutation: ``raise SystemExit(1)`` in place of ``os._exit`` — the
    status becomes 1 and ``charlie``/``reached-end`` behaviour changes.
    """
    done = _run(
        _WALK_BOUNDARIES, 'alpha', 'bravo', 'charlie', armed='drill:bravo'
    )

    assert done.returncode == CRASH_EXIT_CODE, done.stderr
    assert 'survived=alpha' in done.stdout
    assert 'survived=bravo' not in done.stdout
    assert 'survived=charlie' not in done.stdout
    assert 'reached-end' not in done.stdout


def test_death_runs_no_cleanup_and_flushes_nothing(tmp_path: Path) -> None:
    """The crash grants no ``finally``, no ``atexit``, and no flush.

    Behavior: the child writes an unflushed line, registers an ``atexit``
    handler and sits inside a ``try/finally`` before hitting the armed
    boundary. After it dies, the trail file was never created and stdout is
    empty. Defect it catches: a softer exit primitive (``sys.exit``, an
    exception, a signal) that unwinds the stack — every drill assertion about
    surviving on-disk state would then be describing an orderly shutdown.
    Killing mutation: ``sys.exit(CRASH_EXIT_CODE)`` in place of ``os._exit``;
    the ``finally`` block and the ``atexit`` handler would both run, the trail
    file would exist, and the buffered line would be flushed.
    """
    trail = tmp_path / 'cleanup-trail'

    done = _run(_CLEANUP_HOOKS, str(trail), armed='drill:drill-boundary')

    assert done.returncode == CRASH_EXIT_CODE, done.stderr
    assert not trail.exists(), (
        f'cleanup ran during the crash: {trail.read_text(encoding="utf-8")!r}'
    )
    assert done.stdout == '', f'buffered output was flushed: {done.stdout!r}'


def test_armed_name_is_reported_verbatim() -> None:
    """The armed boundary is readable, so a drill can prove what it armed.

    Behavior: ``armed_crashpoint()`` returns exactly the configured name.
    Defect it catches: normalisation that silently rewrites the name (case
    folding, separator rewriting), which would make a drill arm one boundary
    and crash at another while still seeing the reserved exit status.
    Killing mutation: ``return _ARMED_CRASHPOINT.lower()`` on a mixed-case
    value, or returning a bool; the printed repr would not match.
    """
    done = _run(_WALK_BOUNDARIES, armed='drill:Pointer-Replace-Mid')

    assert done.returncode == 0, done.stderr
    assert "armed='Pointer-Replace-Mid'" in done.stdout


def test_boundary_name_without_drill_acknowledgement_is_inert() -> None:
    """A copied boundary name cannot arm a normal process accidentally."""
    done = _run(
        _WALK_BOUNDARIES,
        'pointer-replace-mid',
        armed='pointer-replace-mid',
    )

    assert done.returncode == 0, done.stderr
    assert 'armed=None' in done.stdout
    assert 'survived=pointer-replace-mid' in done.stdout


# --- registration -----------------------------------------------------------

def test_arming_variable_is_registered_so_the_env_census_stays_quiet() -> None:
    """``DAECORE_CRASHPOINT`` is a registry entry, not an ad-hoc getenv.

    Behavior: the variable is in the registry, defaults to empty, and does not
    appear in ``unknown_env_vars()`` while set. Defect it catches: reading the
    variable directly from ``os.environ`` and never registering it — the
    doctor's unknown-env-var check would then warn at every operator who has
    it exported, and a typo in the name would be silently ignored.
    Killing mutation: delete the registry entry; the membership assertion
    fails and the census reports it as unknown.
    """
    assert 'DAECORE_CRASHPOINT' in envconf.REGISTRY
    assert envconf.REGISTRY['DAECORE_CRASHPOINT'].default == ''

    with mock.patch.dict(
        os.environ, {'DAECORE_CRASHPOINT': 'pointer-replace-mid'}, clear=False,
    ):
        assert envconf.get('DAECORE_CRASHPOINT') == 'pointer-replace-mid'
        assert 'DAECORE_CRASHPOINT' not in envconf.unknown_env_vars()


# --- cost -------------------------------------------------------------------

@pytest.mark.perf
def test_unarmed_call_costs_no_more_than_a_comparison() -> None:
    """An unarmed call stays in the same order as a bare function call.

    Behavior: the crashpoint costs no more than roughly twice an empty call
    with the same signature. Defect it catches: the arming state creeping back
    onto the hot path — an ``os.environ`` read, an ``envconf.get`` call, or a
    module-attribute lookup per call — which is exactly the regression the
    import-time constant exists to prevent.
    Killing mutation: replace the constant with
    ``os.environ.get('DAECORE_CRASHPOINT')`` inside the function; the ratio
    jumps by an order of magnitude and the bound fails.
    Deliberately generous: the point is to catch a per-call syscall or dict
    walk, not to police interpreter-level jitter, so it never fails on a
    loaded machine.
    """
    import timeit

    def _baseline(name: str) -> None:
        return None

    repeats = 200_000
    bare = min(timeit.repeat(lambda: _baseline('pointer-replace-mid'), number=repeats, repeat=5))
    armed = min(timeit.repeat(lambda: crashpoint('pointer-replace-mid'), number=repeats, repeat=5))

    assert armed < bare * 3.0 + 0.05, (
        f'inert crashpoint cost {armed / repeats * 1e9:.0f} ns/call vs '
        f'{bare / repeats * 1e9:.0f} ns/call for an empty call'
    )
