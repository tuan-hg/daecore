"""Private-name reach ratchet: where tests cross a module's interface.

For every source module, ``_baselines/private_reach.json`` records the
behaviour-level private names (callables, state slots, types; uppercase
constants excluded) that test files patch, import, or read as attributes,
resolved through scoped import aliases. Such reach couples a test to internal
arrangement, so the record may only shrink as tests move to module interfaces.
This measures coupling, not fault detection: a removed test still needs proof
that its behavior and failure oracles survive at the replacement interface.

The ratchet: the current census must equal the baseline. A new private name
reached from tests, or a new module reached at all, fails; names that are no
longer reached must leave the baseline in the same change. Regenerate with

    python -m tests.architecture.test_private_reach --write [--rename MAP]

which refuses to grow the baseline; MAP carries module and name moves
(``tests/architecture/_renames.py``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from pkgutil import resolve_name

import pytest

from tests.architecture import _census, _renames

BASELINE_PATH = Path(__file__).parent / '_baselines' / 'private_reach.json'
_USAGE = 'usage: python -m tests.architecture.test_private_reach --write [--rename MAP]'


def _baseline() -> dict[str, list[str]]:
    return json.loads(BASELINE_PATH.read_text(encoding='utf-8'))


Reach = dict[str, dict[str, list[str]]]
"""``{source module: {private name: [test files]}}``, the census shape."""


def _current() -> Reach:
    return _census.private_reach_by_module()


def _flatten(reach: Reach) -> dict[str, list[str]]:
    """The baseline shape: names only, files dropped."""
    return {module: sorted(names) for module, names in reach.items()}


def _cite(reach: Reach, module: str, names: list[str]) -> str:
    return ', '.join(f'{name} ({", ".join(reach[module][name])})' for name in names)


def _diff(current: Reach, baseline: dict[str, list[str]]) -> list[str]:
    problems: list[str] = []
    for module, names in current.items():
        known = set(baseline.get(module, ()))
        gained = sorted(set(names) - known)
        if module not in baseline:
            problems.append(
                f'tests now reach private names of {module}: {_cite(current, module, gained)}'
            )
        elif gained:
            problems.append(f'{module} gained {_cite(current, module, gained)}')
    for module, names in baseline.items():
        live = set(current.get(module, ()))
        if module not in current:
            problems.append(f'{module} is no longer reached; remove it from the baseline')
        elif set(names) - live:
            problems.append(
                f'{module} lost {sorted(set(names) - live)}; shrink the baseline'
            )
    return problems


def test_private_reach_matches_the_baseline():
    baseline = _baseline()
    problems = _diff(_current(), baseline)
    # Matching text in a test and the baseline does not prove the target still exists.
    for module, names in baseline.items():
        for name in names:
            target = f'{module}.{name}'
            try:
                resolve_name(target)
            except (AttributeError, ImportError) as exc:
                problems.append(f'{target} does not resolve: {exc}')
    assert not problems, (
        'private-name reach from tests drifted from '
        f'{BASELINE_PATH.name} (rewrite the test at the interface, or shrink '
        'the baseline with `python -m tests.architecture.test_private_reach '
        '--write`):\n' + '\n'.join(problems)
    )


def test_constants_are_not_counted_as_reach():
    assert not _census._is_constant_name('_read_pidfile')
    assert _census._is_constant_name('_BOOT_LOG_ROTATE_BYTES')
    assert _census._is_constant_name('_WAIT_TIMEOUT')


@pytest.mark.parametrize(("source", "expected"), [
    (
        "from daecore.daemon import runtime as owner\n"
        "def first():\n    from daecore import relay as owner\n    owner._transport()\n"
        "def second():\n    owner._pointer()\n"
        "def fixture_argument(owner):\n    owner._fixture_value()\n",
        {"daecore.relay": ["_transport"], "daecore.daemon.runtime": ["_pointer"]},
    ),
    (
        "from unittest.mock import patch as replace\n"
        "from daecore.daemon import runtime\n"
        "replace('daecore.daemon.runtime._pointer')\n"
        "replace.object(runtime, '_state')\n",
        {"daecore.daemon.runtime": ["_pointer", "_state"]},
    ),
    (
        "from daecore.daemon import runtime as owner\n"
        "class TestOwner:\n    from daecore import relay as owner\n"
        "    owner._transport()\n    def test_method(self):\n        owner._pointer()\n",
        {"daecore.relay": ["_transport"], "daecore.daemon.runtime": ["_pointer"]},
    ),
    (
        "from daecore.daemon import runtime as owner\n"
        "class TestOwner:\n    from daecore import relay as owner\n"
        "    @owner._decorate\n    def test_method(owner=owner._default()):\n"
        "        from daecore import term as owner\n        owner._body()\n",
        {"daecore.relay": ["_decorate", "_default"], "daecore.term": ["_body"]},
    ),
    (
        "import daecore\n"
        "def test_fixture(daecore):\n    daecore._fixture_value()\n",
        {},
    ),
])
def test_private_reach_follows_scoped_import_aliases(tmp_path, monkeypatch, source, expected):
    tests = tmp_path / 'tests'
    tests.mkdir()
    (tests / 'test_subject.py').write_text(source, encoding='utf-8')
    monkeypatch.setattr(_census, 'REPO', tmp_path)

    assert _census.private_reach_by_module() == {
        module: {name: ['tests/test_subject.py'] for name in names}
        for module, names in expected.items()
    }


def write_baseline(renames: _renames.RenameMap = _renames.EMPTY) -> int:
    current = _current()
    flat = _flatten(current)
    if BASELINE_PATH.exists():
        growth = _renames.unaccounted(
            [(module, name) for module, names in _baseline().items() for name in names],
            [(module, name) for module, names in flat.items() for name in names],
            lambda entry: renames.name(*entry),
        )
        if growth:
            print(
                'refusing to grow the baseline; tests reach new private names:\n'
                + '\n'.join(f'{module}.{name}' for module, name in sorted(growth)),
                file=sys.stderr,
            )
            return 1
    BASELINE_PATH.write_text(json.dumps(flat, indent=1) + '\n', encoding='utf-8')
    modules = len(flat)
    names = sum(len(values) for values in flat.values())
    print(f'wrote {BASELINE_PATH} ({modules} modules, {names} private names)')
    return 0


if __name__ == '__main__':
    raise SystemExit(write_baseline(_renames.writer_arguments(sys.argv[1:], _USAGE)))
