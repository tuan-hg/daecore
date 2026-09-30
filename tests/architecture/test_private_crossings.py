"""Private names that source reaches across top-level package seams.

For every source module, ``_baselines/private_crossings.json`` records the
private names that modules in other top-level packages import or read as
attributes, with those consumers and the planned change (``row N``, or
``launch polish`` for the terminal package) that publishes or removes each
crossing. Relative imports count; a private module imported by
name is a module, not a crossing; constants count. Code strings that another
process runs are not crossings (``_import_graph`` records them as cross-runtime
references), which keeps the installed runtime's frozen probe spelling of
``daecore.config._load_daemon_config`` out of this record.

The ratchet: the census must equal the baseline. A new crossing or consumer
fails; a crossing or consumer that went away must leave the baseline in the
same change. A change is done when ``--row "row N"`` lists nothing. Regenerate with

    python -m tests.architecture.test_private_crossings --write [--rename MAP]

which refuses to grow the baseline and keeps each crossing's owner; entries a
map merges must share one.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tests.architecture import _census, _renames

BASELINE_PATH = Path(__file__).parent / '_baselines' / 'private_crossings.json'
OWNERS = frozenset({f'row {number}' for number in range(1, 11)} | {'launch polish'})
_USAGE = (
    'usage: python -m tests.architecture.test_private_crossings '
    '--write [--rename MAP] | --row "row N"'
)

Baseline = dict[str, dict[str, dict[str, object]]]
"""``{owner module: {private name: {"row": owner, "consumers": [modules]}}}``."""


def _baseline() -> Baseline:
    return json.loads(BASELINE_PATH.read_text(encoding='utf-8'))


def _diff(current: dict[str, dict[str, list[str]]], baseline: Baseline) -> list[str]:
    problems: list[str] = []
    for owner, names in current.items():
        for name, consumers in names.items():
            recorded = baseline.get(owner, {}).get(name)
            if recorded is None:
                problems.append(f'new crossing {owner}.{name} from {consumers}')
                continue
            gained = sorted(set(consumers) - set(recorded['consumers']))
            if gained:
                problems.append(f'{owner}.{name} gained consumers {gained}')
    for owner, names in baseline.items():
        for name, recorded in names.items():
            live = set(current.get(owner, {}).get(name, ()))
            lost = sorted(set(recorded['consumers']) - live)
            if not live:
                problems.append(f'{owner}.{name} no longer crosses; remove it from the baseline')
            elif lost:
                problems.append(f'{owner}.{name} lost consumers {lost}; shrink the baseline')
    return problems


def test_private_crossings_match_the_baseline():
    problems = _diff(_census.private_crossings_by_owner(), _baseline())
    assert not problems, (
        f'private-name crossings drifted from {BASELINE_PATH.name} (publish the '
        'name at its owner, or shrink the baseline with `python -m '
        'tests.architecture.test_private_crossings --write`):\n' + '\n'.join(problems)
    )


def test_every_crossing_has_an_owning_row():
    unowned = sorted(
        f'{owner}.{name}: {recorded.get("row")!r}'
        for owner, names in _baseline().items()
        for name, recorded in names.items()
        if recorded.get('row') not in OWNERS
    )
    assert not unowned, f'crossings need an owning row among {sorted(OWNERS)}: {unowned}'


@pytest.mark.parametrize(('files', 'expected'), [
    (
        {'store/__init__.py': '', 'store/core.py': 'def _hidden():\n    pass\n',
         'user/__init__.py': '', 'user/reader.py': 'from ..store.core import _hidden\n'},
        {'daecore.store.core': {'_hidden': ['daecore.user.reader']}},
    ),
    (
        {'store/__init__.py': '', 'store/core.py': '_LIMIT = 3\n',
         'user/__init__.py': '', 'user/reader.py': 'from daecore.store import core\nx = core._LIMIT\n'},
        {'daecore.store.core': {'_LIMIT': ['daecore.user.reader']}},
    ),
    (
        {'store/__init__.py': '', 'store/core.py': 'def _hidden():\n    pass\n',
         'store/peer.py': 'from .core import _hidden\n'},
        {},
    ),
    (
        {'_leaf.py': '', 'user/__init__.py': '', 'user/reader.py': 'from daecore import _leaf\n'},
        {},
    ),
])
def test_crossings_resolve_relative_imports_and_skip_modules(tmp_path, monkeypatch, files, expected):
    src = tmp_path / 'daecore'
    paths = []
    for relative, body in {'__init__.py': '', **files}.items():
        path = src / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding='utf-8')
        paths.append(path)
    monkeypatch.setattr(_census, 'SRC', src)
    monkeypatch.setattr(_census, 'source_python_files', lambda: sorted(paths))

    assert _census.private_crossings_by_owner() == expected


def _rows(baseline: Baseline, renames: _renames.RenameMap) -> dict[tuple[str, str], set[str]]:
    """The owners each crossing may carry after the map; a merge unites them."""
    rows: dict[tuple[str, str], set[str]] = {}
    for owner, names in baseline.items():
        for name, recorded in names.items():
            for spelling in renames.name(owner, name):
                rows.setdefault(spelling, set()).add(recorded['row'])
    return rows


def write_baseline(renames: _renames.RenameMap = _renames.EMPTY) -> int:
    current = _census.private_crossings_by_owner()
    baseline = _baseline()
    growth = _renames.unaccounted(
        [
            (owner, name, consumer)
            for owner, names in baseline.items()
            for name, recorded in names.items()
            for consumer in recorded['consumers']
        ],
        [
            (owner, name, consumer)
            for owner, names in current.items()
            for name, consumers in names.items()
            for consumer in consumers
        ],
        lambda entry: (
            (new_owner, new_name, new_consumer)
            for new_owner, new_name in renames.name(entry[0], entry[1])
            for new_consumer in renames.module(entry[2])
        ),
    )
    if growth:
        print(
            'refusing to grow the baseline; new crossings or consumers:\n'
            + '\n'.join(f'{owner}.{name} <- {consumer}' for owner, name, consumer in sorted(growth)),
            file=sys.stderr,
        )
        return 1
    rows = _rows(baseline, renames)
    conflicts = sorted(
        f'{owner}.{name}: {sorted(rows[owner, name])}'
        for owner, names in current.items()
        for name in names
        if len(rows[owner, name]) > 1
    )
    if conflicts:
        print(
            'merged crossings carry different rows; give each one owner in the '
            'baseline first:\n' + '\n'.join(conflicts),
            file=sys.stderr,
        )
        return 1
    written = {
        owner: {
            name: {'row': next(iter(rows[owner, name])), 'consumers': consumers}
            for name, consumers in names.items()
        }
        for owner, names in current.items()
    }
    BASELINE_PATH.write_text(json.dumps(written, indent=1) + '\n', encoding='utf-8')
    crossings = sum(len(names) for names in written.values())
    print(f'wrote {BASELINE_PATH} ({crossings} crossings)')
    return 0


def list_row(row: str) -> int:
    remaining = sorted(
        f'{owner}.{name} <- {", ".join(entry["consumers"])}'
        for owner, names in _baseline().items()
        for name, entry in names.items()
        if entry['row'] == row
    )
    print('\n'.join(remaining) if remaining else f'{row}: no crossings remain')
    return 0


if __name__ == '__main__':
    arguments = sys.argv[1:]
    if len(arguments) == 2 and arguments[0] == '--row':
        raise SystemExit(list_row(arguments[1]))
    raise SystemExit(write_baseline(_renames.writer_arguments(arguments, _USAGE)))
