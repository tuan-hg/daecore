"""File ratchet for the package pairs joined only by deferred imports.

The module-level layering guard (``tests/architecture/test_layering.py``)
sees only module-level imports. An import inside a function from package A
into package B, where some path of imports leads from B back to A, closes a
loop that guard cannot see: the lazy spelling hides the dependency.
``test_import_loops.py`` holds every such pair to an approved list with a
reason. This guard holds each pair to the source files that carry it, recorded
in ``_baselines/deferred_pair_files.json``, so an approved pair cannot spread
to more files unnoticed.

The registered string routes (``_import_graph``) count as well: the recovery
registry loads its adapters at call time, so its routes are deferred imports.

The ratchet: the current census must equal the baseline. A new pair, or an
existing pair gaining a file, is an architecture change that needs its own
decision, made by editing the baseline by hand; a pair or file that disappears
must be removed from the baseline in the same change so the record cannot
drift into aspiration. Regenerate with

    python -m tests.architecture.test_import_edges --write [--rename MAP]

which refuses to grow the baseline. MAP (``tests/architecture/_renames.py``)
moves files and pairs: a moved file carries its pair to its new package, and a
``pairs`` entry renames the target side.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from tests.architecture import _import_graph, _renames

BASELINE_PATH = Path(__file__).parent / '_baselines' / 'deferred_pair_files.json'
_USAGE = 'usage: python -m tests.architecture.test_import_edges --write [--rename MAP]'
_SOURCE_PREFIX = 'src/daecore/'


def _baseline() -> dict[str, list[str]]:
    return json.loads(BASELINE_PATH.read_text(encoding='utf-8'))


def _diff(current: dict[str, list[str]], baseline: dict[str, list[str]]) -> list[str]:
    problems: list[str] = []
    for pair, files in current.items():
        known = set(baseline.get(pair, ()))
        if pair not in baseline:
            problems.append(f'new deferred pair {pair} via {files}')
        elif set(files) - known:
            problems.append(f'{pair} gained files {sorted(set(files) - known)}')
    for pair, files in baseline.items():
        live = set(current.get(pair, ()))
        if pair not in current:
            problems.append(f'{pair} no longer exists; remove it from the baseline')
        elif set(files) - live:
            problems.append(
                f'{pair} lost files {sorted(set(files) - live)}; shrink the baseline'
            )
    return problems


def test_deferred_pair_files_match_the_baseline():
    problems = _diff(_import_graph.deferred_package_loop_files(), _baseline())
    assert not problems, (
        'the files that carry deferred package pairs drifted from '
        f'{BASELINE_PATH.name}:\n' + '\n'.join(problems)
    )


def test_a_new_file_or_pair_is_reported_and_so_is_one_that_left():
    recorded = {'daemon->inference': ['daemon/labeler.py', 'daemon/status.py'], 'sync->server': ['sync/catchup.py']}
    current = {'daemon->inference': ['daemon/labeler.py', 'daemon/tls.py'], 'memory->daemon': ['memory/forget.py']}

    assert _diff(current, recorded) == [
        "daemon->inference gained files ['daemon/tls.py']",
        "new deferred pair memory->daemon via ['memory/forget.py']",
        "daemon->inference lost files ['daemon/status.py']; shrink the baseline",
        'sync->server no longer exists; remove it from the baseline',
    ]


def _entries(pairs: dict[str, list[str]]) -> list[tuple[str, str]]:
    return [(pair, file) for pair, files in pairs.items() for file in files]


def _spellings(entry: tuple[str, str], renames: _renames.RenameMap):
    """A recorded ``(pair, file)`` after the map: a moved file carries its pair
    to its new package, and a ``pairs`` entry renames the target side."""
    pair, file = entry
    for new_pair in renames.pair(pair):
        target = new_pair.partition('->')[2]
        for new_file in renames.file(_SOURCE_PREFIX + file):
            relative = new_file.removeprefix(_SOURCE_PREFIX)
            yield f'{_import_graph.unit_of_file(relative)}->{target}', relative


def write_baseline(renames: _renames.RenameMap = _renames.EMPTY) -> int:
    current = _import_graph.deferred_package_loop_files()
    if BASELINE_PATH.exists():
        growth = _renames.unaccounted(
            _entries(_baseline()), _entries(current),
            lambda entry: _spellings(entry, renames),
        )
        if growth:
            print(
                'refusing to grow the baseline; new deferred pairs or files:\n'
                + '\n'.join(f'{pair} via {file}' for pair, file in sorted(growth)),
                file=sys.stderr,
            )
            return 1
    BASELINE_PATH.write_text(json.dumps(current, indent=1) + '\n', encoding='utf-8')
    print(f'wrote {BASELINE_PATH} ({len(current)} deferred pairs, {len(_entries(current))} files)')
    return 0


if __name__ == '__main__':
    raise SystemExit(write_baseline(_renames.writer_arguments(sys.argv[1:], _USAGE)))
