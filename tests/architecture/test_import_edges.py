"""Reverse function-local import ratchet over src/daecore.

The module-level layering guard (``tests/core/test_architecture_layering.py``)
sees only module-level imports. A function-local import from package A into
package B while B imports A at module level is a cycle that guard cannot see:
the lazy spelling hides the reverse dependency. Every such pair, with the
source files that carry the hidden direction, is recorded in
``_baselines/reverse_function_local_edges.json``.

The ratchet: the current census must equal the baseline. A new reverse pair, or
an existing pair gaining a file, is an architecture change that needs its own
decision; a pair or file that disappears must be removed from the baseline in
the same change so the record cannot drift into aspiration. Regenerate with

    python -m tests.architecture.test_import_edges --write

which refuses to grow the baseline.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tests.architecture import _census

BASELINE_PATH = Path(__file__).parent / '_baselines' / 'reverse_function_local_edges.json'


def _baseline() -> dict[str, list[str]]:
    return json.loads(BASELINE_PATH.read_text(encoding='utf-8'))


def _diff(current: dict[str, list[str]], baseline: dict[str, list[str]]) -> list[str]:
    problems: list[str] = []
    for pair, files in current.items():
        known = set(baseline.get(pair, ()))
        if pair not in baseline:
            problems.append(f'new reverse function-local edge {pair} via {files}')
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


def test_reverse_function_local_edges_match_the_baseline():
    problems = _diff(_census.reverse_function_local_edges(), _baseline())
    assert not problems, (
        'reverse function-local import edges drifted from '
        f'{BASELINE_PATH.name}:\n' + '\n'.join(problems)
    )


def test_relative_imports_resolve_to_package_edges():
    module_level, function_local = _census.package_import_edges()
    assert 'setup/cli.py' in function_local.get(('setup', 'cli'), set()), (
        'the relative import `from ..cli import data` in setup/cli.py must '
        'resolve to the setup -> cli edge'
    )
    assert ('setup', 'cli') not in module_level, (
        'setup reaches cli at call time only; a module-level spelling would '
        'close the cli -> setup cycle the layering guard keeps out of its table'
    )


def test_daemon_rules_do_not_import_cli_adapters():
    module_level, function_local = _census.package_import_edges()
    assert not module_level.get(('daemon', 'cli'))
    assert not function_local.get(('daemon', 'cli'))


@pytest.mark.parametrize("body", [
    "class Owner:\n    from daecore.cli import data\n",
    "try:\n    pass\nexcept* Exception:\n    from daecore.cli import data\n",
])
def test_import_time_blocks_cannot_hide_a_module_level_edge(tmp_path, monkeypatch, body):
    src = tmp_path / "daecore"
    path = src / "setup" / "adapter.py"
    path.parent.mkdir(parents=True)
    path.write_text(body, encoding="utf-8")
    monkeypatch.setattr(_census, "SRC", src)
    monkeypatch.setattr(_census, "source_python_files", lambda: [path])

    module_level, function_local = _census.package_import_edges()

    assert module_level == {("setup", "cli"): {"setup/adapter.py"}}
    assert function_local == {}


def test_reverse_edges_include_nonleaf_root_modules(tmp_path, monkeypatch):
    src = tmp_path / "daecore"
    package = src / "cli" / "commands.py"
    package.parent.mkdir(parents=True)
    package.write_text("from daecore import status\n", encoding="utf-8")
    root_module = src / "status.py"
    root_module.write_text("def observe():\n    from daecore.cli import data\n", encoding="utf-8")
    monkeypatch.setattr(_census, "SRC", src)
    monkeypatch.setattr(_census, "source_python_files", lambda: [root_module, package])

    assert _census.reverse_function_local_edges() == {"status->cli": ["status.py"]}


def write_baseline() -> int:
    current = _census.reverse_function_local_edges()
    if BASELINE_PATH.exists():
        baseline = _baseline()
        growth = [
            problem for problem in _diff(current, baseline)
            if 'new reverse' in problem or 'gained' in problem
        ]
        if growth:
            print('refusing to grow the baseline:\n' + '\n'.join(growth), file=sys.stderr)
            return 1
    BASELINE_PATH.write_text(json.dumps(current, indent=1) + '\n', encoding='utf-8')
    print(f'wrote {BASELINE_PATH} ({len(current)} reverse pairs)')
    return 0


if __name__ == '__main__':
    if sys.argv[1:] == ['--write']:
        raise SystemExit(write_baseline())
    raise SystemExit('usage: python -m tests.architecture.test_import_edges --write')
