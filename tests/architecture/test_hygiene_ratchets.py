"""Test-portfolio hygiene ratchets.

Size observation: test modules above 1,200 lines, or inherited large modules
that grow past their recorded size, emit a review warning. They do not fail the
suite or dictate how a cohesive behavioral test should be split. Refresh the
recorded sizes with

    python -m tests.architecture.test_hygiene_ratchets --write [--rename MAP]

which never raises a recorded size; MAP (``tests/architecture/_renames.py``)
carries moved test files, and a moved file keeps its recorded size.

Placement: every ``tests/<name>/`` directory maps to a production source owner,
the repository evaluation package, or an infrastructure-tier exemption.

Scraper ban: tests must not read src implementation text (``inspect.getsource``
/ source ``read_text``) — such tests fail on any refactor move regardless of
behavior. Current offenders are allowlisted and shrink as owning slices
repoint them; new offenders fail.

Duplicate guards reject shadowed names and byte-for-byte equivalent behavioral
proofs. A short deferral ledger assigns inherited duplicate bodies to the
subsystem pass that already owns their surrounding behavior.

Empty-package guard: a retired test surface cannot leave an import marker as a
false promise that tests still live there. Empty directories cannot be stored
in Git; local cache-only residue is not a repository surface.
"""
from __future__ import annotations

import ast
import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests import conftest as root_conftest
from tests.architecture import _census, _renames

_BASELINE_PATH = Path(__file__).parent / '_baselines' / 'test_file_lines.json'
_USAGE = 'usage: python -m tests.architecture.test_hygiene_ratchets --write [--rename MAP]'
TEST_FILE_REVIEW_THRESHOLD = 1200

INFRASTRUCTURE_EXEMPT_DIRS = frozenset({
    '_helpers',       # shared cross-directory fixtures
    'architecture',   # these guards
    'core',           # cross-cutting infra behavior (smoke, quiesce proofs)
    'e2e',            # end-to-end harness tier
    'fixtures',       # data fixtures
    'indexing',       # exercises retrieval build kernel (semantic home: retrieval)
    'packaging',      # wheel/install tier
})


def test_file_size_observation():
    """Warn about unusual growth without dictating test-module structure."""
    legacy_oversized = json.loads(_BASELINE_PATH.read_text(encoding='utf-8'))
    current = _census.physical_line_counts()
    growth = []
    for path, lines in sorted(current.items()):
        limit = legacy_oversized.get(path, TEST_FILE_REVIEW_THRESHOLD)
        if lines > limit:
            growth.append(f'{path}: {lines} > {limit}')
    if growth:
        warnings.warn(
            'test-file size observation; review cohesion when convenient:\n'
            + '\n'.join(growth),
            stacklevel=1,
        )


def test_architecture_guards_carry_the_ci_marker(request):
    """tests/architecture/conftest.py marks this whole directory for the per-push contracts job."""
    assert request.node.get_closest_marker('ci') is not None


def test_directory_placement():
    src_surfaces = {
        p.name for p in _census.SRC.iterdir()
        if p.is_dir() and p.name != '__pycache__'
    } | {
        p.stem for p in _census.SRC.iterdir()
        if p.is_file() and p.suffix == '.py' and p.stem != '__init__'
    }
    unmapped = sorted(
        p.name for p in _census.test_surface_directories()
        if p.name != '__pycache__'
        and p.name not in src_surfaces
        and p.name not in INFRASTRUCTURE_EXEMPT_DIRS
    )
    assert not unmapped, (
        'test directories with no source owner and no '
        f'exemption: {unmapped}'
    )


_SCRAPER_PATTERNS = ('inspect.getsource', 'src.find(', 'read_text().find(')

SCRAPER_ALLOWLIST = frozenset({
    'tests/daemon/test_maintenance_quiescence_census.py',
    'tests/workspace/test_scoped_recall.py',
})


def test_no_new_source_scraping_tests():
    flagged = set()
    for path in _census.test_files():
        if 'architecture' in path.parts:
            continue  # the guards define the patterns; they don't scrape
        text = path.read_text(encoding='utf-8', errors='replace')
        if any(pattern in text for pattern in _SCRAPER_PATTERNS):
            flagged.add(path.relative_to(_census.REPO).as_posix())
    new = sorted(flagged - SCRAPER_ALLOWLIST)
    assert not new, (
        'new source-scraping test (breaks on any refactor move — assert on '
        f'observable behavior instead): {new}'
    )


def test_no_same_scope_duplicate_test_names():
    problems = _census.duplicate_test_names_by_scope()
    assert not problems, (
        'same-scope duplicate test names (the earlier definition NEVER runs):\n'
        + '\n'.join(problems)
    )


DUPLICATE_BODY_DEFERRALS: dict[tuple[str, ...], str] = {}


def test_no_unowned_duplicate_test_bodies():
    current = set(_census.duplicate_test_bodies())
    deferred = set(DUPLICATE_BODY_DEFERRALS)
    assert not current - deferred, (
        'duplicate executable test bodies need one behavioral owner:\n'
        + '\n'.join(' | '.join(group) for group in sorted(current - deferred))
    )
    assert not deferred - current, (
        'remove resolved duplicate-body deferrals:\n'
        + '\n'.join(' | '.join(group) for group in sorted(deferred - current))
    )


def test_sync_and_async_tests_have_distinct_body_fingerprints():
    sync_test, async_test = ast.parse(
        'def test_contract():\n    verify()\n\n'
        'async def test_contract():\n    verify()\n'
    ).body
    assert isinstance(sync_test, ast.FunctionDef)
    assert isinstance(async_test, ast.AsyncFunctionDef)
    assert (
        _census.test_body_fingerprint(sync_test)
        != _census.test_body_fingerprint(async_test)
    )


def test_no_empty_test_packages():
    empty = _census.empty_test_packages()
    assert not empty, (
        'empty test packages survive after their behavioral surface is gone: '
        f'{empty}'
    )


def test_retired_unstable_json_notice_is_absent_from_the_parser():
    locations = _census.string_constant_locations(
        _census.SRC / 'cli' / 'parser',
        'JSON output is best-effort and not part of the machine contract',
    )
    assert locations == []


def test_full_suite_collection_guard_accepts_equivalent_root_spellings():
    def _config(*args: str):
        return SimpleNamespace(
            args=list(args),
            rootpath=_census.REPO,
            getini=lambda name: ['tests'] if name == 'testpaths' else [],
        )

    assert root_conftest._is_full_suite_selection(_config('tests'))
    assert root_conftest._is_full_suite_selection(_config('tests/'))
    assert root_conftest._is_full_suite_selection(_config('.\\tests'))
    assert not root_conftest._is_full_suite_selection(_config('tests/cli'))
    assert not root_conftest._is_full_suite_selection(
        _config('tests/cli/test_machine_contract.py::test_json_capable'),
    )


def test_temporary_file_custody_is_isolated_in_tests_and_their_children(tmp_path):
    import os
    import subprocess
    import sys
    import tempfile

    temporary = Path(tempfile.gettempdir()).resolve()
    assert temporary.is_relative_to(tmp_path.parent.resolve())
    child = subprocess.run(
        [sys.executable, '-c', 'import tempfile; print(tempfile.gettempdir())'],
        env=dict(os.environ), capture_output=True, text=True, timeout=10, check=True,
    )
    assert Path(child.stdout.strip()).resolve() == temporary


def test_code_outside_test_bodies_never_writes_the_operators_profile(tmp_path):
    """Collection and class setup run before any per-test sandbox; the session's covers them."""
    import os
    import subprocess
    import sys

    profile = tmp_path / 'operator'
    user_dirs = {
        'HOME': profile, 'USERPROFILE': profile,
        'APPDATA': profile / 'AppData' / 'Roaming', 'LOCALAPPDATA': profile / 'AppData' / 'Local',
    }
    for path in user_dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    scenario = tmp_path / 'test_outside_bodies.py'
    scenario.write_text(
        'import os\n'
        'from pathlib import Path\n'
        'def mark(stage):\n'
        '    for folder in (Path.home(), Path(os.environ["APPDATA"]), Path(os.environ["LOCALAPPDATA"])):\n'
        '        folder.mkdir(parents=True, exist_ok=True)\n'
        '        (folder / stage).touch()\n'
        'mark("collection")\n'
        'class TestOutsideBodies:\n'
        '    @classmethod\n'
        '    def setup_class(cls):\n'
        '        mark("class-setup")\n'
        '    def test_body(self):\n'
        '        pass\n',
        encoding='utf-8',
    )
    child = subprocess.run(
        [sys.executable, '-m', 'pytest', '--noconftest', '-p', 'tests.conftest',
         '-q', str(scenario), '--basetemp', str(tmp_path / 'child-sandbox'),
         '--rootdir', str(tmp_path)],
        cwd=_census.REPO,
        env={**os.environ, 'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1',
             **{name: str(path) for name, path in user_dirs.items()}},
        capture_output=True, text=True, timeout=60,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert [path.name for path in profile.rglob('*') if path.is_file()] == []


@pytest.mark.parametrize('location', ['outside', 'inside_extended', 'outside_alias'])
def test_operation_teardown_enforces_the_resolved_home_boundary(tmp_path, location):
    import os
    import subprocess
    import sys

    leaked = tmp_path / 'outside-child-sandbox'
    scenario = tmp_path / 'test_outside_home.py'
    scenario.write_text(
        'import os\n'
        'import subprocess\n'
        'from pathlib import Path\n'
        'from daecore.filesystem_walk import physical_path\n'
        'from daecore.operations.contract import Initiator\n'
        'from daecore.operations.runtime import operation_scope\n'
        'def test_operation(monkeypatch, tmp_path):\n'
        f'    location = {location!r}\n'
        f'    outside = Path({str(leaked)!r})\n'
        '    selected = outside\n'
        '    if location == "inside_extended":\n'
        '        selected = physical_path(tmp_path / "home")\n'
        '    elif location == "outside_alias":\n'
        '        outside.mkdir()\n'
        '        selected = tmp_path / "alias"\n'
        '        if os.name == "nt":\n'
        '            subprocess.run(["cmd", "/c", "mklink", "/J",\n'
        '                            str(selected), str(outside)], check=True,\n'
        '                           capture_output=True, timeout=10)\n'
        '        else:\n'
        '            selected.symlink_to(outside, target_is_directory=True)\n'
        '    monkeypatch.setenv("DAECORE_HOME", str(selected))\n'
        '    with operation_scope("daecore.cli.update", initiator=Initiator.CLI):\n'
        '        pass\n',
        encoding='utf-8',
    )
    # Collection starts at the scenario's own directory. Rooted at the repo, it
    # walks the shared temp parent, where other processes' cleanup races it.
    child = subprocess.run(
        [sys.executable, '-m', 'pytest', '--noconftest', '-p', 'tests.conftest',
         '-q', str(scenario), '--basetemp', str(tmp_path / 'child-sandbox'),
         '--rootdir', str(tmp_path)],
        cwd=_census.REPO,
        env={**os.environ, 'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1'},
        capture_output=True, text=True, timeout=30,
    )
    expected = 0 if location == 'inside_extended' else 1
    assert child.returncode == expected, child.stdout + child.stderr
    assert ('Daecore home escaped the test sandbox' in child.stdout) == bool(expected)
    if location == 'outside_alias':
        assert list(leaked.iterdir()) == []
    else:
        assert not leaked.exists()


def write_baseline(renames: _renames.RenameMap = _renames.EMPTY) -> int:
    recorded = json.loads(_BASELINE_PATH.read_text(encoding='utf-8'))
    current = _census.physical_line_counts()
    sizes: dict[str, int] = {}
    for path, size in recorded.items():
        for new_path in renames.file(path):
            lines = current.get(new_path)
            if lines is None or lines <= TEST_FILE_REVIEW_THRESHOLD:
                continue  # gone, or back under the ordinary review threshold
            sizes[new_path] = min(size, lines, sizes.get(new_path, size))
    _BASELINE_PATH.write_text(json.dumps(dict(sorted(sizes.items())), indent=2) + '\n', encoding='utf-8')
    print(f'wrote {_BASELINE_PATH} ({len(sizes)} recorded sizes)')
    return 0


if __name__ == '__main__':
    raise SystemExit(write_baseline(_renames.writer_arguments(sys.argv[1:], _USAGE)))
