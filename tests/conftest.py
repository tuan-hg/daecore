"""Pytest conftest -- working-tree sys.path bootstrap + zero-collection guard.

## sys.path bootstrap

The suite must exercise `src/daecore`, not an already-installed wheel in
the developer venv. The pipx-editable workflow (canonical on this machine)
points the venv's daecore at this src/ tree directly, but a non-editable
install (CI fresh-clone + `pip install .`) would silently test the installed
package instead of the working tree. Prepending src/ to sys.path forces the
working tree to win regardless of install mode. The bootstrap is harmless
when the package is already editable-installed -- sys.path order doesn't
change what the editable .pth file points at.

After bootstrap, assert daecore.__file__ resolves under this repo's src/
so a misconfigured CI environment fails fast instead of silently testing
a stale installed copy.

## Zero-collection guard

Both `*Tests` (repo convention) and `Test*` (pytest default) are valid class
patterns per pyproject.toml. This guard catches files that match neither --
usually a class-name typo or a forgotten test prefix.

The guard only activates on full-suite runs (where config.args matches
testpaths). Targeted single-file runs are skipped to avoid false positives.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = str(_ROOT / 'src')
if _SRC in sys.path:
    sys.path.remove(_SRC)
sys.path.insert(0, _SRC)

# Fail fast if the bootstrap landed us on a stale installed copy.
import daecore as _daecore_bootstrap_probe  # noqa: E402
_daecore_file = Path(_daecore_bootstrap_probe.__file__ or '').resolve()
_expected_prefix = (_ROOT / 'src' / 'daecore').resolve()
if not str(_daecore_file).startswith(str(_expected_prefix)):
    raise RuntimeError(
        f"conftest.py bootstrap failed: daecore resolved to {_daecore_file}, "
        f"not under {_expected_prefix}. Tests would exercise an installed "
        f"package instead of the working tree. Check sys.path or reinstall "
        f"with `pip install -e .` from the repo root."
    )
del _daecore_bootstrap_probe


_visited_test_files: set[str] = set()


def pytest_collect_file(parent, file_path):
    """Track every test_*.py file the collector visits (absolute path)."""
    if file_path.name.startswith("test_") and file_path.suffix == ".py":
        _visited_test_files.add(str(file_path.resolve()))


def pytest_collection_modifyitems(config, items):
    """Fail loudly if a visited test file collects zero tests.

    Only runs on full-suite invocations (args == testpaths). Targeted runs
    like `pytest tests/test_foo.py` are intentionally skipped.
    """
    testpaths = config.getini("testpaths")
    # Normalise CLI args to forward-slash for comparison.
    cli_args = [a.replace("\\", "/") for a in config.args]
    testpaths_norm = [tp.replace("\\", "/") for tp in testpaths]
    # Guard only fires when the CLI args exactly match testpaths (full suite).
    if sorted(cli_args) != sorted(testpaths_norm):
        return

    # Use item.path (pathlib.Path, pytest >= 7) for absolute resolved paths.
    collected_abs = {str(item.path.resolve()) for item in items}
    rootpath = config.rootpath.resolve()
    empty_files = []
    for abs_path in sorted(_visited_test_files):
        if abs_path not in collected_abs:
            try:
                from pathlib import Path
                rel = str(Path(abs_path).relative_to(rootpath)).replace("\\", "/")
            except ValueError:
                rel = abs_path
            empty_files.append(rel)
    if empty_files:
        raise RuntimeError(
            f"{len(empty_files)} test file(s) collected ZERO tests -- likely a "
            f"class-name typo or missing pattern: {empty_files}"
        )
