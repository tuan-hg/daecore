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

import os
import sys
from pathlib import Path

import pytest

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


# Pre-load the REAL sqlite_vec into sys.modules before any test file's
# module-level code runs. Many test files contain a guarded stub of the form:
#
#     if 'sqlite_vec' not in sys.modules:
#         m = types.ModuleType('sqlite_vec')
#         m.load = lambda _c: None
#         sys.modules['sqlite_vec'] = m
#
# Without this preload, the FIRST test file collected wins — its no-op stub
# poisons sys.modules['sqlite_vec'] for the rest of the session. Subsequent
# files that need the real vec0 virtual table (test_delta_update, test_storage,
# test_indexer, server-side registration tests) then fail with
# `sqlite3.OperationalError: no such module: vec0` because daecore.storage's
# module-level `import sqlite_vec` baked a reference to the stub.
#
# sqlite_vec is a declared runtime dependency (storage/__init__.py imports it
# at module load and CREATE VIRTUAL TABLE USING vec0 requires the real extension
# at SQL execution time). The venv always has it installed. Loading it here
# guarantees every test file's `if 'sqlite_vec' not in sys.modules` check
# sees the real module and skips its local stub.
# Pre-load a FastMCP stub into sys.modules['mcp.server.fastmcp'] so test_server.py
# (which asserts on `server.mcp._tools` — a stub-only attribute) can run AFTER
# any other test file that triggers a real `mcp.server.fastmcp` import. Without
# this preload, the first file to import wins: if a non-server test causes
# daecore.server to be loaded under the real FastMCP, `server.mcp._tools`
# AttributeError fires throughout test_server.py's registration assertions.
#
# The stub mirrors _server_test_helpers.py:_FakeFastMCP so reload-driven
# re-registration produces the expected _tools/_prompts/_resources lists.
import types as _types  # noqa: E402

import sqlite_vec as _sqlite_vec_preload  # noqa: E402, F401

if 'mcp.server.fastmcp' not in sys.modules:
    _fm = _types.ModuleType('mcp.server.fastmcp')

    class _FakeFastMCP:
        def __init__(self, *_args, **_kwargs):
            self._tools: list = []
            self._prompts: list = []
            self._resources: list = []

        def tool(self, name=None):
            def _decorator(fn):
                self._tools.append(name or fn.__name__)
                return fn
            return _decorator

        def prompt(self, name=None, **_kwargs):
            def _decorator(fn):
                self._prompts.append(name or fn.__name__)
                return fn
            return _decorator

        def resource(self, uri, **_kwargs):
            def _decorator(fn):
                self._resources.append(uri)
                return fn
            return _decorator

        def run(self, transport='stdio'):
            pass

    class _FakeContext:
        session = None
        request_context = None

    _fm.FastMCP = _FakeFastMCP
    _fm.Context = _FakeContext
    _ms = _types.ModuleType('mcp.server')
    _ms.fastmcp = _fm
    _m = _types.ModuleType('mcp')
    _m.server = _ms
    sys.modules['mcp'] = _m
    sys.modules['mcp.server'] = _ms
    sys.modules['mcp.server.fastmcp'] = _fm


@pytest.fixture(autouse=True)
def _daecore_env_isolation():
    """Snapshot DAECORE_* env vars per test; restore on teardown.

    `_load_server_with_config` (and a few inline tests) set DAECORE_CONFIG /
    DAECORE_INDEX / DAECORE_QUERY_LOG_PATH to point at a tmpfile, then delete
    the file at test end without restoring the env var. The next test that
    lazily reads the var sees a path that no longer exists and the loader
    raises ConfigError. Snapshotting under autouse guarantees every test
    starts with the env state it inherited from the process — no leakage
    across tests.
    """
    snapshot = {k: v for k, v in os.environ.items() if k.startswith('DAECORE_')}
    try:
        yield
    finally:
        # Remove keys added during the test.
        for k in [k for k in os.environ if k.startswith('DAECORE_')]:
            if k not in snapshot:
                del os.environ[k]
        # Restore values that existed before the test.
        for k, v in snapshot.items():
            os.environ[k] = v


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
