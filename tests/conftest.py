"""Pytest conftest -- working-tree sys.path bootstrap + zero-collection guard.

## sys.path bootstrap

The suite must exercise `src/daecore`, not the non-editable runtime snapshot
installed in the developer venv for MCP host use. Prepending src/ to sys.path
forces the working tree to win in tests while keeping normal daemon/consumer
commands decoupled from live source edits. The bootstrap is harmless when a
developer deliberately uses an editable install -- sys.path order doesn't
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

# Hermetic-suite guard: operator machines legitimately persist these env vars
# (the live classifier bundle, GPU provider pins), but a unit suite that sees
# them silently loads a REAL model — slow at best, and on Windows a native
# DLL-order crash (exit 5, no traceback) at worst. Tests that want a
# classifier construct one explicitly.
for _ambient in ('DAECORE_COMPREHENSION_CLASSIFIER_DIR', 'DAECORE_USE_GPU'):
    os.environ.pop(_ambient, None)

# Fail fast if the bootstrap landed on a stale installed copy.
import daecore as _daecore_bootstrap_probe  # noqa: E402

_daecore_file = Path(_daecore_bootstrap_probe.__file__ or '').resolve()
_expected_prefix = (_ROOT / 'src' / 'daecore').resolve()
if not str(_daecore_file).startswith(str(_expected_prefix)):
    raise RuntimeError(
        f"conftest.py bootstrap failed: daecore resolved to {_daecore_file}, "
        f"not under {_expected_prefix}. Tests would exercise an installed "
        f"package instead of the working tree. Check sys.path bootstrap."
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


def _load_real_mcp_protocol_types() -> None:
    """File-load the REAL mcp.types / mcp.shared.message next to the stub.

    The relay (mcp_launcher) and its tests construct genuine JSON-RPC frames.
    Importing these normally would execute mcp/__init__, which pulls in the
    real mcp.server.fastmcp and defeats the stub above; loading the submodule
    FILES skips the package __init__ entirely. Dependency order matters:
    mcp.types first, so mcp.shared.message's `from mcp.types import ...`
    resolves through sys.modules instead of the stubbed package path.
    """
    import importlib.util as ilu
    from pathlib import Path as _Path

    saved = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == 'mcp' or name.startswith('mcp.')
    }
    try:
        spec = ilu.find_spec('mcp')
    finally:
        sys.modules.update(saved)
    if spec is None or not spec.submodule_search_locations:
        return
    pkg_dir = _Path(next(iter(spec.submodule_search_locations)))
    for dotted, relative in (
        ('mcp.types', 'types.py'),
        ('mcp.shared', 'shared/__init__.py'),
        ('mcp.shared.message', 'shared/message.py'),
    ):
        if dotted in sys.modules:
            continue
        source = pkg_dir / relative
        if not source.exists():
            return
        sub_spec = ilu.spec_from_file_location(dotted, source)
        if sub_spec is None or sub_spec.loader is None:
            return
        module = ilu.module_from_spec(sub_spec)
        sys.modules[dotted] = module
        sub_spec.loader.exec_module(module)


_load_real_mcp_protocol_types()


@pytest.fixture(autouse=True)
def _daecore_env_isolation(tmp_path):
    """Isolate Daecore/user-home paths per test; restore on teardown.

    Tests must never write to the operator's real ``~/.daecore``. Server and
    memory tests exercise real logging/import paths, so sandbox the process
    home and sidecar logs unless an individual test intentionally overrides
    them. Keep ``DAECORE_HOME`` and native-memory host overrides unset here:
    several tests validate fallback through ``Path.home()`` and should not be
    masked by a global override.
    Snapshotting still matters because several legacy unittest-style tests
    mutate ``os.environ`` directly instead of using pytest's monkeypatch.
    """
    managed_non_daecore = {
        'HOME',
        'USERPROFILE',
        'CODEX_HOME',
        'CLAUDE_CONFIG_DIR',
        'LOCALAPPDATA',
        'XDG_RUNTIME_DIR',
        'XDG_STATE_HOME',
    }
    snapshot = {
        k: v for k, v in os.environ.items()
        if k.startswith('DAECORE_') or k in managed_non_daecore
    }
    isolated = tmp_path / 'daecore-env'
    isolated_home = isolated / 'user-home'
    # The production control plane must remain outside every removable home.
    # Some tests deliberately model the whole ``tmp_path`` as DAECORE_HOME, so
    # place the per-test platform control base in a sibling, not beneath it.
    isolated_control = tmp_path.parent / 'daecore-control' / tmp_path.name
    for key in (
        'DAECORE_HOME',
        'DAECORE_MEMORY_HOME',
        'DAECORE_CONFIG',
        'DAECORE_INDEX',
        'DAECORE_OUTBOX',
        'DAECORE_ROOT',
        'DAECORE_PROFILE_LOG_PATH',
        'DAECORE_HOOK_DATA_DIR',
        'DAECORE_SEED_VENV',
        'CODEX_HOME',
        'CLAUDE_CONFIG_DIR',
    ):
        os.environ.pop(key, None)
    os.environ.update({
        'HOME': str(isolated_home),
        'USERPROFILE': str(isolated_home),
        # The uninstall/startup control plane is intentionally independent of
        # DAECORE_HOME. Tests must isolate the platform base explicitly so a
        # real user-wide lifecycle or transaction record is never observed.
        'LOCALAPPDATA': str(isolated_control / 'local-app-data'),
        'XDG_STATE_HOME': str(isolated_control / 'xdg-state'),
        'DAECORE_QUERY_LOG_PATH': str(isolated / 'queries.jsonl'),
        'DAECORE_EVAL_CANDIDATES_PATH': str(isolated / 'eval_candidates.jsonl'),
        'DAECORE_REINDEX_LOG_PATH': str(isolated / 'reindex_events.jsonl'),
    })
    os.environ.pop('XDG_RUNTIME_DIR', None)
    try:
        yield
    finally:
        # Remove keys added during the test.
        for k in [k for k in os.environ if k.startswith('DAECORE_')]:
            if k not in snapshot:
                del os.environ[k]
        for k in managed_non_daecore:
            if k not in snapshot:
                os.environ.pop(k, None)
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
