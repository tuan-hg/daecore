"""Shared test helpers for daecore.server test files.

All five server test files (test_server.py, test_server_prepare.py,
test_server_watcher.py, test_server_conflict_validation.py,
test_server_scanner.py) previously duplicated _stub_deps,
_load_server_with_config, and _BASIC_TOML verbatim. This module is the
single authoritative source.

Root-cause context
------------------
``from daecore import server`` ALWAYS returns the same module object even
after ``del sys.modules['daecore.server']``, because Python resolves
submodule imports via the cached ``.server`` attribute on the ``daecore``
package object.  Deleting the sys.modules key does NOT clear that attribute,
so a reimport returns the old (potentially patched) object.

Fix: use ``importlib.reload`` instead, which re-executes the module body
in-place (resetting ``_config = None``, ``_searcher = None``, etc.) on the
SAME identity Python already caches.  Reload ``daecore.config`` first, then
``daecore.server``, so the server module's top-level imports from config see
a fresh namespace.

Belt-and-suspenders: after reload, explicitly reset all singleton state that
tests may have mutated directly (e.g. ``server._config = cfg``).
"""
from __future__ import annotations

import atexit
import importlib
import os
import sys
import tempfile
import types

# Capture DAECORE_CONFIG ONCE at module load (which is the pre-test-suite value)
# and restore it at process exit. Per-test `_load_server_with_config` calls
# overwrite the env to a fresh tmp file; this restore covers the gap between
# the last test's tmp-file delete and process exit so a subsequent test process
# in the same shell doesn't inherit a stale path. The single capture (not a
# stack of per-call values) is sufficient because every test goes through
# this helper — intermediate values are owned by the helper, only the
# pre-suite value belongs to the caller.
_DAECORE_CONFIG_PRE_SUITE: tuple[bool, str | None] = (
    'DAECORE_CONFIG' in os.environ,
    os.environ.get('DAECORE_CONFIG'),
)


def _restore_daecore_config_at_exit() -> None:
    """Restore DAECORE_CONFIG to its pre-test-suite state. Idempotent."""
    was_set, original = _DAECORE_CONFIG_PRE_SUITE
    if was_set:
        os.environ['DAECORE_CONFIG'] = original or ''
    else:
        os.environ.pop('DAECORE_CONFIG', None)


atexit.register(_restore_daecore_config_at_exit)


# ---------------------------------------------------------------------------
# _stub_deps — must be called before any daecore.server import in a process
# ---------------------------------------------------------------------------

def _stub_deps() -> None:
    """Stub heavy deps so server module imports cheaply in CI.

    Idempotent — safe to call from multiple test files in the same session;
    each check guards against double-insertion.

    sqlite_vec is NOT stubbed: it is a hard runtime dependency (storage/__init__.py
    imports it at module load and CREATE VIRTUAL TABLE USING vec0 requires the
    real extension at SQL execution time). Stubbing it with a no-op load() bakes
    a non-functional reference into daecore.storage's module-level imports, which
    then poisons any test that exercises real SQLite vec0 tables (test_delta_update,
    test_storage, server tests that hit storage). The venv installs the real
    package as a declared dep, so no stub is needed.
    """
    if 'mcp.server.fastmcp' not in sys.modules:
        fm = types.ModuleType('mcp.server.fastmcp')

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

        # Per-tool MCP Context stub.  Production FastMCP injects a real
        # Context instance; tests pass ``ctx=None`` and attribution falls back.
        class _FakeContext:
            session = None
            request_context = None

        fm.FastMCP = _FakeFastMCP
        fm.Context = _FakeContext
        ms = types.ModuleType('mcp.server')
        ms.fastmcp = fm
        m2 = types.ModuleType('mcp')
        m2.server = ms
        sys.modules['mcp'] = m2
        sys.modules['mcp.server'] = ms
        sys.modules['mcp.server.fastmcp'] = fm


# ---------------------------------------------------------------------------
# _load_server_with_config — canonical reload-based helper
# ---------------------------------------------------------------------------

def _load_server_with_config(toml_text: str):
    """Write a fresh daecore.toml, point DAECORE_CONFIG at it, reload server.

    Returns (server_module, tmp_toml_path).  Callers are responsible for
    deleting the temp file (``os.unlink(tmp_toml_path)``); many callers
    ignore cleanup for brevity in short-lived tests, which is fine.

    Why reload, not del+reimport
    ----------------------------
    ``from daecore import server`` resolves via the ``.server`` attribute
    cached on the ``daecore`` package object — deleting ``sys.modules`` does
    not clear that attribute, so the old module object (possibly with patched
    functions still on it) is returned.  ``importlib.reload`` re-executes the
    module body in-place on the same cached object, which:

      - Re-runs ``_config = None``, ``_searcher = None``, ``_model = None``,
        ``_watcher_started = False``, etc.
      - Does NOT change the object's identity, so Python's package-attribute
        cache stays consistent.

    Entry-time hygiene assertion
    ----------------------------
    If a previous test replaced ``server._get_config`` with a lambda and its
    ``finally`` block failed to restore it, the assert below fires immediately
    so the offending test is fingered rather than a downstream test.
    """
    # Guard: detect leaked lambda from a broken try/finally in any prior test.
    if 'daecore.server' in sys.modules:
        srv = sys.modules['daecore.server']
        fn = getattr(srv, '_get_config', None)
        if fn is not None and not hasattr(fn, '__globals__'):
            raise AssertionError(
                '_load_server_with_config: daecore.server._get_config is not a '
                'regular function — a previous test leaked a lambda patch. '
                f'Got: {fn!r}'
            )

    tmp = tempfile.NamedTemporaryFile(
        mode='w', suffix='.toml', delete=False, encoding='utf-8',
    )
    tmp.write(toml_text)
    tmp.close()

    prev_config_env = os.environ.get('DAECORE_CONFIG')
    os.environ['DAECORE_CONFIG'] = tmp.name

    try:
        # Pre-reload: clear singleton state so the module-level _get_config()
        # call inside the reloaded __init__.py sees a clean slate and reads
        # from DAECORE_CONFIG (set above), not a leftover from the previous test.
        _st = sys.modules.get('daecore.server._state')
        if _st is not None:
            with _st._singleton_lock:
                _st._config = None
                _st._searcher = None
                _st._model = None
                _st._write_queue = None
                _st._stale_check_done = False
                _st._background_rebuild_in_progress = False

        # Reload config first so server's top-level imports see a fresh namespace.
        if 'daecore.config' in sys.modules:
            importlib.reload(sys.modules['daecore.config'])
        else:
            import daecore.config  # noqa: F401  (ensure it is loaded before server)

        # Drop daecore.server.tools submodules from sys.modules so importlib.reload
        # on daecore.server's __init__ triggers FRESH import of the tool modules
        # where @mcp.tool() decorators fire. importlib.reload(daecore.server) only
        # re-executes __init__.py; cached tool submodules keep their old decorator
        # registrations bound to the OLD mcp instance, leaving the new mcp empty.
        # Restricted to daecore.server.tools.* to avoid invalidating tests that
        # hold imported references to daecore.server.watcher / daemon / lifecycle.
        for _key in list(sys.modules):
            if _key.startswith('daecore.server.tools'):
                del sys.modules[_key]

        if 'daecore.server' in sys.modules:
            server = importlib.reload(sys.modules['daecore.server'])
        else:
            # First import in this process — standard import is fine.
            from daecore import server  # noqa: PLC0415
    except Exception:
        # Restore env before propagating so subsequent tests aren't poisoned.
        if prev_config_env is None:
            os.environ.pop('DAECORE_CONFIG', None)
        else:
            os.environ['DAECORE_CONFIG'] = prev_config_env
        raise

    # Belt-and-suspenders: explicitly reset singleton state that tests may
    # have mutated directly (e.g. ``server._state._config = cfg`` in a setUp).
    # reload() already re-ran the module body (which rebinds _state refs),
    # but an in-test direct assignment to _state bypasses that — reset here
    # defensively so the next test starts clean.
    try:
        with server._state._singleton_lock:
            server._state._config = None
            server._state._searcher = None
            server._state._model = None
            server._state._write_queue = None
            server._state._stale_check_done = False
            server._state._background_rebuild_in_progress = False
    except AttributeError:
        pass  # very early import failure; let the test surface the real error

    # Cancel any live debounce timer so it cannot fire during a later test.
    _cancel_debounce(server)

    # Reset watcher-started flag (reassignable singleton on _state).
    try:
        with server._state._watcher_started_lock:
            server._state._watcher_started = False
    except AttributeError:
        pass

    # Clear pending-events buffer.
    try:
        with server._pending_events_lock:
            server._pending_events.clear()
    except AttributeError:
        pass

    # Clear the result cache (module-level dict that survives reload).
    try:
        server._cache_clear()
    except AttributeError:
        pass

    # Warm the _config singleton NOW while DAECORE_CONFIG is set correctly and
    # no patches are active.  This ensures server._get_config() returns the
    # cached Config object throughout the test body — even if the test later
    # patches Path.exists (which would break load_config if _config were None).
    try:
        server._get_config()
    except Exception:  # noqa: BLE001
        # Config load failures surface as test failures, not helper failures;
        # don't swallow the config-load error here — re-raise so the caller
        # sees it immediately rather than getting a confusing downstream error.
        raise

    return server, tmp.name


def _cancel_debounce(server_mod) -> None:
    """Cancel any live debounce timer and null the state reference."""
    # _debounce_timer is reassigned state that lives in _state, not on the
    # server module itself. Try _state first; fall back to the legacy
    # module attribute for any pre-extraction server object.
    _st = getattr(server_mod, '_state', None)
    if _st is not None:
        timer = getattr(_st, '_debounce_timer', None)
        if timer is not None:
            try:
                timer.cancel()
            except Exception:  # noqa: BLE001
                pass
        try:
            _st._debounce_timer = None
        except AttributeError:
            pass
    else:
        timer = getattr(server_mod, '_debounce_timer', None)
        if timer is not None:
            try:
                timer.cancel()
            except Exception:  # noqa: BLE001
                pass
        try:
            server_mod._debounce_timer = None
        except AttributeError:
            pass


# ---------------------------------------------------------------------------
# Shared TOML fixture
# ---------------------------------------------------------------------------

_BASIC_TOML = (
    'schema_version = 1\n'
    '[[sources]]\n'
    'name = "lessons"\n'
    'path = "docs/lessons.md"\n'
    'parser = "bullet_lessons"\n'
    'recall_tool = false\n'
    '[[sources]]\n'
    'name = "errors"\n'
    'path = "docs/errors.md"\n'
    'parser = "bullet_errors"\n'
    'reconstitute = true\n'
    'recall_tool = false\n'
)
