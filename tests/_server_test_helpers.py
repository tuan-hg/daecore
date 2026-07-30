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
import threading
import types
import weakref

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


class _TestEmbeddingModel:
    """Deterministic no-I/O embedder for server-surface unit tests."""

    def embed(self, texts, **_kwargs):
        for _text in texts:
            yield [0.0] * 768


class _TestEmptySearcher:
    """No-I/O empty index for tests that are not about index lifecycle."""

    chunk_count = 0

    def _rowids_for_facets(self, *_args, **_kwargs):
        return set()

    def _rowids_for_source(self, *_args, **_kwargs):
        return set()

    def _rowids_for_memory(self, *_args, **_kwargs):
        return set()

    def _oci_rank_config(self, *_args, **_kwargs):
        return None

    def fused_channel_search(self, *_args, channels=(), **_kwargs):
        return {channel.name: [] for channel in channels}

    def hybrid_search(self, *_args, **_kwargs):
        return []

    def search(self, *_args, **_kwargs):
        return []

    def invalidate_caches(self):
        return None

    def close(self):
        return None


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
    if 'mcp.server.mcpserver' not in sys.modules:
        server_module = types.ModuleType('mcp.server.mcpserver')

        class _FakeMCPServer:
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

            def run(self, transport='stdio', **_kwargs):
                pass

        # Per-tool MCP Context stub. Production MCPServer injects a real
        # Context instance; tests pass ``ctx=None`` and attribution falls back.
        class _FakeContext:
            session = None
            request_context = None

        server_module.MCPServer = _FakeMCPServer
        server_module.Context = _FakeContext
        ms = types.ModuleType('mcp.server')
        ms.mcpserver = server_module
        m2 = types.ModuleType('mcp')
        m2.server = ms
        sys.modules['mcp'] = m2
        sys.modules['mcp.server'] = ms
        sys.modules['mcp.server.mcpserver'] = server_module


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
                _drainer = getattr(_st, '_outbox_drainer', None)
                if _drainer is not None:
                    _drainer.stop()
                _st._outbox_drainer = None
                _st._memory_store = None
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
            _drainer = getattr(server._state, '_outbox_drainer', None)
            if _drainer is not None:
                _drainer.stop()
            server._state._outbox_drainer = None
            server._state._memory_store = None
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

    # Warm the _config singleton from the test's DAECORE_CONFIG toml. The
    # helper's contract is "load the server WITH this config". Under global-only
    # mode `server._get_config()` -> `_load_daemon_config()` deliberately POPS the
    # launch DAECORE_CONFIG and loads daecore's OWN global config, so warming via
    # `_get_config()` would cache the global default and the passed `toml_text`
    # would never take effect — silently breaking source-config-dependent tests
    # (brief source profiles, banner counts). Cache `load_config()` (which honors
    # DAECORE_CONFIG) directly so `_get_config()` returns the toml the test passed.
    try:
        from daecore.config import load_config as _load_config
        with server._state._singleton_lock:
            server._state._config = _load_config()
            # Server-surface tests exercise dispatch/rendering, not model
            # staging. Keep accidental `_embed()` calls deterministic and
            # offline; model-loading tests use lifecycle directly or replace
            # `_get_model` explicitly.
            server._state._model = _TestEmbeddingModel()
            server._state._searcher = _TestEmptySearcher()
            server._state._searcher_generation_token = None
    except Exception:  # noqa: BLE001
        # Config load failures surface as test failures, not helper failures;
        # re-raise so the caller sees it immediately, not a confusing downstream
        # error.
        raise

    return server, tmp.name


def _cancel_debounce(server_mod) -> None:
    """Cancel every live per-file quiet-window timer and clear the timer map.

    Per-file debounce keeps one timer per pending path in
    ``_state._pending_timers``; cancel them all so none fires during a later
    test.
    """
    _st = getattr(server_mod, '_state', None)
    if _st is None:
        return
    try:
        with _st._pending_events_lock:
            for timer in list(_st._pending_timers.values()):
                try:
                    timer.cancel()
                except Exception:  # noqa: BLE001
                    pass
            _st._pending_timers.clear()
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
    '[[sources]]\n'
    'name = "errors"\n'
    'path = "docs/errors.md"\n'
    'reconstitute = true\n'
)


# ---------------------------------------------------------------------------
# Abandoned index-writer quiesce — suite-wide seam
# ---------------------------------------------------------------------------
# Threads that keep writing to the index AFTER the call that started them has
# returned, and that no production caller ever joins:
#
# - ``daecore-mcp-*`` -- ``mcp_tool_guard`` runs every tool body on a
#   one-worker ``ThreadPoolExecutor`` under a deadline. On expiry it raises
#   ``McpError`` to the caller and walks away: ``future.cancel()`` cannot stop
#   a future that is already running, and ``executor.shutdown(wait=False)``
#   does not wait. The worker keeps going -- for ``refresh_archive`` that means
#   a full index build that publishes a generation (pointer + activation
#   marker) minutes later, under the environment of a test that finished long
#   ago. In production that is deliberate daemon containment; in one test
#   process it is cross-test corruption.
# - ``daecore-first-build`` / ``daecore-rebuild`` -- daemon threads spawned by
#   ``_get_searcher``/warmup that run the same publishing build kernel and are
#   likewise never joined.
#
# Quiescing on both sides of every test means an abandoned writer is charged to
# the test that abandoned it instead of landing inside a later test's
# assertions. Each thread is waited on at most once, so a genuinely wedged
# worker costs the budget once rather than once per remaining test; when
# nothing is alive (the normal case) this is a bare ``enumerate()`` scan.
#
# Deliberately clock-free. ``Thread.join`` uses the ``time.monotonic`` that
# ``threading`` bound at import, whereas reading the clock here would go
# through whatever ``time.monotonic`` currently is -- and
# ``test_launcher_spawn_budget.py`` patches that module attribute
# process-wide with a finite iterator, so a bare ``time.monotonic()`` in this
# teardown raises StopIteration into an unrelated test.
_ABANDONED_INDEX_WRITER_PREFIXES = (
    'daecore-mcp-',
    'daecore-first-build',
    'daecore-rebuild',
)
_ABANDONED_JOIN_BUDGET_SEC = 60.0
_already_awaited: weakref.WeakSet = weakref.WeakSet()


def quiesce_abandoned_index_writers() -> None:
    """Join every live abandoned index-writer thread, each at most once."""
    for thread in threading.enumerate():
        if not thread.name.startswith(_ABANDONED_INDEX_WRITER_PREFIXES):
            continue
        if thread in _already_awaited or not thread.is_alive():
            continue
        _already_awaited.add(thread)
        thread.join(timeout=_ABANDONED_JOIN_BUDGET_SEC)
