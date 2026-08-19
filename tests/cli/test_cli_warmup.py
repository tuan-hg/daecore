"""Item 14 — pre-flight embedder warmup fires before idle watcher in cmd_serve."""
from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _stub_sqlite_vec():
    if 'sqlite_vec' not in sys.modules:
        mod = types.ModuleType('sqlite_vec')
        mod.load = lambda _conn: None
        mod.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = mod


_stub_sqlite_vec()


def _make_server_stub():
    """Return a minimal daecore.server stub that never imports real MCPServer.

    cmd_serve does `from daecore.server import run_http` and the warmup
    helper does `from daecore.server import _embed` — both must be satisfied
    without triggering the real module-level code that imports MCPServer and
    caches the real mcp singleton (which breaks test_server.py's fake MCPServer
    stub detection when the two test files run in the same process).
    """
    stub = types.ModuleType('daecore.server')
    stub.run_http = lambda host, port: None
    stub._embed = lambda text: [0.0] * 768
    stub._last_request_at = None
    stub._active_request_count = 0
    return stub


def _snapshot_cli_modules() -> dict:
    return {
        name: module
        for name, module in sys.modules.items()
        if name == 'daecore.cli' or name.startswith('daecore.cli.')
    }


def _restore_cli_modules(saved: dict) -> None:
    """Reinstate the exact pre-test ``daecore.cli`` module family.

    Popping only the package object leaves cached submodules bound to a
    stale parent, and every later test that resolves a dotted monkeypatch
    target like ``daecore.cli.approval.approve_binary`` then fails with
    "module 'daecore.cli' has no attribute ...". Restoring the snapshot
    keeps the per-test fresh-import behavior when the file runs standalone
    (an empty snapshot removes what the test imported) without tearing the
    package for the rest of a full-suite run.
    """
    for name in [
        n for n in sys.modules
        if n == 'daecore.cli' or n.startswith('daecore.cli.')
    ]:
        if name not in saved:
            del sys.modules[name]
    sys.modules.update(saved)


class WarmupCallTests:
    """Tests install a lightweight daecore.server stub before importing
    daecore.cli so the real MCPServer is never imported into the test process.
    """

    def setup_method(self, method):
        self._saved_cli = _snapshot_cli_modules()
        # Read through sys.modules rather than importing: this class installs a
        # `daecore.server` stub precisely to keep the real server out of the
        # process, and an import here would defeat that. Absent means unloaded,
        # which means the gate cannot already be armed.
        runtime = sys.modules.get('daecore.server.tool_runtime')
        self._saved_warm_flag = (
            False if runtime is None else runtime._WARM_GATE_ENABLED
        )
        # Install the stub before any import of daecore.cli touches server.
        if 'daecore.server' not in sys.modules:
            sys.modules['daecore.server'] = _make_server_stub()

    def teardown_method(self, method):
        # Driving cmd_serve startup arms the process-wide cold-model admission
        # gate (transport._common_boot -> enable_warm_admission_gate), and
        # nothing disarms it. Left set, every later breach_check tool call in
        # this process is refused as "recall-path cold" — an order-dependent
        # failure in whichever suite happens to run after this one. The
        # server-side tests that arm the gate deliberately already save and
        # restore it; this one arms it as a side effect and must do the same.
        runtime = sys.modules.get('daecore.server.tool_runtime')
        if runtime is not None:
            runtime._WARM_GATE_ENABLED = self._saved_warm_flag
        # Remove only the stub — leave real modules untouched if they were
        # already present before setup_method ran.
        stub = sys.modules.get('daecore.server')
        if stub is not None and not hasattr(stub, 'mcp'):
            # This is the test stub (real module has `mcp` attribute); remove it so
            # subsequent tests get a clean slate.
            del sys.modules['daecore.server']
        _restore_cli_modules(self._saved_cli)

    def test_warmup_fires_on_cmd_serve_startup(self, monkeypatch, tmp_path):
        """cmd_serve starts _preflight_embed_warmup() on its warmup thread."""
        import argparse

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        if sys.platform == 'win32':
            monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
        else:
            monkeypatch.setenv('XDG_RUNTIME_DIR', str(tmp_path / 'xdg-runtime'))
        args = argparse.Namespace(
            host='127.0.0.1',
            port=17424,
            idle_timeout_sec=28800,
            pidfile=str(tmp_path / 'daemon.pid'),
            allow_remote=False,
        )

        warmup_called: list[bool] = []

        def _fake_warmup():
            warmup_called.append(True)

        class FakeThread:
            def __init__(self, *, target, name=None, daemon=None):
                self.target = target
                self.name = name

            def start(self):
                if self.name == 'daecore-warmup':
                    self.target()

            def join(self, timeout=None):
                return None

        with (
            patch('daecore.cli.daemon_commands._resolve_idle_timeout', return_value=28800),
            patch('daecore.cli.daemon_commands._preflight_embed_warmup', side_effect=_fake_warmup),
            patch('daecore.memory.engine.warm_write_classifier'),  # don't build a real ONNX session inline
            patch('daecore.cli.daemon_commands._start_idle_watcher'),
            patch('daecore.cli.daemon_commands._start_heartbeat'),
            patch('threading.Thread', FakeThread),
        ):
            with patch('socket.socket') as mock_sock_cls:
                mock_sock_cls.return_value = MagicMock()
                from daecore.cli.daemon_commands.serve import cmd_serve
                try:
                    cmd_serve(args)
                except (SystemExit, Exception):
                    pass

        assert warmup_called, "_preflight_embed_warmup must be called during cmd_serve"

    def test_warmup_before_idle_watcher(self, monkeypatch, tmp_path):
        """The warmup thread is started before _start_idle_watcher."""
        import argparse

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        if sys.platform == 'win32':
            monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
        else:
            monkeypatch.setenv('XDG_RUNTIME_DIR', str(tmp_path / 'xdg-runtime'))
        args = argparse.Namespace(
            host='127.0.0.1',
            port=17425,
            idle_timeout_sec=28800,
            pidfile=str(tmp_path / 'daemon2.pid'),
            allow_remote=False,
        )

        call_order: list[str] = []

        def _fake_warmup():
            call_order.append('warmup')

        def _fake_watcher(timeout, pidfile):
            call_order.append('watcher')

        class FakeThread:
            def __init__(self, *, target, name=None, daemon=None):
                self.target = target
                self.name = name

            def start(self):
                call_order.append(f'{self.name}:start')
                if self.name == 'daecore-warmup':
                    self.target()

            def join(self, timeout=None):
                # The external lifecycle lease also owns a heartbeat thread.
                # Its release path joins that thread before unlocking; this
                # fake must preserve the Thread teardown protocol even though
                # the ordering test intentionally runs no background worker.
                return None

        with (
            patch('daecore.cli.daemon_commands._resolve_idle_timeout', return_value=28800),
            patch('daecore.cli.daemon_commands._preflight_embed_warmup', side_effect=_fake_warmup),
            patch('daecore.memory.engine.warm_write_classifier'),  # don't build a real ONNX session inline
            patch('daecore.cli.daemon_commands._start_idle_watcher', side_effect=_fake_watcher),
            patch('daecore.cli.daemon_commands._start_heartbeat'),
            patch('threading.Thread', FakeThread),
        ):
            with patch('socket.socket') as mock_sock_cls:
                mock_sock_cls.return_value = MagicMock()
                from daecore.cli.daemon_commands.serve import cmd_serve
                try:
                    cmd_serve(args)
                except (SystemExit, Exception):
                    pass

        warmup_idx = next(
            (i for i, s in enumerate(call_order) if s == 'warmup'), None
        )
        warmup_thread_idx = next(
            (i for i, s in enumerate(call_order) if s == 'daecore-warmup:start'),
            None,
        )
        watcher_idx = next(
            (i for i, s in enumerate(call_order) if s == 'watcher'), None
        )
        assert warmup_thread_idx is not None, "warmup thread must be started"
        assert warmup_idx is not None, "warmup must be called"
        assert watcher_idx is not None, "idle watcher must be started"
        assert warmup_thread_idx < watcher_idx, (
            f"warmup thread (at {warmup_thread_idx}) must start before idle "
            f"watcher (at {watcher_idx}); order={call_order!r}"
        )
        assert warmup_idx < watcher_idx, (
            f"warmup (at {warmup_idx}) must fire before idle watcher "
            f"(at {watcher_idx}); order={call_order!r}"
        )


class WarmupFailureTests:
    """Warmup is best-effort: an embedder fault must not abort startup."""

    def setup_method(self, method):
        self._saved_cli = _snapshot_cli_modules()
        if 'daecore.server' not in sys.modules:
            sys.modules['daecore.server'] = _make_server_stub()

    def teardown_method(self, method):
        stub = sys.modules.get('daecore.server')
        if stub is not None and not hasattr(stub, 'mcp'):
            del sys.modules['daecore.server']
        _restore_cli_modules(self._saved_cli)

    def test_warmup_raises_is_non_fatal(self, monkeypatch, capsys):
        """_preflight_embed_warmup swallows embedder exceptions and returns."""
        # Replace server stub's _embed to raise.
        stub = sys.modules.get('daecore.server')

        def _raising_embed(text):
            raise RuntimeError('synthetic embedder fault')

        stub._embed = _raising_embed

        from daecore.cli.daemon_commands.serve import _preflight_embed_warmup
        # Must not raise.
        _preflight_embed_warmup()
