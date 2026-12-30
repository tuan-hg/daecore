"""The console checks a trusted endpoint, hands off to Rust and never silently falls back."""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from daecore.daemon import spawning, trust
from daecore.relay_support import identity
from tests._helpers.broken_stream import BrokenStream, full_stderr_pipe
from tests.scripts.mcp_launcher._support import load_launcher

URL = "http://127.0.0.1:7424/mcp"
HOST = "127.0.0.1"
PORT = 7424


def _observe(launcher, monkeypatch, error=None):
    captured = {}

    def run(**kwargs):
        captured.update(kwargs)
        if error:
            raise error

    monkeypatch.setattr(launcher, '_run_connection', run)
    return captured


def _trusted_route(monkeypatch, *, explicit: bool = False) -> None:
    """A resolved endpoint whose daemon the owner already trusts."""
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(trust, "resolve_endpoint", lambda: (URL, HOST, PORT, explicit))
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(trust, "daemon_trusted", lambda *_a, **_k: True)


@pytest.mark.parametrize('explicit', [True, False])
def test_proxy_hard_passes_the_validated_endpoint_to_the_connection(monkeypatch, tmp_path, explicit):
    launcher = load_launcher(monkeypatch, tmp_path)
    _trusted_route(monkeypatch, explicit=explicit)
    captured = _observe(launcher, monkeypatch)
    launcher.main()
    assert captured == {'url': URL, 'host': HOST, 'port': PORT, 'explicit_url': explicit,
                        'observer': captured['observer']}
    assert isinstance(captured['observer'], launcher._RelayTelemetry)


@pytest.mark.parametrize('stream_state', ['open', 'closed', 'broken-pipe'])
def test_proxy_hard_exits_hard_when_the_relay_raises(monkeypatch, tmp_path, capsys, stream_state):
    """A relay failure exits 2 with a named cause -- never a silent in-process
    fallback, which is how orphaned daecore instances used to accumulate."""
    launcher = load_launcher(monkeypatch, tmp_path)
    _trusted_route(monkeypatch)
    _observe(launcher, monkeypatch, RuntimeError('boom'))

    with monkeypatch.context() as patch:
        if stream_state != 'open':
            error = ValueError('closed') if stream_state == 'closed' else BrokenPipeError('gone')
            patch.setattr(sys, 'stderr', BrokenStream(error))
        with pytest.raises(SystemExit) as exc:
            launcher.main()

    assert exc.value.code == 2
    captured = capsys.readouterr()
    if stream_state == 'open':
        assert URL in captured.err
        assert "failed (boom)" in captured.err and "RuntimeError" not in captured.err
    assert captured.out == ''


def test_proxy_failure_exits_before_a_full_stderr_pipe_is_drained(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    _trusted_route(monkeypatch)
    _observe(launcher, monkeypatch, RuntimeError('boom'))
    with ThreadPoolExecutor(max_workers=1) as worker:
        with full_stderr_pipe(monkeypatch):
            future = worker.submit(launcher.main)
            with pytest.raises(SystemExit) as caught:
                future.result(timeout=1)
            assert caught.value.code == 2


@pytest.mark.parametrize('mode', ['auto', 'force', 'off'])
def test_console_launcher_uses_the_same_update_relay_except_for_explicit_in_process_mode(
    monkeypatch, tmp_path, mode,
):
    from daecore.relay_support import start_barriers, startup

    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setenv('DAECORE_DAEMON_MODE', mode)
    monkeypatch.setattr(launcher, '_update_in_progress', lambda: True)
    monkeypatch.setattr(start_barriers, 'update_in_progress', lambda _home: True)
    monkeypatch.setattr(start_barriers, 'native_lifecycle_state', lambda: 'enabled')
    monkeypatch.setenv('DAECORE_DAEMON_URL', URL)
    recorder = _observe(launcher, monkeypatch)

    def forbidden(*args, **kwargs):
        pytest.fail('update attempted to spawn or start an in-process server')

    monkeypatch.setattr(spawning, 'spawn_and_wait', forbidden)
    monkeypatch.setattr(startup, 'maybe_spawn_daemon', forbidden)
    monkeypatch.setattr(launcher, '_run_in_process_stdio', forbidden)
    if mode == 'off':
        with pytest.raises(SystemExit) as caught:
            launcher.main()
        assert caught.value.code == 2
        assert not recorder
    else:
        launcher.main()
        assert recorder == {'url': None, 'host': None, 'port': None, 'explicit_url': False, 'observer': None}
