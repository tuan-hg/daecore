"""Launcher proxy hand-off: a trusted route delegates to the native-free relay.

The launcher no longer carries an SDK proxy stack of its own. It keeps the
pre-attach discipline (trust checks, replacement, spawn lock) and then hands the
stdio pump to the relay's transport, which owns reconnection, daemon recovery
and the at-most-once ``tools/call`` contract. What has to stay pinned here is
the seam itself: the relay is driven with the endpoint the launcher resolved,
the readiness diagnostic starts without gating the pump, and a relay that
raises exits hard instead of falling back to an orphaned in-process server.

The launcher imports ``daecore.relay_support.transport`` inside the hand-off, so
the seam is the real source module -- not an attribute on the file-loaded
launcher copy -- and the route is driven through ``main()`` with the owner's
trust decision pinned.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from daecore.daemon import process_control as control
from daecore.relay_support import identity, transport
from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND
from tests._helpers.broken_stream import BrokenStream, full_stderr_pipe
from tests.relay._attachment_support import current_pidfile_document, write_pidfile
from tests.relay._http import install_json_transport
from tests.scripts.mcp_launcher._support import load_launcher

URL = "http://127.0.0.1:7424/mcp"
HOST = "127.0.0.1"
PORT = 7424


class _RelayRecorder:
    """Records every relay entry point the hand-off is expected to drive."""

    def __init__(self, *, run_error=None):
        self.calls: list[str] = []
        self.run_kwargs: dict | None = None
        self.reporter_args: tuple | None = None
        self._run_error = run_error

    def force_utf8_stdio(self) -> None:
        self.calls.append("force_utf8_stdio")

    def start_parent_watchdog(self) -> None:
        self.calls.append("start_parent_watchdog")

    def start_readiness_reporter(self, host, port, timeout_sec, *, label):
        self.calls.append("start_readiness_reporter")
        self.reporter_args = (host, port, timeout_sec, label)
        return object()

    def run_relay(self, **kwargs):
        self.calls.append("run_relay")
        self.run_kwargs = kwargs
        if self._run_error is not None:
            raise self._run_error


def _install(monkeypatch, recorder: _RelayRecorder) -> _RelayRecorder:
    """Patch the live relay module the launcher imports at call time.

    Patching the launcher module instead would silently no-op: the import
    inside the hand-off resolves the real module every call, so a stale
    seam would let the genuine ``run_relay`` block on stdin.
    """
    monkeypatch.setattr(transport, "force_utf8_stdio", recorder.force_utf8_stdio)
    monkeypatch.setattr(transport, "start_parent_watchdog", recorder.start_parent_watchdog)
    monkeypatch.setattr(
        transport,
        "start_readiness_reporter",
        recorder.start_readiness_reporter,
    )
    monkeypatch.setattr(transport, "run_relay", recorder.run_relay)
    return recorder


def _trusted_route(monkeypatch, *, explicit: bool = False) -> None:
    """A resolved endpoint whose daemon the owner already trusts."""
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.setenv("DAECORE_DAEMON_MODE", "auto")
    monkeypatch.setattr(control, "resolve_endpoint", lambda: (URL, HOST, PORT, explicit))
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(control, "daemon_trusted", lambda *_a, **_k: True)


def test_proxy_hard_passes_the_operator_explicit_decision_to_the_relay(monkeypatch, tmp_path):
    """Only an operator-named endpoint may receive bare frames.

    The relay treats a caller-supplied URL as explicit unless told otherwise,
    so the launcher must forward its own resolution: a resolved default
    endpoint stays unmarked and may spawn, an explicit one is marked and
    never spawns.
    """
    launcher = load_launcher(monkeypatch, tmp_path)

    _trusted_route(monkeypatch)
    recorder = _install(monkeypatch, _RelayRecorder())
    launcher.main()
    assert recorder.run_kwargs["explicit"] is False
    assert recorder.run_kwargs["allow_spawn"] is True

    _trusted_route(monkeypatch, explicit=True)
    recorder = _install(monkeypatch, _RelayRecorder())
    launcher.main()
    assert recorder.run_kwargs["explicit"] is True
    assert recorder.run_kwargs["allow_spawn"] is False


def test_proxy_hard_drives_the_relay_with_the_resolved_endpoint(monkeypatch, tmp_path):
    """The relay pump receives the endpoint the launcher already validated.

    Re-resolving inside the relay would discard the launcher's trust decision;
    the url/host/port it proxies must be exactly the ones it checked.
    """
    launcher = load_launcher(monkeypatch, tmp_path)
    _trusted_route(monkeypatch)
    recorder = _install(monkeypatch, _RelayRecorder())

    launcher.main()

    assert recorder.run_kwargs is not None
    assert recorder.run_kwargs["url"] == URL
    assert recorder.run_kwargs["host"] == HOST
    assert recorder.run_kwargs["port"] == PORT
    # The spawn budget is operator-configurable; only its usability is pinned.
    assert recorder.run_kwargs["spawn_timeout"] > 0


def test_proxy_hard_starts_readiness_observation_without_gating_the_pump(
    monkeypatch, tmp_path,
):
    """The diagnostic is launched before the pump but never awaited there."""
    launcher = load_launcher(monkeypatch, tmp_path)
    _trusted_route(monkeypatch)
    recorder = _install(monkeypatch, _RelayRecorder())

    launcher.main()

    assert recorder.calls == [
        "force_utf8_stdio",
        "start_parent_watchdog",
        "start_readiness_reporter",
        "run_relay",
    ]
    host, port, timeout_sec, label = recorder.reporter_args
    assert (host, port) == (HOST, PORT)
    assert timeout_sec > 0
    assert label == 'daecore launcher'


def test_proxy_hard_reports_a_failed_readiness_boundary_and_still_serves(
    monkeypatch, tmp_path, capsys,
):
    """A failed boundary names the repair on stderr but keeps MCP connected.

    Withholding the pump would leave the host with a dead MCP server; serving
    lets each recall return the daemon's own structured refusal instead.
    """
    write_pidfile(tmp_path, current_pidfile_document(port=1))
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(identity, 'read_daemon_health',
                        lambda *_a, **_k: {'pid': 4321, 'version': 'test', 'drain': {}})
    install_json_transport(monkeypatch, lambda path, _payload, _timeout: (
        200, {'readiness': {'phase': 'failed', 'repair': MODEL_REPAIR_COMMAND,
                            'detail': 'embedder unavailable'}},
    ))

    reporter = transport.start_readiness_reporter(
        HOST, 1, 1.0, label='daecore launcher',
    )
    reporter.join(timeout=5)

    stderr = capsys.readouterr().err
    notice = [line for line in stderr.splitlines() if "Daecore is not ready" in line]
    assert len(notice) == 1
    assert MODEL_REPAIR_COMMAND in notice[0]
    assert "embedder unavailable" in notice[0]
    assert not reporter.is_alive()


def test_proxy_hard_stays_quiet_when_readiness_is_unavailable(monkeypatch, tmp_path, capsys):
    """A newer-schema daemon has no boundary (``None``); that is not a failure."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    write_pidfile(tmp_path, current_pidfile_document(schema=999, port=1))

    reporter = transport.start_readiness_reporter(
        HOST, 1, 1.0, label='daecore launcher',
    )
    reporter.join(timeout=5)

    assert "is not ready" not in capsys.readouterr().err
    assert not reporter.is_alive()


@pytest.mark.parametrize('stream_state', ['open', 'closed', 'broken-pipe'])
def test_proxy_hard_exits_hard_when_the_relay_raises(monkeypatch, tmp_path, capsys, stream_state):
    """A relay failure exits 2 with a named cause -- never a silent in-process
    fallback, which is how orphaned daecore instances used to accumulate."""
    launcher = load_launcher(monkeypatch, tmp_path)
    _trusted_route(monkeypatch)
    _install(monkeypatch, _RelayRecorder(run_error=RuntimeError("boom")))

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
    _install(monkeypatch, _RelayRecorder(run_error=RuntimeError('boom')))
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
    from daecore.relay_support import startup

    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setenv('DAECORE_DAEMON_MODE', mode)
    monkeypatch.setattr(launcher, '_update_in_progress', lambda: True)
    monkeypatch.setattr(startup, 'update_in_progress', lambda _home: True)
    monkeypatch.setattr(startup, 'native_lifecycle_state', lambda: 'enabled')
    monkeypatch.setenv('DAECORE_DAEMON_URL', URL)
    recorder = _install(monkeypatch, _RelayRecorder())

    def forbidden(*args, **kwargs):
        pytest.fail('update attempted to spawn or start an in-process server')

    monkeypatch.setattr(control, 'spawn_and_wait', forbidden)
    monkeypatch.setattr(startup, 'maybe_spawn_daemon', forbidden)
    monkeypatch.setattr(launcher, '_run_in_process_stdio', forbidden)
    if mode == 'off':
        with pytest.raises(SystemExit) as caught:
            launcher.main()
        assert caught.value.code == 2
        assert recorder.run_kwargs is None
    else:
        launcher.main()
        assert recorder.run_kwargs['url'] == URL
        assert recorder.run_kwargs['hold_conversation'] is True
