"""Demand-start convergence for daemon-backed CLI retrieval."""
from __future__ import annotations

from tests.scripts.mcp_launcher._support import load_launcher


def test_demand_start_holds_the_spawn_lock_and_rechecks_under_it(
    monkeypatch,
    tmp_path,
) -> None:
    launcher = load_launcher(monkeypatch, tmp_path)
    # Initial probe, post-recovery probe, then the lock-held convergence probe.
    trusted = iter((False, False, False))
    released: list[int] = []
    spawned: list[float] = []
    monkeypatch.setattr(
        launcher,
        '_resolve_daemon_url',
        lambda: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    )
    monkeypatch.setattr(
        launcher,
        '_daemon_alive_and_trusted',
        lambda *_args, **_kwargs: next(trusted),
    )
    monkeypatch.setattr(launcher, '_acquire_spawn_lock', lambda **_kwargs: 41)
    monkeypatch.setattr(launcher, '_release_spawn_lock', released.append)
    monkeypatch.setattr(launcher, '_tcp_alive', lambda *_args, **_kwargs: False)
    monkeypatch.setattr(
        launcher,
        '_spawn_and_wait_with_backoff',
        lambda *_args, **kwargs: spawned.append(kwargs['budget_sec']) or True,
    )

    endpoint = launcher.ensure_daemon_for_demand(budget_sec=10)

    assert endpoint == ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False)
    assert len(spawned) == 1 and 0 < spawned[0] <= 10
    assert released == [41]


def test_demand_start_waits_for_the_peer_when_the_spawn_lock_is_owned(
    monkeypatch,
    tmp_path,
) -> None:
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setattr(
        launcher,
        '_resolve_daemon_url',
        lambda: ('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    )
    monkeypatch.setattr(
        launcher,
        '_daemon_alive_and_trusted',
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(launcher, '_acquire_spawn_lock', lambda **_kwargs: None)
    monkeypatch.setattr(launcher, '_peer_spawn_wait_timeout', lambda: 30.0)
    monkeypatch.setattr(launcher, '_wait_for_daemon', lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        launcher,
        '_spawn_and_wait_with_backoff',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError('the peer owns spawning'),
        ),
    )

    endpoint = launcher.ensure_daemon_for_demand(budget_sec=10)

    assert endpoint[-1] is False


def test_demand_start_never_spawns_for_an_explicit_remote_endpoint(
    monkeypatch,
    tmp_path,
) -> None:
    launcher = load_launcher(monkeypatch, tmp_path)
    monkeypatch.setattr(
        launcher,
        '_resolve_daemon_url',
        lambda: ('https://example.test/mcp', 'example.test', 443, True),
    )
    monkeypatch.setattr(
        launcher,
        '_daemon_alive_and_trusted',
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        launcher,
        '_acquire_spawn_lock',
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError('an explicit endpoint cannot authorize local spawn'),
        ),
    )

    try:
        launcher.ensure_daemon_for_demand(budget_sec=10)
    except RuntimeError as exc:
        assert 'explicit daemon endpoint' in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError('an unavailable explicit endpoint must be refused')
