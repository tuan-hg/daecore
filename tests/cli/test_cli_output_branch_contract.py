"""Real-handler evidence for human-data and machine-data output branches.

These tests deliberately exercise the command handlers, not only the shared
renderer.  The state matrix composes these command-specific channel checks
with the terminal-tier renderer snapshots.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import daecore.cli.commands.lifecycle as lifecycle_commands
import daecore.daemon.disable as daemon_control
from daecore import exit_codes


@pytest.mark.parametrize("verb", ["disable"])
def test_lifecycle_toggle_noop_is_one_flat_timed_verdict(
    tmp_path, monkeypatch, capsys, verb,
):
    result = SimpleNamespace(
        status="noop",
        scope="user",
        target_path=tmp_path / "disabled",
        detail="already in the requested state",
    )
    monkeypatch.setattr(
        "daecore.enablement.is_disabled",
        lambda **_kwargs: verb == "disable",
    )
    # A disabled sentinel no-op still reconciles shutdown. Enable has no no-op:
    # it restarts the daemon even when already enabled.
    monkeypatch.setattr(
        "daecore.enablement.disable", lambda **_kwargs: [result]
    )
    monkeypatch.setattr(
        daemon_control,
        'stop_disabled_daemon',
        lambda: SimpleNamespace(status="absent", detail="already down"),
    )
    handler = lifecycle_commands.cmd_disable

    code = handler(
        SimpleNamespace(
            project_root=tmp_path, scope="user", reason=None,
        )
    )

    rendered = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "  Disable Daecore\n" not in rendered
    assert f"Already {verb}d" in rendered
    assert "0.0s" in rendered


@pytest.mark.parametrize("verb", ["disable"])
def test_lifecycle_toggle_noop_daemon_repair_is_still_flat(
    tmp_path, monkeypatch, capsys, verb,
):
    """A no-op sentinel whose daemon needed repair still renders flat.

    The sentinel not changing is not proof the daemon already matched it — a
    prior run may have written the disable sentinel and then failed to stop
    the daemon. That repair surfaces as an extra line, but the verdict stays the
    single-command flat form (no `term.lifecycle` rail), since only the
    already-mismatched-sentinel path escalates to the rail.
    """
    result = SimpleNamespace(
        status="noop",
        scope="user",
        target_path=tmp_path / "disabled",
        detail="already in the requested state",
    )
    monkeypatch.setattr(
        "daecore.enablement.is_disabled",
        lambda **_kwargs: verb == "disable",
    )
    monkeypatch.setattr(
        "daecore.enablement.disable", lambda **_kwargs: [result]
    )
    monkeypatch.setattr(
        daemon_control,
        'stop_disabled_daemon',
        lambda: SimpleNamespace(status="stopped", detail="was reachable; now down"),
    )
    handler = lifecycle_commands.cmd_disable

    code = handler(
        SimpleNamespace(
            project_root=tmp_path, scope="user", reason=None,
        )
    )

    rendered = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "  Disable Daecore\n" not in rendered
    assert f"Already {verb}d" in rendered
