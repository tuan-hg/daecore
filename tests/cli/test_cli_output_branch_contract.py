"""Real-handler evidence for human-data and machine-data output branches.

These tests deliberately exercise the command handlers, not only the shared
renderer.  The state matrix composes these command-specific channel checks
with the terminal-tier renderer snapshots.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.cli import (
    daemon_commands,
    exit_codes,
)


def _doctor_args(**overrides):
    values = {
        "json": False,
        "project_root": None,
        "deep": False,
        "verbose": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_doctor_human_report_is_flat_and_closes_with_timed_verdict(
    monkeypatch, capsys,
):
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.standard.contracts import (
        AreaResult,
        DoctorResult,
        DoctorVerdict,
    )

    result = DoctorResult(
        completed=True,
        verdict=DoctorVerdict.PASS,
        evidence_persisted=True,
        areas=tuple(
            AreaResult(area.value, DoctorVerdict.PASS, ())
            for area in AssuranceArea
        ),
        duration_ms=0,
    )
    monkeypatch.setattr(
        "daecore.cli.daemon_commands.doctor.run_standard_doctor",
        lambda **_kwargs: result,
    )

    code = daemon_commands.cmd_doctor(_doctor_args())

    rendered = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "Daecore Doctor" not in rendered
    assert "Runtime & configuration " in rendered
    assert "..." in rendered
    assert "lifecycle:" not in rendered
    assert "All 9 components passed" in rendered
    assert "0.0s" in rendered


@pytest.mark.parametrize("verb", ["enable", "disable"])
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
        "daecore.sentinel.lifecycle.is_disabled",
        lambda **_kwargs: verb == "disable",
    )
    # A disabled sentinel no-op still reconciles shutdown. Enabling merely
    # removes the fence and leaves startup to the next real demand.
    if verb == "enable":
        monkeypatch.setattr(
            "daecore.sentinel.lifecycle.enable", lambda **_kwargs: [result]
        )
        handler = daemon_commands.cmd_enable
    else:
        monkeypatch.setattr(
            "daecore.sentinel.lifecycle.disable", lambda **_kwargs: [result]
        )
        monkeypatch.setattr(
            daemon_commands,
            "_stop_daemon_for_lifecycle",
            lambda: SimpleNamespace(status="absent", detail="already down"),
        )
        handler = daemon_commands.cmd_disable

    code = handler(
        SimpleNamespace(
            project_root=tmp_path, scope="user", reason=None,
        )
    )

    rendered = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "lifecycle:" not in rendered
    assert f"already {verb}d" in rendered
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
        "daecore.sentinel.lifecycle.is_disabled",
        lambda **_kwargs: verb == "disable",
    )
    monkeypatch.setattr(
        "daecore.sentinel.lifecycle.disable", lambda **_kwargs: [result]
    )
    monkeypatch.setattr(
        daemon_commands,
        "_stop_daemon_for_lifecycle",
        lambda: SimpleNamespace(status="stopped", detail="was reachable; now down"),
    )
    handler = daemon_commands.cmd_disable

    code = handler(
        SimpleNamespace(
            project_root=tmp_path, scope="user", reason=None,
        )
    )

    rendered = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "lifecycle:" not in rendered
    assert f"already {verb}d" in rendered
