"""Public standard-Doctor command and schema-4 output contract."""
from __future__ import annotations

import json
from argparse import Namespace

from daecore import exit_codes
from daecore.assurance.contracts import AssuranceArea
from daecore.cli.commands import daemon as daemon_commands
from daecore.doctor.standard.contracts import CheckResult, DoctorVerdict
from daecore.doctor.standard.engine import assemble_standard_result


def _args(**overrides) -> Namespace:
    values = {
        "json": True,
        "verbose": False,
        "deep": False,
        "project_root": None,
    }
    values.update(overrides)
    return Namespace(**values)


def _result(*, verdict: DoctorVerdict = DoctorVerdict.PASS):
    checks = tuple(
        CheckResult(
            check_id=f"test.health.{index}",
            name=f"Proof {index}",
            area=area,
            verdict=(verdict if index == 0 else DoctorVerdict.PASS),
            reason_code=("proof_failed" if verdict is DoctorVerdict.FAILED and index == 0 else None),
        )
        for index, area in enumerate(AssuranceArea)
    )
    return assemble_standard_result(
        checks, completed=True, evidence_persisted=True, duration_ms=17
    )


def test_doctor_json_emits_schema_four_without_legacy_ok(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "daecore.cli.commands.daemon.doctor.run_standard_doctor",
        lambda **_kwargs: _result(),
    )

    code = daemon_commands.cmd_doctor(_args())
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.OK
    assert payload["schema_version"] == 4
    assert payload["completed"] is True
    assert payload["verdict"] == "pass"
    assert payload["evidence_persisted"] is True
    assert len(payload["areas"]) == 9
    assert "ok" not in payload


def test_failed_health_is_a_complete_report_with_nonzero_exit(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "daecore.cli.commands.daemon.doctor.run_standard_doctor",
        lambda **_kwargs: _result(verdict=DoctorVerdict.FAILED),
    )

    code = daemon_commands.cmd_doctor(_args())
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.FAILED
    assert payload["completed"] is True
    assert payload["verdict"] == "failed"


def test_attention_only_keeps_the_public_exit_zero(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "daecore.cli.commands.daemon.doctor.run_standard_doctor",
        lambda **_kwargs: _result(verdict=DoctorVerdict.ATTENTION),
    )

    code = daemon_commands.cmd_doctor(_args(json=False))

    assert code == exit_codes.OK
    rendered = capsys.readouterr().out
    assert "Daecore Doctor" not in rendered
    assert "Runtime & configuration " in rendered
    assert "..." in rendered


def test_stale_evidence_is_explained_as_old_proof_not_a_detected_fault(
    monkeypatch, capsys,
) -> None:
    observed_at = "2026-08-30T01:02:03Z"
    checks = tuple(
        CheckResult(
            check_id=f"test.health.{index}",
            name=f"Proof {index}",
            area=area,
            verdict=(DoctorVerdict.FAILED if index == 0 else DoctorVerdict.PASS),
            reason_code=("evidence_stale" if index == 0 else None),
            action=("Run daecore doctor --deep for current evidence." if index == 0 else None),
            observed_at=(observed_at if index == 0 else None),
        )
        for index, area in enumerate(AssuranceArea)
    )
    result = assemble_standard_result(
        checks, completed=True, evidence_persisted=True, duration_ms=17,
    )
    monkeypatch.setattr(
        "daecore.cli.commands.daemon.doctor.run_standard_doctor",
        lambda **_kwargs: result,
    )

    code = daemon_commands.cmd_doctor(_args(json=False))
    rendered = capsys.readouterr().out

    assert code == exit_codes.FAILED
    assert "UNVERIFIED" in rendered
    assert "Health evidence needs refreshing." in rendered
    assert observed_at not in rendered
    assert "Action: Run daecore doctor --deep for current evidence." in rendered
    assert "1 component could not be proven current" in rendered
    assert "1 component failed" not in rendered

    code = daemon_commands.cmd_doctor(_args(json=False, verbose=True))
    detailed = capsys.readouterr().out
    assert code == exit_codes.FAILED
    assert "does not mean this component is broken" in detailed
    assert f"Last checked: {observed_at}" in detailed
    assert "Action: Run daecore doctor --deep for current evidence." in detailed
    assert "1 component failed" not in detailed


def test_a_disabled_installation_is_named_and_keeps_the_public_exit_zero(
    monkeypatch, capsys,
) -> None:
    checks = tuple(
        CheckResult(
            check_id=f"test.health.{index}",
            name=f"Proof {index}",
            area=area,
            verdict=DoctorVerdict.NOT_APPLICABLE,
            reason_code="installation_disabled",
            action="Run `daecore enable` to resume health monitoring, then `daecore doctor`.",
        )
        for index, area in enumerate(AssuranceArea)
    )
    result = assemble_standard_result(
        checks, completed=True, evidence_persisted=True, duration_ms=17,
    )
    monkeypatch.setattr(
        "daecore.cli.commands.daemon.doctor.run_standard_doctor",
        lambda **_kwargs: result,
    )

    code = daemon_commands.cmd_doctor(_args(json=False))
    rendered = capsys.readouterr().out

    assert code == exit_codes.OK
    assert "Daecore is disabled on this machine" in rendered
    assert "9 components paused while Daecore is disabled" in rendered
    assert "not applicable" not in rendered
    assert "does not mean this component is broken" in rendered

    monkeypatch.setattr(
        "daecore.cli.commands.daemon.doctor.run_standard_doctor",
        lambda **_kwargs: result,
    )
    code = daemon_commands.cmd_doctor(_args())
    payload = json.loads(capsys.readouterr().out)
    assert code == exit_codes.OK
    assert payload["verdict"] == "not_applicable"
    assert {
        check["reason_code"] for area in payload["areas"] for check in area["checks"]
    } == {"installation_disabled"}


def test_a_paused_check_inside_a_proven_component_stays_visible(
    monkeypatch, capsys,
) -> None:
    """One paused check next to a proven one reads the component as paused,
    not proven, and the paused check is listed; the other components pass."""
    areas = tuple(AssuranceArea)
    checks = tuple(
        CheckResult(
            check_id=f"test.health.{index}",
            name=f"Proof {index}",
            area=area,
            verdict=DoctorVerdict.PASS,
        )
        for index, area in enumerate(areas)
    ) + (
        CheckResult(
            check_id="test.health.paused",
            name="Daemon liveness proof",
            area=areas[0],
            verdict=DoctorVerdict.NOT_APPLICABLE,
            reason_code="installation_disabled",
            action="Run `daecore enable` to resume health monitoring, then `daecore doctor`.",
        ),
    )
    result = assemble_standard_result(
        checks, completed=True, evidence_persisted=True, duration_ms=17,
    )
    monkeypatch.setattr(
        "daecore.cli.commands.daemon.doctor.run_standard_doctor",
        lambda **_kwargs: result,
    )

    code = daemon_commands.cmd_doctor(_args(json=False))
    rendered = capsys.readouterr().out

    assert code == exit_codes.OK
    assert "Daecore is disabled on this machine" in rendered
    assert "Daemon liveness proof" in rendered
    assert "1 component paused while Daecore is disabled" in rendered

    monkeypatch.setattr(
        "daecore.cli.commands.daemon.doctor.run_standard_doctor",
        lambda **_kwargs: result,
    )
    code = daemon_commands.cmd_doctor(_args())
    payload = json.loads(capsys.readouterr().out)
    assert code == exit_codes.OK
    assert payload["verdict"] == "not_applicable"
    verdicts = {
        area["verdict"]
        for area in payload["areas"]
        if any(check["reason_code"] == "installation_disabled" for check in area["checks"])
    }
    assert verdicts == {"not_applicable"}
    assert sum(area["verdict"] == "pass" for area in payload["areas"]) == len(areas) - 1
