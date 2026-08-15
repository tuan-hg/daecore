"""Public standard-Doctor command and schema-3 output contract."""
from __future__ import annotations

import json
from argparse import Namespace

from daecore.assurance.contracts import AssuranceArea
from daecore.cli import daemon_commands, exit_codes
from daecore.doctor.standard.contracts import CheckResult, DoctorVerdict
from daecore.doctor.standard.engine import assemble_standard_result


def _args(**overrides) -> Namespace:
    values = {
        "json": True,
        "fix": False,
        "verbose": False,
        "yes": False,
        "dry_run": False,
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


def test_doctor_json_emits_schema_three_without_legacy_ok(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "daecore.cli.daemon_commands.doctor.run_standard_doctor",
        lambda **_kwargs: _result(),
    )

    code = daemon_commands.cmd_doctor(_args())
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.OK
    assert payload["schema_version"] == 3
    assert payload["completed"] is True
    assert payload["verdict"] == "pass"
    assert payload["evidence_persisted"] is True
    assert len(payload["areas"]) == 9
    assert "ok" not in payload


def test_failed_health_is_a_complete_report_with_nonzero_exit(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "daecore.cli.daemon_commands.doctor.run_standard_doctor",
        lambda **_kwargs: _result(verdict=DoctorVerdict.FAILED),
    )

    code = daemon_commands.cmd_doctor(_args())
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.FAILED
    assert payload["completed"] is True
    assert payload["verdict"] == "failed"


def test_attention_only_keeps_the_public_exit_zero(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "daecore.cli.daemon_commands.doctor.run_standard_doctor",
        lambda **_kwargs: _result(verdict=DoctorVerdict.ATTENTION),
    )

    code = daemon_commands.cmd_doctor(_args(json=False))

    assert code == exit_codes.OK
    rendered = capsys.readouterr().out
    assert "Daecore Doctor" not in rendered
    assert "Runtime & configuration " in rendered
    assert "..." in rendered
