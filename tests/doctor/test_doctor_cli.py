from __future__ import annotations

import argparse
import json

import pytest


@pytest.fixture(autouse=True)
def _installed(monkeypatch):
    """These results come from a set-up installation; zero-state has its own test."""
    monkeypatch.setattr('daecore.status.snapshot.setup_absent', lambda: False)


def test_doctor_keeps_the_existing_full_campaign_operation_identity():
    from daecore.cli.parser.builder import build_parser
    from daecore.operations.registry import operation_type_for_cli

    args = build_parser().parse_args(['doctor'])
    assert operation_type_for_cli(args) == 'daecore.cli.doctor.deep'


@pytest.mark.parametrize("flag", ["--deep", "--all", "--fix", "--no-repair", "--yes", "--dry-run"])
def test_retired_doctor_repair_flags_are_unparseable(flag) -> None:
    from daecore.cli.parser.builder import build_parser

    with pytest.raises(SystemExit) as raised:
        build_parser().parse_args(["doctor", flag])
    assert raised.value.code == 2


def test_command_routes_machine_output_without_repair_controls(monkeypatch, capsys) -> None:
    from daecore import exit_codes
    from daecore.cli.commands.doctor import cmd_doctor
    from daecore.doctor.contracts import DoctorVerdict
    from tests._helpers.doctor import doctor_result

    calls = []
    monkeypatch.setattr(
        "daecore.doctor.session.run_doctor",
        lambda **kwargs: calls.append(kwargs) or doctor_result(DoctorVerdict.FAILED),
    )
    args = argparse.Namespace(json=True, verbose=False)

    assert cmd_doctor(args) == exit_codes.FAILED
    assert calls[0] == {"config_override": None, "show_progress": False}
    payload = json.loads(capsys.readouterr().out)
    assert payload['verdict'] == 'failed'
    assert payload['command'] == 'doctor' and 'ok' not in payload
    assert payload['scan']['completeness'] == 'complete'


def test_failure_reports_real_elapsed_time(monkeypatch, capsys) -> None:
    from daecore import exit_codes
    from daecore.cli.commands.doctor import cmd_doctor

    monkeypatch.setattr(
        "daecore.doctor.session.run_doctor",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("proof failed")),
    )
    monkeypatch.setattr(
        'daecore.cli.commands.doctor.time.monotonic',
        iter((10.0, 10.375)).__next__,
    )
    args = argparse.Namespace(json=True, verbose=False)

    assert cmd_doctor(args) == exit_codes.FAILED
    assert '"duration_ms": 375' in capsys.readouterr().out
