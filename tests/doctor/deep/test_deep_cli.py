from __future__ import annotations

import argparse

import pytest


@pytest.mark.parametrize(
    ("flags", "operation_type"),
    [
        ((), "daecore.cli.doctor.standard"),
        (("--deep",), "daecore.cli.doctor.deep"),
    ],
)
def test_doctor_operation_type_has_one_standard_and_one_deep_contract(
    flags,
    operation_type,
) -> None:
    from daecore.cli.parser.builder import build_parser
    from daecore.operations.registry import operation_type_for_cli

    args = build_parser().parse_args(["doctor", *flags])
    assert operation_type_for_cli(args) == operation_type


@pytest.mark.parametrize("flag", ["--fix", "--no-repair", "--yes", "--dry-run"])
def test_retired_doctor_repair_flags_are_unparseable(flag) -> None:
    from daecore.cli.parser.builder import build_parser

    with pytest.raises(SystemExit) as raised:
        build_parser().parse_args(["doctor", flag])
    assert raised.value.code == 2


def test_deep_command_routes_machine_output_without_repair_controls(monkeypatch) -> None:
    from daecore.cli import exit_codes
    from daecore.cli.daemon_commands.doctor import cmd_doctor
    from daecore.doctor.standard.contracts import DoctorVerdict

    class Result:
        verdict = DoctorVerdict.FAILED
        completed = True

    calls = []
    monkeypatch.setattr(
        "daecore.doctor.deep.run_deep_doctor",
        lambda **kwargs: calls.append(kwargs) or Result(),
    )
    monkeypatch.setattr(
        "daecore.doctor.deep.render_json",
        lambda result, **_kwargs: calls.append(("json", result)),
    )
    args = argparse.Namespace(json=True, verbose=False, deep=True)

    assert cmd_doctor(args) == exit_codes.FAILED
    assert calls[0] == {"config_override": None, "show_progress": False}
    assert calls[1][0] == "json"


def test_deep_failure_reports_real_elapsed_time(monkeypatch, capsys) -> None:
    from daecore.cli import exit_codes
    from daecore.cli.daemon_commands.doctor import cmd_doctor

    monkeypatch.setattr(
        "daecore.doctor.deep.run_deep_doctor",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("proof failed")),
    )
    monkeypatch.setattr(
        "daecore.cli.daemon_commands.doctor.time.monotonic",
        iter((10.0, 10.375)).__next__,
    )
    args = argparse.Namespace(json=True, verbose=False, deep=True)

    assert cmd_doctor(args) == exit_codes.FAILED
    assert '"duration_ms": 375' in capsys.readouterr().out
