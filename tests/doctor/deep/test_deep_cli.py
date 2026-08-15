from __future__ import annotations

import argparse

import pytest


@pytest.mark.parametrize(
    ("flags", "operation_type"),
    [
        ((), "daecore.cli.doctor.standard"),
        (("--deep",), "daecore.cli.doctor.deep"),
        (("--fix",), "daecore.cli.doctor.fix"),
    ],
)
def test_doctor_operation_type_distinguishes_each_execution_contract(
    flags,
    operation_type,
) -> None:
    from daecore.cli.parser.builder import build_parser
    from daecore.operations.registry import operation_type_for_cli

    args = build_parser().parse_args(["doctor", *flags])

    assert operation_type_for_cli(args) == operation_type


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"no_repair": True}, "--no-repair requires --deep"),
        ({"yes": True}, "--yes requires --fix"),
        ({"dry_run": True}, "--dry-run requires --fix"),
    ],
)
def test_doctor_rejects_orphaned_mode_options_before_running(
    monkeypatch,
    values,
    message,
) -> None:
    from daecore.cli import exit_codes
    from daecore.cli.daemon_commands.doctor import cmd_doctor

    called = []
    monkeypatch.setattr(
        "daecore.cli.daemon_commands.doctor.run_standard_doctor",
        lambda **_kwargs: called.append("standard"),
    )
    args = argparse.Namespace(
        json=False,
        verbose=False,
        fix=False,
        deep=False,
        no_repair=False,
        yes=False,
        dry_run=False,
    )
    for key, value in values.items():
        setattr(args, key, value)

    assert cmd_doctor(args) == exit_codes.USAGE
    assert called == []


def test_deep_command_routes_no_repair_and_machine_output(monkeypatch) -> None:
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
    args = argparse.Namespace(
        json=True,
        verbose=False,
        fix=False,
        deep=True,
        no_repair=True,
        yes=False,
        dry_run=False,
    )

    assert cmd_doctor(args) == exit_codes.FAILED
    assert calls[0]["repair_admission_enabled"] is False
    assert calls[0]["show_progress"] is False
    assert calls[1][0] == "json"


def test_deep_failure_reports_real_elapsed_time(monkeypatch, capsys) -> None:
    from daecore.cli import exit_codes
    from daecore.cli.daemon_commands.doctor import cmd_doctor

    monkeypatch.setattr(
        "daecore.doctor.deep.run_deep_doctor",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("proof failed")),
    )
    monotonic = iter((10.0, 10.375)).__next__
    monkeypatch.setattr(
        "daecore.cli.daemon_commands.doctor.time.monotonic",
        monotonic,
    )
    args = argparse.Namespace(
        json=True,
        verbose=False,
        fix=False,
        deep=True,
        no_repair=False,
        yes=False,
        dry_run=False,
    )

    assert cmd_doctor(args) == exit_codes.FAILED
    assert '"duration_ms": 375' in capsys.readouterr().out
