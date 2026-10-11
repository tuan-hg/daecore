"""Doctor's serialized contract when the command cannot complete."""
from __future__ import annotations

import json
from argparse import Namespace

from daecore import exit_codes
from daecore.cli.commands import daemon as daemon_commands


def test_command_failure_emits_an_uncompleted_schema_four_report(
    monkeypatch,
    capsys,
) -> None:
    def fail(**_kwargs):
        raise RuntimeError("assurance unavailable")

    monkeypatch.setattr(
        "daecore.cli.commands.daemon.doctor.run_standard_doctor",
        fail,
    )
    code = daemon_commands.cmd_doctor(
        Namespace(
            json=True,
            verbose=False,
            deep=False,
            project_root=None,
        )
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.FAILED
    assert payload["schema_version"] == 4
    assert payload["completed"] is False
    assert payload["evidence_persisted"] is False
    assert payload["areas"] == []
    assert payload["error"] == "assurance unavailable"


def test_deep_failure_keeps_the_schema_four_scan_shape(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "daecore.doctor.deep.run_deep_doctor",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("proof failed")),
    )

    code = daemon_commands.cmd_doctor(
        Namespace(json=True, verbose=False, deep=True, project_root=None)
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.FAILED
    assert payload["schema_version"] == 4
    assert payload["tier"] == "deep"
    assert payload["completed"] is False
    assert payload["scan"] == {
        "scan_id": None,
        "completeness": "interrupted",
        "baseline_digest": None,
        "seal_digest": None,
        "providers": [],
        "started_at": None,
        "ended_at": None,
    }
