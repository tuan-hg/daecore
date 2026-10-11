"""Doctor's serialized contract when the command cannot complete."""
from __future__ import annotations

import json
from argparse import Namespace

import daecore.cli.commands.doctor as doctor_command
from daecore import exit_codes


def test_deep_failure_keeps_the_schema_five_scan_shape(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "daecore.doctor.session.run_doctor",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("proof failed")),
    )

    code = doctor_command.cmd_doctor(
        Namespace(json=True, verbose=False, project_root=None)
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.FAILED
    assert payload["schema_version"] == 5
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
