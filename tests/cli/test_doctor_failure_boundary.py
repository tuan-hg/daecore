"""Doctor's serialized contract when the command cannot complete."""
from __future__ import annotations

import json
from argparse import Namespace

from daecore.cli import daemon_commands, exit_codes


def test_command_failure_emits_an_uncompleted_schema_three_report(
    monkeypatch,
    capsys,
) -> None:
    def fail(**_kwargs):
        raise RuntimeError("assurance unavailable")

    monkeypatch.setattr(
        "daecore.cli.daemon_commands.doctor.run_standard_doctor",
        fail,
    )
    code = daemon_commands.cmd_doctor(
        Namespace(
            json=True,
            fix=False,
            verbose=False,
            yes=False,
            dry_run=False,
            project_root=None,
        )
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.FAILED
    assert payload["schema_version"] == 3
    assert payload["completed"] is False
    assert payload["evidence_persisted"] is False
    assert payload["areas"] == []
    assert payload["error"] == "assurance unavailable"
