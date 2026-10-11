from __future__ import annotations

from types import SimpleNamespace

from daecore import exit_codes
from daecore.cli.commands import daemon as daemon_commands
from daecore.doctor.standard.contracts import DoctorVerdict


def test_doctor_forwards_the_install_workspace(monkeypatch, tmp_path) -> None:
    seen = []
    result = SimpleNamespace(verdict=DoctorVerdict.PASS, completed=True)

    def _run(**kwargs):
        seen.append(kwargs)
        return result

    monkeypatch.setattr(
        "daecore.cli.commands.daemon.doctor.run_standard_doctor",
        _run,
    )
    monkeypatch.setattr(
        "daecore.cli.commands.daemon.doctor.render_json",
        lambda _result, **_kwargs: None,
    )

    args = SimpleNamespace(json=True, project_root=tmp_path)
    assert daemon_commands.cmd_doctor(args) == exit_codes.OK
    assert seen == [{"config_override": None, "workspace_root": tmp_path}]
