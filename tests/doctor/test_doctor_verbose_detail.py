"""Doctor `--verbose` detail expansion.

Findings that summarize a long enumeration carry the full list on
`DoctorFinding.detail`: the default screen renders the compact message plus a
one-line pointer to `--verbose`; `--verbose` expands each detail beneath its
finding; `--json` always carries the detail field.
"""
from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.signals import DoctorFinding  # noqa: E402


def _drive_doctor(tmp_path, monkeypatch, findings, **arg_overrides):
    import daecore.doctor.checks as checks_mod
    from daecore.cli import daemon_commands as dc

    monkeypatch.setattr(
        dc, '_load_config',
        lambda args: SimpleNamespace(memory_root=str(tmp_path / 'home' / 'memory')),
    )
    monkeypatch.setattr(
        checks_mod, 'run_all_checks',
        lambda config, project_root, progress=False: (findings, {}),
    )
    args = {
        'json': False, 'fix': False, 'three_state': False, 'all': False,
        'verbose': False, 'project_root': str(tmp_path),
    }
    args.update(arg_overrides)
    return dc.cmd_doctor(Namespace(**args))


def _findings():
    return [
        DoctorFinding(
            'discovery-cascade-notice', 'INFO',
            'indexed 40 files across 40 sources beyond your declared [[sources]]',
            detail='non-declared source(s): stray_00 (1 file), stray_01 (1 file)',
        ),
    ]


def test_default_screen_hides_detail_and_points_at_verbose(tmp_path, monkeypatch, capsys):
    rc = _drive_doctor(tmp_path, monkeypatch, _findings())
    out = capsys.readouterr().out
    assert rc == 0  # INFO never fails the run
    assert 'across 40 sources' in out
    assert 'stray_00' not in out
    assert 'daecore doctor --verbose' in out


def test_verbose_expands_detail_beneath_the_finding(tmp_path, monkeypatch, capsys):
    rc = _drive_doctor(tmp_path, monkeypatch, _findings(), verbose=True)
    out = capsys.readouterr().out
    assert rc == 0
    assert 'stray_00 (1 file)' in out
    assert 'daecore doctor --verbose' not in out  # no pointer to where you are


def test_json_always_carries_detail(tmp_path, monkeypatch, capsys):
    rc = _drive_doctor(tmp_path, monkeypatch, _findings(), json=True)
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out)
    row = payload['checks'][0]
    assert row['detail'].startswith('non-declared source(s):')


def test_finding_without_detail_renders_no_verbose_pointer(tmp_path, monkeypatch, capsys):
    findings = [DoctorFinding('env-vars', 'WARN', 'unknown: DAECORE_TYPO')]
    _drive_doctor(tmp_path, monkeypatch, findings)
    out = capsys.readouterr().out
    assert 'daecore doctor --verbose' not in out
