"""Doctor's human verdict and versioned JSON output contracts."""
from __future__ import annotations

import contextlib
import io
import json
from argparse import Namespace

import pytest

from daecore.cli import daemon_commands as dc
from daecore.cli import exit_codes
from daecore.doctor.signals import DoctorFinding


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


def _args(**overrides):
    values = {
        'json': True,
        'all': False,
        'fix': False,
        'yes': False,
        'dry_run': False,
        'verbose': False,
        'project_root': None,
        'config': None,
    }
    values.update(overrides)
    return Namespace(**values)


def _run(checks, *, json_mode=True):
    output = io.StringIO()
    with contextlib.redirect_stdout(output), pytest.MonkeyPatch.context() as patch:
        patch.setattr('daecore.doctor.checks.run_all_checks', lambda *_a, **_k: (checks, {}))
        code = dc.cmd_doctor(_args(json=json_mode))
    return code, output.getvalue()


def _finding(name, status='OK', message='ok'):
    return DoctorFinding(name=name, status=status, message=message)


def test_doctor_json_clean_run_uses_schema_two():
    code, output = _run([_finding('python'), _finding('config')])
    payload = json.loads(output)

    assert code == exit_codes.OK
    assert payload['schema_version'] == 2
    assert payload['ok'] is True
    assert payload['status'] == 'ok'
    assert payload['summary'] == {
        'ok': 2, 'warn': 0, 'fail': 0, 'skip': 0, 'info': 0, 'activation': 0,
    }


def test_doctor_json_schema_two_publishes_the_composite_check_names():
    names = [
        'daemon', 'index-generation', 'keystore', 'build-residency',
        'mcp-traffic', 'environment', 'host-templates', 'host-runtime',
        'live-reindex-watcher',
    ]
    code, output = _run([_finding(name) for name in names])
    payload = json.loads(output)

    assert code == exit_codes.OK
    assert payload['schema_version'] == 2
    assert [row['name'] for row in payload['checks']] == names


def test_clean_run_with_skip_does_not_claim_every_check_passed():
    code, output = _run(
        [_finding('python'), _finding('gpu', 'SKIP', 'not available')],
        json_mode=False,
    )

    assert code == exit_codes.OK
    assert '1 check passed' in output
    assert '1 check skipped' in output
    assert 'all 1 checks passed' not in output
