"""`discover --json` machine contract.

Exercises the versioned envelope across the states a machine consumer sees:
success with content, the empty-report state (a workspace where the cascade
admits/rejects/flags nothing), and the two failure modes -- an invalid root
and a report-computation crash -- asserting envelope shape and exit-code
mapping. `discover` is read-only and has no reconcile/converge step, so it
has no drift state; see the N/A note below.
"""
from __future__ import annotations

import contextlib
import io
import json
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore.admission.cascade import AdmissionReport, FileVerdict
from daecore.auto_init.walker import ExcludedPath
from daecore.cli import discover_commands, exit_codes
from daecore.cli.discover_commands import cmd_discover


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


def _args(root, **kw):
    base = {'path': str(root), 'json': True, 'config': None}
    base.update(kw)
    return SimpleNamespace(**base)


def _run_json(args):
    """Run cmd_discover in --json mode; return (exit_code, parsed_envelope)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cmd_discover(args)
    line = buf.getvalue().strip()
    return code, json.loads(line)


def _sample_report(root) -> AdmissionReport:
    return AdmissionReport(
        root=root,
        admitted=(
            FileVerdict(
                'docs/guide.md', 'admit', 'stage1', 'prose under a knowledge root',
            ),
        ),
        rejected=(
            FileVerdict(
                'dump.txt', 'reject', 'stage1', 'data dump: line-length uniformity 95% >= 90%',
            ),
        ),
        unsure=(
            FileVerdict(
                'NOTES.md', 'admit', 'stage2',
                'uncertain: prototype margin -0.050 in (excl_lo -0.12, admit_hi 0.00) '
                '-> fail-open admit+flag',
                confidence=-0.05,
            ),
        ),
        walker_excluded=(
            ExcludedPath('CHANGELOG.md', 'oversize CHANGELOG-name file'),
        ),
    )


def _empty_report(root) -> AdmissionReport:
    return AdmissionReport(root=root, admitted=(), rejected=(), unsure=(), walker_excluded=())


def test_success_envelope_and_exit_zero(tmp_path):
    root = tmp_path / 'repo-populated'
    root.mkdir()
    with mock.patch.object(discover_commands, 'classify_workspace', return_value=_sample_report(root)):
        code, obj = _run_json(_args(root))

    assert code == exit_codes.OK
    assert obj['schema_version'] == 1
    assert obj['ok'] is True
    # Additive: every pre-existing report field survives untouched.
    assert obj['root'] == str(root)
    assert obj['summary'] == {'admitted': 1, 'rejected': 1, 'flagged': 1, 'walker_excluded': 1}
    assert obj['admitted'][0]['rel_path'] == 'docs/guide.md'
    assert obj['rejected'][0]['rel_path'] == 'dump.txt'
    assert obj['flagged'][0]['rel_path'] == 'NOTES.md'
    assert obj['flagged'][0]['confidence'] == -0.05
    assert obj['walker_excluded'][0]['rel_path'] == 'CHANGELOG.md'


def test_empty_report_envelope_is_still_valid(tmp_path):
    """A workspace where the cascade admits/rejects/flags/excludes nothing is
    a real, reachable state (e.g. an empty directory) -- the envelope must
    stay well-formed with empty lists rather than omitting fields."""
    root = tmp_path / 'repo-empty'
    root.mkdir()
    with mock.patch.object(discover_commands, 'classify_workspace', return_value=_empty_report(root)):
        code, obj = _run_json(_args(root))

    assert code == exit_codes.OK
    assert obj['schema_version'] == 1
    assert obj['ok'] is True
    assert obj['admitted'] == []
    assert obj['rejected'] == []
    assert obj['flagged'] == []
    assert obj['walker_excluded'] == []
    assert obj['summary'] == {'admitted': 0, 'rejected': 0, 'flagged': 0, 'walker_excluded': 0}


def test_not_a_directory_emits_error_envelope_and_exit_one(tmp_path):
    missing = tmp_path / 'nope'
    code, obj = _run_json(_args(missing))

    assert code == exit_codes.FAILED
    assert obj['schema_version'] == 1
    assert obj['ok'] is False
    assert 'not a directory' in obj['error']
    assert 'daecore discover' in obj['error']
    assert 'root' not in obj  # a failed probe has no report


def test_report_computation_failure_emits_error_envelope_and_exit_one(tmp_path):
    root = tmp_path / 'repo-crash'
    root.mkdir()
    with mock.patch.object(
        discover_commands, 'classify_workspace', side_effect=RuntimeError('walk boom'),
    ):
        code, obj = _run_json(_args(root))

    assert code == exit_codes.FAILED
    assert obj['schema_version'] == 1
    assert obj['ok'] is False
    assert obj['error'] == 'walk boom'
    assert 'root' not in obj


def test_json_flag_off_is_unaffected(tmp_path, capsys):
    """Non-json path stays on the styled renderer, untouched by the envelope
    work -- confirms `--json` did not leak into the default rendering path."""
    root = tmp_path / 'repo-styled'
    root.mkdir()
    with mock.patch.object(discover_commands, 'classify_workspace', return_value=_empty_report(root)):
        code = cmd_discover(_args(root, json=False))

    assert code == 0
    out = capsys.readouterr().out
    with pytest.raises(json.JSONDecodeError):
        json.loads(out)


# N/A: drift state. `discover` is a read-only preview of the admission
# cascade (see module docstring) -- it never reconciles or converges state,
# so it has no third "drift detected but not fixed" outcome the way
# `reconcile --check` does. Its only two outcomes are a successful report
# (possibly empty) and a failure to produce one.
