"""`runtime versions --json` machine contract (S5).

Covers the states a machine consumer sees: at least one installed target
(annotated current/rollback), no installed targets, and a gather failure --
asserting the versioned envelope shape and the exit-code mapping. There is
no "drift" state for this surface (see the N/A note on
``test_no_drift_concept_for_runtime_versions``) -- an installed-runtime
inventory has no stored-vs-package fingerprint to diff against, only a
point-in-time listing of what is on disk.
"""
from __future__ import annotations

import contextlib
import io
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes
from daecore.cli import runtime_commands as rtc


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


def _args(**kw):
    base = {'config': None, 'json': True}
    base.update(kw)
    return Namespace(**base)


def _run_json(args):
    """Run cmd_runtime_versions in --json mode; return (exit_code, parsed_obj)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = rtc.cmd_runtime_versions(args)
    line = buf.getvalue().strip()
    return code, json.loads(line)


def _stub_no_history(monkeypatch):
    monkeypatch.setattr(rtc, 'read_update_history', lambda **kw: [])


def test_success_with_targets_envelope_and_exit_zero(tmp_path, monkeypatch):
    root = tmp_path / 'runtime'
    root.mkdir()
    current_dir = root / 'daecore-1.2.0'
    current_dir.mkdir()
    rollback_dir = root / 'daecore-1.1.0'
    rollback_dir.mkdir()

    history = [
        {
            'kind': 'update.installed',
            'timestamp': '2026-01-01T00:00:00+00:00',
            'target_version': '1.2.0',
        },
    ]

    monkeypatch.setattr(rtc, 'default_runtime_root', lambda: root)
    monkeypatch.setattr(rtc.runtime, 'current_target', lambda: current_dir)
    monkeypatch.setattr(
        rtc.runtime, 'health', lambda: SimpleNamespace(rollback_target=rollback_dir),
    )
    monkeypatch.setattr(
        rtc.update_commands, '_installed_version',
        lambda p: p.name.removeprefix('daecore-'),
    )
    monkeypatch.setattr(rtc, 'read_update_history', lambda **kw: history)

    code, obj = _run_json(_args())

    assert code == exit_codes.OK
    assert obj['schema_version'] == rtc._RUNTIME_VERSIONS_JSON_SCHEMA
    assert obj['ok'] is True

    targets = obj['targets']
    assert len(targets) == 2
    by_version = {t['version']: t for t in targets}
    assert by_version['1.2.0'] == {
        'version': '1.2.0', 'path': str(current_dir), 'current': True, 'rollback': False,
    }
    assert by_version['1.1.0'] == {
        'version': '1.1.0', 'path': str(rollback_dir), 'current': False, 'rollback': True,
    }
    assert obj['history'] == history


def test_empty_when_no_installed_targets_but_still_ok(tmp_path, monkeypatch):
    missing_root = tmp_path / 'no-such-runtime-dir'
    monkeypatch.setattr(rtc, 'default_runtime_root', lambda: missing_root)
    monkeypatch.setattr(rtc.runtime, 'current_target', lambda: None)
    monkeypatch.setattr(rtc.runtime, 'health', lambda: SimpleNamespace(rollback_target=None))
    _stub_no_history(monkeypatch)

    code, obj = _run_json(_args())

    assert code == exit_codes.OK
    assert obj['ok'] is True
    assert obj['targets'] == []
    assert obj['history'] == []


def test_gather_failure_emits_error_envelope_and_exit_one(monkeypatch):
    def _raise(**kw):
        raise RuntimeError('daemon event log unreadable')

    # Fail inside history collection -- exercised after the target scan
    # succeeds, so the try/except around BOTH gathers is what's under test,
    # not just the first one.
    monkeypatch.setattr(rtc, 'default_runtime_root', lambda: Path('/nonexistent'))
    monkeypatch.setattr(rtc.runtime, 'current_target', lambda: None)
    monkeypatch.setattr(rtc.runtime, 'health', lambda: SimpleNamespace(rollback_target=None))
    monkeypatch.setattr(rtc, 'read_update_history', _raise)

    code, obj = _run_json(_args())

    assert code == exit_codes.FAILED
    assert obj['schema_version'] == rtc._RUNTIME_VERSIONS_JSON_SCHEMA
    assert obj['ok'] is False
    assert 'daemon event log unreadable' in obj['error']
    assert 'targets' not in obj  # a failed gather has no partial payload


def test_target_scan_failure_also_emits_error_envelope(monkeypatch):
    def _raise():
        raise RuntimeError('runtime root unreadable')

    monkeypatch.setattr(rtc.runtime, 'health', _raise)
    monkeypatch.setattr(rtc, 'default_runtime_root', lambda: Path('/nonexistent'))
    monkeypatch.setattr(rtc.runtime, 'current_target', lambda: None)

    code, obj = _run_json(_args())

    assert code == exit_codes.FAILED
    assert obj['ok'] is False
    assert 'runtime root unreadable' in obj['error']


def test_no_drift_concept_for_runtime_versions(tmp_path, monkeypatch):
    # N/A by design, not by omission: `reconcile --json` reports `drift` by
    # diffing a stored fingerprint against the installed package -- the
    # question "should something change?" `runtime versions` only enumerates
    # what IS installed on disk right now; there is no stored-vs-package
    # fingerprint for "which runtime targets exist" to diff against, so a
    # `drift` field would have nothing meaningful to compute. This test pins
    # that the envelope never grows one by accident.
    missing_root = tmp_path / 'no-such-runtime-dir'
    monkeypatch.setattr(rtc, 'default_runtime_root', lambda: missing_root)
    monkeypatch.setattr(rtc.runtime, 'current_target', lambda: None)
    monkeypatch.setattr(rtc.runtime, 'health', lambda: SimpleNamespace(rollback_target=None))
    _stub_no_history(monkeypatch)

    code, obj = _run_json(_args())

    assert code == exit_codes.OK
    assert 'drift' not in obj


def test_json_flag_absent_defaults_to_styled_path(tmp_path, monkeypatch, capsys):
    # getattr(args, 'json', False) must default False for a bare namespace,
    # e.g. an in-process caller that never went through the --json parser
    # branch, so the styled path is what runs (not silently swallowed JSON).
    missing_root = tmp_path / 'no-such-runtime-dir'
    monkeypatch.setattr(rtc, 'default_runtime_root', lambda: missing_root)
    monkeypatch.setattr(rtc.runtime, 'current_target', lambda: None)
    monkeypatch.setattr(rtc.runtime, 'health', lambda: SimpleNamespace(rollback_target=None))
    _stub_no_history(monkeypatch)

    code = rtc.cmd_runtime_versions(Namespace())

    assert code == exit_codes.OK
    out = capsys.readouterr().out
    assert 'daecore runtime versions' in out
    with pytest.raises(json.JSONDecodeError):
        json.loads(out)
