"""`daecore status` surfaces the readiness boundary and its repair.

A terminal `failed` readiness refuses every recall: both the machine payload
and the human panel must name the failure class, and the machine surface
carries the exact repair command (the console may width-truncate the human
row's tail).

Sibling of ``test_status_doctor_json_contract.py`` (test-file size ratchet);
the tiny run/report helpers are deliberately duplicated to keep both files
self-contained.
"""
from __future__ import annotations

import contextlib
import io
import json
from argparse import Namespace
from pathlib import Path
from unittest import mock

import pytest

from daecore.cli import daemon_commands as dc
from daecore.cli import exit_codes
from daecore.sentinel.lifecycle import StatusReport


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


def _run_json(fn, args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = fn(args)
    return code, json.loads(buf.getvalue().strip())


def _run_text(fn, args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = fn(args)
    return code, buf.getvalue()


def _status_report():
    return StatusReport(
        user_disabled=False,
        user_sentinel=Path('/home/.daecore/disabled'),
        project_disabled=None,
        project_sentinel=None,
        daecore_home=Path('/home/.daecore'),
        memory_store_present=True,
        notes=[],
    )


def test_status_surfaces_the_readiness_boundary_and_its_repair():
    readiness = {
        'phase': 'failed', 'posture': None,
        'failure_class': 'models-missing',
        'detail': 'embedder bundle failed verification',
        'repair': 'daecore models prepare', 'warm_ms': None,
    }
    snapshot = {
        'alive': True, 'host': '127.0.0.1', 'port': 7424,
        'accelerator': {'label': 'CPU'}, 'models_warm': False,
        'readiness': readiness,
    }
    args_json = Namespace(json=True, live=False, project_root=None)
    args_text = Namespace(json=False, live=False, project_root=None)
    with mock.patch('daecore.sentinel.lifecycle.status', return_value=_status_report()), \
         mock.patch('daecore.daemon.status.build_snapshot', return_value=snapshot):
        code, obj = _run_json(dc.cmd_status, args_json)
        text_code, output = _run_text(dc.cmd_status, args_text)

    assert code == text_code == exit_codes.OK
    # Readiness is top-level like `residency`: the `daemon` object is pinned
    # by exact-dict equality, so the additive field must not land inside it.
    assert obj['readiness'] == readiness
    assert 'readiness' in output
    assert 'models-missing' in output


def test_an_absent_readiness_collapses_to_none():
    snapshot = {
        'alive': True, 'host': '127.0.0.1', 'port': 7424,
        'accelerator': {'label': 'CPU'}, 'models_warm': True,
    }
    with mock.patch('daecore.sentinel.lifecycle.status', return_value=_status_report()), \
         mock.patch('daecore.daemon.status.build_snapshot', return_value=snapshot):
        code, obj = _run_json(
            dc.cmd_status, Namespace(json=True, live=False, project_root=None),
        )

    assert code == exit_codes.OK
    assert obj['readiness'] is None


def test_a_ready_boundary_passes_through_the_machine_surface():
    readiness = {
        'phase': 'ready', 'posture': 'model-free', 'failure_class': None,
        'detail': None, 'repair': None, 'warm_ms': 42.0,
    }
    snapshot = {
        'alive': True, 'host': '127.0.0.1', 'port': 7424,
        'accelerator': {'label': 'CPU'}, 'models_warm': True,
        'readiness': readiness,
    }
    with mock.patch('daecore.sentinel.lifecycle.status', return_value=_status_report()), \
         mock.patch('daecore.daemon.status.build_snapshot', return_value=snapshot):
        code, obj = _run_json(
            dc.cmd_status, Namespace(json=True, live=False, project_root=None),
        )

    assert code == exit_codes.OK
    assert obj['readiness'] == readiness
