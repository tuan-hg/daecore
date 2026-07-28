"""``daecore status`` residency observability surfaces.

``status`` gains a top-level ``residency`` object in ``--json``
(``{model_residency, skip}``) and, in the human view, a compact ``model
residency`` row plus a neutral one-line notice when the daemon recorded a
deferred background rebuild. The additions are strictly additive: the JSON
envelope version does NOT bump and the ``daemon`` object is unchanged (the
``test_status_doctor_json_contract`` pins forbid both a bump and a new
``daemon`` key), so ``model_residency`` lives at the top level, not under
``daemon``.

Fault models: skip notice rendered when no record exists (or missing when one
does); the notice leaking a filesystem path or raw telemetry; model_residency
smuggled into ``obj['daemon']`` (would break the exact-dict contract pin);
the JSON schema silently bumped.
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


def _status_report(**overrides):
    base = dict(
        user_disabled=False,
        user_sentinel=Path('/home/.daecore/disabled'),
        project_disabled=None,
        project_sentinel=None,
        daecore_home=Path('/home/.daecore'),
        memory_store_present=True,
        notes=[],
    )
    base.update(overrides)
    return StatusReport(**base)


def _args(**kw):
    base = {'json': True, 'live': False, 'project_root': None}
    base.update(kw)
    return Namespace(**base)


def _run_json(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = dc.cmd_status(args)
    return code, json.loads(buf.getvalue().strip())


def _run_text(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = dc.cmd_status(args)
    return code, buf.getvalue()


def _patches(snapshot, *, skip):
    return (
        mock.patch('daecore.sentinel.lifecycle.status', return_value=_status_report()),
        mock.patch('daecore.doctor.live_status.build_snapshot', return_value=snapshot),
        mock.patch(
            'daecore.operations.resource_posture.read_daemon_residency_skip',
            return_value=skip,
        ),
    )


_ALIVE = {
    'alive': True, 'host': '127.0.0.1', 'port': 7424,
    'accelerator': {'label': 'CUDA'}, 'models_warm': True, 'idle_countdown_sec': 120,
    'model_residency': {
        'embedder': True,
        'reranker': False,
        'searcher': True,
        'write_classifier': True,
    },
}
_DOWN = {
    'alive': False, 'host': None, 'port': None, 'accelerator': None,
    'models_warm': None, 'idle_countdown_sec': None, 'locked': None,
    'model_residency': None,
}
_SKIP = {
    'recorded_at': '2026-07-19T00:00:00+00:00',
    'note': 'automatic index build deferred; run `daecore refresh` to perform it',
    'mode': 'offline-required',
    'vram_free_mb': 128.0,
}


def test_json_residency_object_present_no_schema_bump(monkeypatch):
    p1, p2, p3 = _patches(_ALIVE, skip=None)
    with p1, p2, p3:
        code, obj = _run_json(_args())
    assert code == exit_codes.OK
    assert obj['schema_version'] == 1  # additive change must NOT bump the envelope
    assert obj['residency']['model_residency'] == {
        'embedder': True,
        'reranker': False,
        'searcher': True,
        'write_classifier': True,
    }
    assert obj['residency']['skip'] is None


def test_json_model_residency_not_under_daemon(monkeypatch):
    # The daemon object is pinned by exact-dict equality elsewhere; the new field
    # must NOT appear inside it.
    p1, p2, p3 = _patches(_ALIVE, skip=None)
    with p1, p2, p3:
        _code, obj = _run_json(_args())
    assert 'model_residency' not in obj['daemon']


def test_json_skip_record_surfaced_without_raw_telemetry(monkeypatch):
    p1, p2, p3 = _patches(_ALIVE, skip=_SKIP)
    with p1, p2, p3:
        _code, obj = _run_json(_args())
    skip = obj['residency']['skip']
    assert skip == {
        'recorded_at': '2026-07-19T00:00:00+00:00',
        'note': 'automatic index build deferred; run `daecore refresh` to perform it',
    }
    # No raw hardware numbers pass through the status JSON.
    assert 'vram_free_mb' not in skip


def test_json_model_residency_none_when_daemon_down(monkeypatch):
    p1, p2, p3 = _patches(_DOWN, skip=None)
    with p1, p2, p3:
        _code, obj = _run_json(_args())
    assert obj['residency']['model_residency'] is None


def test_text_shows_model_residency_row(monkeypatch):
    p1, p2, p3 = _patches(_ALIVE, skip=None)
    with p1, p2, p3:
        code, out = _run_text(_args(json=False))
    assert code == exit_codes.OK
    assert 'recall path' in out
    assert 'ready' in out
    assert 'model residency' in out
    assert '2/3 (embedder, write-classifier)' in out


def test_text_skip_notice_rendered_only_when_record_present(monkeypatch):
    p1, p2, p3 = _patches(_ALIVE, skip=_SKIP)
    with p1, p2, p3:
        _code, out = _run_text(_args(json=False))
    assert 'background index rebuild deferred' in out
    assert 'daecore refresh' in out
    # Neutral one-liner: no filesystem path, no raw telemetry leaks in.
    assert '.json' not in out
    assert '128' not in out


def test_text_no_skip_notice_when_absent(monkeypatch):
    p1, p2, p3 = _patches(_ALIVE, skip=None)
    with p1, p2, p3:
        _code, out = _run_text(_args(json=False))
    assert 'deferred' not in out


def test_skip_notice_shows_even_when_daemon_down(monkeypatch):
    # The skip marker is durable and independent of daemon liveness — a deferred
    # rebuild must still be visible when the daemon is not running.
    p1, p2, p3 = _patches(_DOWN, skip=_SKIP)
    with p1, p2, p3:
        _code, out = _run_text(_args(json=False))
    assert 'background index rebuild deferred' in out
