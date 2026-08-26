"""Daemon health status surfaces the /health ``model_residency`` object.

``build_snapshot`` mirrors the daemon's ``model_residency`` from /health into the
snapshot (bool-coerced, ``None`` when the daemon is down or predates the field);
``_fmt_model_residency`` renders the three actual inference models compactly;
``render_snapshot`` separately labels the embedder+searcher readiness flag as
``recall path``.

Fault models: forgetting to mirror the field (snapshot stays None on a healthy
daemon); wiring it to the wrong /health key; not bool-coercing; the formatter
mis-counting warm models or leaking the placeholder onto a populated row.
"""
from __future__ import annotations

import json
import sys
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.daemon.status import (  # noqa: E402
    _fmt_model_residency,
    build_snapshot,
    render_snapshot,
)


def _pidfile(tmp_path):
    (tmp_path / 'daemon.pid').write_text(
        json.dumps({'pid': 1, 'host': '127.0.0.1', 'port': 7423, 'started_at': 900.0}),
        encoding='utf-8',
    )
    (tmp_path / 'daemon.last_seen').write_text('999.0', encoding='utf-8')


def _with_health(monkeypatch, tmp_path, health):
    from daecore.daemon import status as live_status

    _pidfile(tmp_path)
    payload = {
        'pid': 1,
        'version': 'test',
        'drain': {'state': 'active'},
        **health,
    }
    monkeypatch.setattr(live_status, '_fetch_health', lambda h, p: payload, raising=False)


def test_build_snapshot_mirrors_model_residency_from_health(monkeypatch, tmp_path):
    _with_health(monkeypatch, tmp_path, {
        'model_residency': {
            'embedder': True,
            'reranker': False,
            'searcher': False,
            'write_classifier': True,
        },
    })
    snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
    assert snap['model_residency'] == {
        'embedder': True,
        'reranker': False,
        'searcher': False,
        'write_classifier': True,
    }


def test_build_snapshot_bool_coerces_model_residency(monkeypatch, tmp_path):
    # A defensive daemon or a hand-inspected /health could carry truthy non-bools;
    # the snapshot must present clean booleans.
    _with_health(monkeypatch, tmp_path, {
        'model_residency': {
            'embedder': 1,
            'reranker': 'yes',
            'searcher': 0,
            'write_classifier': None,
        },
    })
    snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
    assert snap['model_residency'] == {
        'embedder': True,
        'reranker': True,
        'searcher': False,
        'write_classifier': False,
    }


def test_build_snapshot_model_residency_none_when_field_absent(monkeypatch, tmp_path):
    # An older daemon whose /health predates the field → None, not a crash.
    _with_health(monkeypatch, tmp_path, {'models_warm': True})
    snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
    assert snap['model_residency'] is None


def test_build_snapshot_model_residency_none_when_daemon_down(tmp_path):
    # No pidfile → no health fetch → None.
    snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
    assert snap['model_residency'] is None


def test_fmt_model_residency_placeholder_for_none():
    assert _fmt_model_residency(None) == '—'


def test_fmt_model_residency_all_cold():
    out = _fmt_model_residency({
        'embedder': False,
        'reranker': False,
        'searcher': True,
        'write_classifier': False,
    })
    assert out == '0/3 (all cold)'


def test_fmt_model_residency_all_warm():
    out = _fmt_model_residency({
        'embedder': True,
        'reranker': True,
        'searcher': True,
        'write_classifier': True,
    })
    assert out == '3/3 (all warm)'


def test_fmt_model_residency_partial_names_warm_models():
    out = _fmt_model_residency({
        'embedder': True,
        'reranker': False,
        'searcher': True,
        'write_classifier': True,
    })
    assert out == '2/3 (embedder, write-classifier)'
    out2 = _fmt_model_residency({
        'embedder': False,
        'reranker': True,
        'searcher': True,
        'write_classifier': False,
    })
    assert out2 == '1/3 (reranker)'


def test_fmt_model_residency_does_not_count_searcher_as_a_model():
    out = _fmt_model_residency({
        'embedder': False,
        'reranker': False,
        'searcher': True,
        'write_classifier': False,
    })
    assert out == '0/3 (all cold)'


def _render_to_text(snapshot) -> str:
    from rich.console import Console

    buf = StringIO()
    Console(file=buf, highlight=False, markup=False, width=200).print(render_snapshot(snapshot))
    return buf.getvalue()


def test_render_snapshot_includes_model_residency_row(tmp_path):
    snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
    snap['models_warm'] = True
    snap['model_residency'] = {
        'embedder': True,
        'reranker': False,
        'searcher': True,
        'write_classifier': False,
    }
    out = _render_to_text(snap)
    assert 'recall path' in out
    assert 'ready' in out
    assert 'model residency' in out
    assert '1/3 (embedder)' in out
