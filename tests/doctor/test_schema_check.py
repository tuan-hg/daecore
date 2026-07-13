"""`_check_schema` doctor check — severity is single-sourced from the typed
read-path classifier (`storage.check_version_drift`), mapped severity → status
(fail→FAIL, warn→WARN, ok→OK). There is no longer a parallel version-mismatch
branch that hard-FAILs before the classifier runs, so EVERY drift state is
reachable: a stale schema_version reports WARN (refuse for the searcher, but
"needs reconcile" for the doctor — the two axes are independent), while a
current-version index whose tables are unserviceable (severity 'fail') is FAIL.
"""
from __future__ import annotations

from types import SimpleNamespace

from daecore import storage
from daecore.doctor.checks.index import _check_schema


def _build_current_index(path):
    conn = storage.open_db(str(path))
    try:
        storage.init_schema(conn)
        storage.set_meta(conn, 'schema_version', str(storage.SCHEMA_VERSION))
        conn.commit()
    finally:
        conn.close()


def test_refused_index_is_fail(tmp_path, monkeypatch):
    idx = tmp_path / 'index.db'
    _build_current_index(idx)
    config = SimpleNamespace(index_path=idx, embedder_model=storage.EMBED_MODEL)
    monkeypatch.setattr(storage, 'check_version_drift', lambda *a, **k: storage.DriftReport(
        'unusable', 'fail', False, False, True, 'neither retrieval lane is serviceable',
    ))
    finding = _check_schema(config)
    assert finding.status == 'FAIL'
    assert 'serviceable' in finding.message


def test_degraded_index_is_warn(tmp_path, monkeypatch):
    idx = tmp_path / 'index.db'
    _build_current_index(idx)
    config = SimpleNamespace(index_path=idx, embedder_model=storage.EMBED_MODEL)
    monkeypatch.setattr(storage, 'check_version_drift', lambda *a, **k: storage.DriftReport(
        'missing-fts', 'warn', True, False, False, 'serving dense-only',
    ))
    finding = _check_schema(config)
    assert finding.status == 'WARN'


def test_healthy_index_is_ok(tmp_path, monkeypatch):
    idx = tmp_path / 'index.db'
    _build_current_index(idx)
    config = SimpleNamespace(index_path=idx, embedder_model=storage.EMBED_MODEL)
    monkeypatch.setattr(storage, 'check_version_drift', lambda *a, **k: storage._OK_REPORT)
    finding = _check_schema(config)
    assert finding.status == 'OK'


def test_stale_schema_refuse_but_warn_severity_maps_to_warn(tmp_path, monkeypatch):
    # The decoupled axes: a stale index is refuse=True (searcher declines) yet
    # severity='warn'. The doctor keys on SEVERITY, so it must report WARN, not
    # FAIL — `refuse` alone no longer forces a hard failure.
    idx = tmp_path / 'index.db'
    _build_current_index(idx)
    config = SimpleNamespace(index_path=idx, embedder_model=storage.EMBED_MODEL)
    monkeypatch.setattr(storage, 'check_version_drift', lambda *a, **k: storage.DriftReport(
        'schema-version', 'warn', False, False, True, 'stale layout — run `daecore refresh`',
    ))
    finding = _check_schema(config)
    assert finding.status == 'WARN'


def test_real_stale_schema_index_is_warn_not_fail(tmp_path):
    # Reachability regression: a stale schema_version must reach the
    # typed classifier and map to WARN (needs reconcile), NOT be shadowed by a
    # hardcoded version-mismatch hard-FAIL. Build a current-shape index, then
    # stamp a MAJOR-versions-behind schema_version so the REAL check_version_drift
    # runs (no monkeypatch) and exercises the removed early-FAIL branch's path.
    idx = tmp_path / 'index.db'
    conn = storage.open_db(str(idx))
    try:
        storage.init_schema(conn)
        storage.set_meta(conn, 'schema_version', '11')  # older than SCHEMA_VERSION, not future
        conn.commit()
    finally:
        conn.close()
    config = SimpleNamespace(index_path=idx, embedder_model=storage.EMBED_MODEL)
    finding = _check_schema(config)
    assert finding.status == 'WARN'
    assert 'refresh' in finding.message.lower()
