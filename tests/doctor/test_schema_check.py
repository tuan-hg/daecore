"""Doctor status is single-sourced from the typed read-path classifier."""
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


def test_real_non_current_schema_index_is_fail(tmp_path):
    idx = tmp_path / 'index.db'
    conn = storage.open_db(str(idx))
    try:
        storage.init_schema(conn)
        storage.set_meta(conn, 'schema_version', 'retired')
        conn.commit()
    finally:
        conn.close()
    config = SimpleNamespace(index_path=idx, embedder_model=storage.EMBED_MODEL)
    finding = _check_schema(config)
    assert finding.status == 'FAIL'
    assert 'daecore refresh --all' in finding.message
