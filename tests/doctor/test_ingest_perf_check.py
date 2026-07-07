"""Doctor ingest-perf watchdog.

`_check_ingest_perf` WARNs when the last recorded ingest ran
`_INGEST_PERF_WARN_FACTOR`x slower per chunk than the best run under the same
embedder/provider/classifier stack (telemetry written by the build cores into
`daecore_meta.ingest_perf`). Advisory-only: every read problem degrades to
SKIP, never FAIL.
"""
from __future__ import annotations

import json
from types import SimpleNamespace


def _index_with_meta(tmp_path, payload):
    from daecore import storage

    db = tmp_path / 'index.db'
    conn = storage.open_db(str(db))
    try:
        if payload is not None:
            storage.set_meta(conn, 'ingest_perf', payload)
        conn.commit()
    finally:
        conn.close()
    return db


def _cfg(db):
    return SimpleNamespace(index_path=str(db))


def test_no_index_skips(tmp_path):
    from daecore.doctor import checks

    f = checks._check_ingest_perf(_cfg(tmp_path / 'missing.db'))
    assert f.status == 'SKIP'
    assert 'no index' in f.message


def test_no_telemetry_yet_skips(tmp_path):
    from daecore.doctor import checks

    f = checks._check_ingest_perf(_cfg(_index_with_meta(tmp_path, None)))
    assert f.status == 'SKIP'
    assert 'no ingest telemetry' in f.message


def test_corrupt_telemetry_skips(tmp_path):
    from daecore.doctor import checks

    f = checks._check_ingest_perf(_cfg(_index_with_meta(tmp_path, '{nope')))
    assert f.status == 'SKIP'
    assert 'unreadable' in f.message


def test_healthy_throughput_ok(tmp_path):
    from daecore.doctor import checks

    payload = json.dumps({
        'sig': 'gte|seq1024|dml|clf@x',
        'last': {'embed_ms': 90.0, 'classify_ms': 70.0},
        'best': {'embed_ms': 64.0, 'classify_ms': 63.0},
    })
    f = checks._check_ingest_perf(_cfg(_index_with_meta(tmp_path, payload)))
    assert f.status == 'OK'


def test_warns_on_embed_regression(tmp_path):
    # The regression this watchdog exists for: DirectML spilling to CPU took
    # embed from ~64 to ~514 ms/chunk with no error anywhere.
    from daecore.doctor import checks

    payload = json.dumps({
        'sig': 'gte|seq1024|dml|clf@x',
        'last': {'embed_ms': 514.0, 'embed_n': 13000},
        'best': {'embed_ms': 64.0},
    })
    f = checks._check_ingest_perf(_cfg(_index_with_meta(tmp_path, payload)))
    assert f.status == 'WARN'
    assert 'embed 514' in f.message
    assert 'gte|seq1024|dml|clf@x' in f.message


def test_warns_on_classify_regression(tmp_path):
    from daecore.doctor import checks

    payload = json.dumps({
        'sig': 's',
        'last': {'classify_ms': 400.0, 'classify_n': 9000},
        'best': {'classify_ms': 63.0},
    })
    f = checks._check_ingest_perf(_cfg(_index_with_meta(tmp_path, payload)))
    assert f.status == 'WARN'
    assert 'classify 400' in f.message


def test_partial_run_with_missing_segment_never_warns(tmp_path):
    # A delta ingest that only embedded must not be compared against the
    # classify baseline it didn't exercise.
    from daecore.doctor import checks

    payload = json.dumps({
        'sig': 's',
        'last': {'embed_ms': 64.0},
        'best': {'embed_ms': 60.0, 'classify_ms': 63.0},
    })
    f = checks._check_ingest_perf(_cfg(_index_with_meta(tmp_path, payload)))
    assert f.status == 'OK'


def test_registered_in_check_registry_and_remediation():
    from daecore.doctor import checks, remediation

    names = [n for n, _fn, _arg in checks.CHECK_REGISTRY]
    assert 'ingest-perf' in names
    assert checks.find_check('ingest-perf') is checks._check_ingest_perf
    entry = remediation.REMEDIATION_REGISTRY['ingest-perf']
    assert entry.tier is remediation.SafetyTier.UNFIXABLE
