"""`_record_ingest_perf` telemetry semantics (`daecore_meta.ingest_perf`).

The build cores record per-chunk embed/classify throughput after every
non-trivial ingest; the doctor's `ingest-perf` check compares the last run
against the best under the same stack signature. These tests pin the merge
rules: min-chunk noise gate, best-folding, signature-scoped baseline reset,
and the never-raises telemetry contract.
"""
import json
import sqlite3

from daecore.retrieval.build import residency as build_residency
from daecore.storage.index import metadata


def _conn():
    # Match the production contract: connections.open_db conns carry sqlite3.Row
    # (get_meta subscripts rows by column name).
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    return conn


def _rec(conn):
    raw = metadata.get_meta(conn, build_residency.INGEST_PERF_META)
    return json.loads(raw) if raw else None


def test_below_min_chunks_records_nothing():
    conn = _conn()
    build_residency._record_ingest_perf(
        conn, 'sig', embed_ms=50.0, embed_n=build_residency._INGEST_PERF_MIN_CHUNKS - 1,
        classify_ms=70.0, classify_n=3,
    )
    assert _rec(conn) is None


def test_first_run_sets_sig_last_and_best():
    conn = _conn()
    build_residency._record_ingest_perf(
        conn, 'sigA', embed_ms=64.0, embed_n=1000, classify_ms=70.0, classify_n=800,
    )
    rec = _rec(conn)
    assert rec['sig'] == 'sigA'
    assert rec['last'] == {
        'embed_ms': 64.0, 'embed_n': 1000, 'classify_ms': 70.0, 'classify_n': 800,
    }
    assert rec['best'] == {'embed_ms': 64.0, 'classify_ms': 70.0}


def test_regression_updates_last_but_keeps_best():
    # The doctor's WARN keys off exactly this shape: last >> best, same sig.
    conn = _conn()
    build_residency._record_ingest_perf(conn, 'sigA', embed_ms=64.0, embed_n=1000)
    build_residency._record_ingest_perf(conn, 'sigA', embed_ms=514.0, embed_n=13000)
    rec = _rec(conn)
    assert rec['last']['embed_ms'] == 514.0
    assert rec['best']['embed_ms'] == 64.0


def test_faster_run_lowers_best():
    conn = _conn()
    build_residency._record_ingest_perf(conn, 'sigA', embed_ms=90.0, embed_n=1000)
    build_residency._record_ingest_perf(conn, 'sigA', embed_ms=64.0, embed_n=1000)
    assert _rec(conn)['best']['embed_ms'] == 64.0


def test_signature_change_resets_the_baseline():
    # A deliberately bigger model must start a NEW baseline, not read as a
    # regression against the old stack's best.
    conn = _conn()
    build_residency._record_ingest_perf(conn, 'sigA', embed_ms=20.0, embed_n=1000)
    build_residency._record_ingest_perf(conn, 'sigB', embed_ms=200.0, embed_n=1000)
    rec = _rec(conn)
    assert rec['sig'] == 'sigB'
    assert rec['best'] == {'embed_ms': 200.0}


def test_partial_run_records_only_its_own_segments():
    # A delta ingest with no classify work must not carry a stale classify
    # value in `last` (the doctor treats a missing segment as not-measured),
    # while `best` keeps folding forward under the same sig.
    conn = _conn()
    build_residency._record_ingest_perf(
        conn, 'sigA', embed_ms=64.0, embed_n=1000, classify_ms=70.0, classify_n=800,
    )
    build_residency._record_ingest_perf(conn, 'sigA', embed_ms=66.0, embed_n=1000)
    rec = _rec(conn)
    assert 'classify_ms' not in rec['last']
    assert rec['best'] == {'embed_ms': 64.0, 'classify_ms': 70.0}


def test_corrupt_prior_payload_is_replaced_not_fatal():
    conn = _conn()
    metadata.set_meta(conn, build_residency.INGEST_PERF_META, '{not json')
    build_residency._record_ingest_perf(conn, 'sigA', embed_ms=64.0, embed_n=1000)
    assert _rec(conn)['best'] == {'embed_ms': 64.0}


def test_telemetry_never_raises_into_ingest():
    conn = _conn()
    conn.close()  # any storage call now raises ProgrammingError
    build_residency._record_ingest_perf(conn, 'sigA', embed_ms=64.0, embed_n=1000)
