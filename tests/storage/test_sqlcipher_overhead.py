"""SQLCipher vs unencrypted storage overhead baseline.

Measures SELECT p95, INSERT p95, and first-query amortization overhead so
the shipped bounds (≤15% SELECT, ≤25% INSERT) are verified on the
real hardware. Fails loud when a bound is exceeded; never widens bounds
silently.

Marker: ``@pytest.mark.perf`` — these tests are timing-sensitive.
Run single-threaded (no xdist workers) for stable measurements:
  pytest tests/storage/test_sqlcipher_overhead.py -q -p no:xdist

Test isolation: every test creates its own
tempfile.mkdtemp(prefix='daecore-ecs-test-'). Live ~/.daecore is never
touched.

Design notes
------------
- Unencrypted baseline uses plain ``sqlite3`` + the same PRAGMA chain
  (journal_mode=WAL, synchronous=NORMAL, wal_autocheckpoint=1000) so the
  comparison is fair. ``storage.open_db()`` is not used here because it
  also loads the ``sqlite_vec`` extension, which adds extension-load latency
  that belongs to the search layer, not the storage layer.
- Both sides run ``init_encrypted_schema()`` so the DDL and indexes are
  identical — schema difference is zeroed out.
- Warmup: one full SELECT workload pass before measurement to eliminate
  cold-cache noise (OS page-cache, SQLite page-cache, WAL header reads).
- Transactions: INSERT tests wrap every batch in an explicit BEGIN…COMMIT to
  avoid measuring autocommit overhead. The insert workload uses enough batches
  that p95 is not just the single noisiest sub-millisecond transaction.
"""
from __future__ import annotations

import secrets
import sqlite3
import statistics
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_PRAGMA_CHAIN = """\
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA wal_autocheckpoint=1000;
"""

_RECORD_COUNT = 500
_INSERT_RECORD_COUNT = 5000
_QUERY_COUNT = 150
_INSERT_BATCH_SIZE = 250  # rows per explicit transaction
_INSERT_MEASUREMENT_RUNS = 3
_SELECT_MEASUREMENT_RUNS = 3  # median-of-3 rejects sub-ms p95 scheduler jitter
_WARMUP_RUNS = 1

# Synthetic content generator — realistic length variation (200–2000 chars).
_CONTENT_TEMPLATES = [
    "TRAP {i}: discovered edge case in {domain} where {condition}. "
    "Observed behaviour: {obs}. Expected: {exp}. "
    "Root cause: {cause}. Fix: {fix}. Date: 2026-05-{day:02d}.",
    "PATTERN {i}: when working with {domain}, prefer {approach} over "
    "{alternative} because {reason}. Reference implementation: {ref}.",
    "Decision {i}: chose {choice} for {domain}. "
    "Rejected: {rej1}, {rej2}. "
    "Rationale: {rationale}. ADR: docs/decisions/adr-{i:04d}.md.",
]

_DOMAINS = [
    "encrypted storage", "keychain integration", "SQLCipher PRAGMA chain",
    "WAL checkpoint", "schema migration", "memory records", "event log",
    "edge graph", "bindings", "conversation history",
]
_CONDITIONS = [
    "concurrent readers race the WAL checkpoint",
    "PRAGMA key is issued after a non-PRAGMA statement",
    "the encryption key has a NUL byte at offset 16",
    "the database file is on a network share",
    "the process is killed mid-WAL-frame flush",
]


def _synthetic_content(idx: int) -> str:
    template = _CONTENT_TEMPLATES[idx % len(_CONTENT_TEMPLATES)]
    domain = _DOMAINS[idx % len(_DOMAINS)]
    padded = template.format(
        i=idx,
        domain=domain,
        condition=_CONDITIONS[idx % len(_CONDITIONS)],
        obs=f"returned None for record #{idx}",
        exp=f"returned record #{idx} with tier=TIMELESS",
        cause=f"missing null-guard at storage/encrypted.py:{idx * 7}",
        fix=f"add explicit None-check before PRAGMA key at line {idx * 7 + 3}",
        day=(idx % 28) + 1,
        approach=f"approach_{idx % 5}",
        alternative=f"alt_{idx % 3}",
        reason="avoids lock contention in WAL mode at checkpoint boundary",
        ref=f"api/src/storage/encrypted.py#{idx}",
        choice=f"option_{idx % 4}",
        rej1=f"rejected_a_{idx}",
        rej2=f"rejected_b_{idx}",
        rationale="forward-compatible with future audit reconciliation; minimizes coupling",
    )
    # Pad to realistic length range: 200–2000 chars.
    target_len = 200 + (idx * 37) % 1800
    if len(padded) < target_len:
        padded += " " + ("x" * (target_len - len(padded) - 1))
    return padded[:target_len]


def _make_record_row(idx: int) -> dict:
    """Return a dict of values matching the ``records`` table columns."""
    now = f"2026-05-26T{idx:02d}:00:00Z" if idx < 24 else f"2026-05-26T00:{idx - 24:02d}:00Z"
    return {
        "id": str(uuid.uuid4()),
        "content": _synthetic_content(idx),
        "tier": ["TIMELESS", "EVERGREEN", "WORKING"][idx % 3],
        "state": "active",
        "source": "perf_test",
        "source_origin": None,
        "confidence": round(0.5 + (idx % 10) * 0.05, 2),
        "strength": round(0.6 + (idx % 8) * 0.04, 2),
        "base_half_life_hours": float(48 + idx * 2),
        "created_at": now,
        "updated_at": now,
        "last_activated_at": now,
        "recall_count": idx,
        "successful_use_count": idx // 2,
        "validated_use_count": idx // 4,
        "conflict_count": 0,
        "activation_count": idx,
        "superseded_by": None,
        "content_type": "text",
        "epistemic_class": ["procedural", "factual", "heuristic"][idx % 3],
        "lifecycle_state": "active",
        "validation_status": "unvalidated",
        "action_vector": None,
        "memory_kind": "lesson",
        "zone": "global",
        "valid_at": None,
        "invalid_at": None,
        "observed_at": now,
        "superseded_at": None,
        "schema_version": 2,
        "payload": f'{{"id": "row-{idx}", "content_len": {len(_synthetic_content(idx))}}}',
    }


_INSERT_SQL = """\
INSERT INTO records (
    id, content, tier, state, source, source_origin,
    confidence, strength, base_half_life_hours,
    created_at, updated_at, last_activated_at,
    recall_count, successful_use_count, validated_use_count,
    conflict_count, activation_count, superseded_by,
    content_type, epistemic_class, lifecycle_state, validation_status,
    action_vector, memory_kind, zone, valid_at, invalid_at,
    observed_at, superseded_at, schema_version, payload
) VALUES (
    :id, :content, :tier, :state, :source, :source_origin,
    :confidence, :strength, :base_half_life_hours,
    :created_at, :updated_at, :last_activated_at,
    :recall_count, :successful_use_count, :validated_use_count,
    :conflict_count, :activation_count, :superseded_by,
    :content_type, :epistemic_class, :lifecycle_state, :validation_status,
    :action_vector, :memory_kind, :zone, :valid_at, :invalid_at,
    :observed_at, :superseded_at, :schema_version, :payload
)
"""


def _open_plain_db(path: Path) -> sqlite3.Connection:
    """Open a plain unencrypted SQLite db with the same PRAGMA chain as open_encrypted_db."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('PRAGMA synchronous=NORMAL')
    conn.execute('PRAGMA wal_autocheckpoint=1000')
    return conn


def _populate_db(conn, rows: list[dict]) -> list[str]:
    """Insert rows into the records table; return list of inserted IDs."""
    ids = []
    for row in rows:
        conn.execute(_INSERT_SQL, row)
        ids.append(row["id"])
    conn.commit()
    return ids


def _select_workload(conn, ids: list[str]) -> None:
    """Run SELECT statements: mix of id-lookup, timestamp range, JSON filter."""
    n = len(ids)
    for i in range(_QUERY_COUNT):
        variant = i % 3
        if variant == 0:
            # id-lookup
            target_id = ids[i % n]
            conn.execute(
                'SELECT id, content, tier, strength FROM records WHERE id = ?',
                (target_id,),
            ).fetchone()
        elif variant == 1:
            # timestamp range scan
            ts_prefix = f"2026-05-26T{i % 24:02d}"
            conn.execute(
                'SELECT id, content, tier FROM records WHERE created_at >= ? LIMIT 10',
                (ts_prefix,),
            ).fetchall()
        else:
            # lifecycle_state filter (indexed)
            conn.execute(
                'SELECT id, content, confidence FROM records '
                'WHERE lifecycle_state = ? AND recall_count > ?',
                ('active', i % 10),
            ).fetchall()


def _time_select_workload(conn, ids: list[str]) -> list[float]:
    """Return per-query elapsed seconds for the configured SELECT workload."""
    timings: list[float] = []
    n = len(ids)
    for i in range(_QUERY_COUNT):
        variant = i % 3
        t0 = time.perf_counter()
        if variant == 0:
            target_id = ids[i % n]
            conn.execute(
                'SELECT id, content, tier, strength FROM records WHERE id = ?',
                (target_id,),
            ).fetchone()
        elif variant == 1:
            ts_prefix = f"2026-05-26T{i % 24:02d}"
            conn.execute(
                'SELECT id, content, tier FROM records WHERE created_at >= ? LIMIT 10',
                (ts_prefix,),
            ).fetchall()
        else:
            conn.execute(
                'SELECT id, content, confidence FROM records '
                'WHERE lifecycle_state = ? AND recall_count > ?',
                ('active', i % 10),
            ).fetchall()
        timings.append(time.perf_counter() - t0)
    return timings


def _time_insert_workload(conn, rows: list[dict]) -> list[float]:
    """Return per-batch elapsed seconds for 50 inserts in batches of 10.

    Each batch is wrapped in an explicit BEGIN…COMMIT transaction to avoid
    measuring autocommit overhead (per task spec).
    """
    timings: list[float] = []
    batch_size = _INSERT_BATCH_SIZE
    for batch_start in range(0, len(rows), batch_size):
        batch = rows[batch_start: batch_start + batch_size]
        t0 = time.perf_counter()
        conn.execute('BEGIN')
        for row in batch:
            conn.execute(_INSERT_SQL, row)
        conn.execute('COMMIT')
        timings.append(time.perf_counter() - t0)
    return timings


def _time_paired_insert_workload(
    plain_conn,
    enc_conn,
    plain_rows: list[dict],
    enc_rows: list[dict],
) -> tuple[list[float], list[float]]:
    """Time paired INSERT batches, alternating which connection runs first.

    The absolute batch timings are still p95-comparable, but interleaving avoids
    giving one side a whole earlier/later scheduler phase on Windows where
    sub-100ms SQLite batches can otherwise swing by more than the SQLCipher
    overhead budget.
    """
    plain_timings: list[float] = []
    enc_timings: list[float] = []

    def run_batch(conn, batch: list[dict]) -> float:
        t0 = time.perf_counter()
        conn.execute('BEGIN')
        for row in batch:
            conn.execute(_INSERT_SQL, row)
        conn.execute('COMMIT')
        return time.perf_counter() - t0

    for batch_index, batch_start in enumerate(
        range(0, len(plain_rows), _INSERT_BATCH_SIZE),
    ):
        plain_batch = plain_rows[batch_start: batch_start + _INSERT_BATCH_SIZE]
        enc_batch = enc_rows[batch_start: batch_start + _INSERT_BATCH_SIZE]
        if batch_index % 2 == 0:
            enc_timings.append(run_batch(enc_conn, enc_batch))
            plain_timings.append(run_batch(plain_conn, plain_batch))
        else:
            plain_timings.append(run_batch(plain_conn, plain_batch))
            enc_timings.append(run_batch(enc_conn, enc_batch))
    return plain_timings, enc_timings


def _p95(values: list[float]) -> float:
    """Return the 95th-percentile value from a list of floats."""
    if not values:
        raise ValueError("empty timing list")
    sorted_vals = sorted(values)
    idx = int(len(sorted_vals) * 0.95)
    return sorted_vals[min(idx, len(sorted_vals) - 1)]


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------

@pytest.mark.perf
class SqlcipherOverheadTests(unittest.TestCase):
    """Timing-sensitive perf tests for SQLCipher vs unencrypted overhead.

    These tests should run single-threaded (no pytest-xdist workers) to
    avoid scheduling noise inflating the encrypted side. Run with:
        pytest tests/storage/test_sqlcipher_overhead.py -p no:xdist -q

    Bounds come from the encrypted-storage performance target:
        SELECT p95 overhead ≤ 15%
        INSERT p95 overhead ≤ 25%
    """

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        import shutil
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _make_dbs(self, *, suffix: str = '') -> tuple:
        """Return (plain_conn, enc_conn) — both initialised with encrypted_schema DDL."""
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_schema import init_encrypted_schema

        plain_path = self._tmp / f'baseline{suffix}.db'
        enc_path = self._tmp / f'encrypted{suffix}.db'
        enc_key = secrets.token_bytes(32)

        plain_conn = _open_plain_db(plain_path)
        enc_conn = open_encrypted_db(enc_path, enc_key)

        init_encrypted_schema(plain_conn)
        init_encrypted_schema(enc_conn)
        return plain_conn, enc_conn

    def test_sqlcipher_select_overhead_under_15pct(self) -> None:
        """Encrypted SELECT p95 must be ≤ 1.15× unencrypted SELECT p95.

        Setup: 500 identical rows inserted into both plain and encrypted db.
        Workload: 150 SELECT statements (id-lookup, timestamp range, JSON filter).
        Warmup: one full workload pass before measuring to prime page-caches.

        Methodology note:
        Per-run p95 ratios at this query count are inherently noisy at
        sub-millisecond timings on the Windows scheduler quantum — direct
        in-process repeats observed ratios from 0.78× to 1.62× on the same
        connection/data with no PRAGMA changes (encryption can never make
        reads FASTER than plaintext, so ratios <1.0 are pure noise proof).
        The fix is methodological, not a bound bump: take the median of three
        paired runs, matching the INSERT test pattern below. The PRAGMA chain
        is already optimal (`cipher_memory_security=0`, `kdf_iter=256000`
        amortises into connection open only, not per-query). The asserted
        ratio is the median of three p95 ratios so a single Windows scheduler
        outlier cannot decide the gate, matching the INSERT-side
        median-of-three discipline used below.
        """
        ratios: list[float] = []
        diagnostics: list[str] = []
        for run_index in range(_SELECT_MEASUREMENT_RUNS):
            plain_conn, enc_conn = self._make_dbs(suffix=f'-select-{run_index}')
            try:
                rows = [_make_record_row(i) for i in range(_RECORD_COUNT)]

                # Insert into both databases.
                plain_ids = _populate_db(plain_conn, [dict(r) for r in rows])
                enc_ids = _populate_db(enc_conn, [dict(r) for r in rows])

                # Warmup pass — eliminates cold-cache noise on first query.
                for _ in range(_WARMUP_RUNS):
                    _select_workload(plain_conn, plain_ids)
                    _select_workload(enc_conn, enc_ids)

                # Measured pass.
                plain_timings = _time_select_workload(plain_conn, plain_ids)
                enc_timings = _time_select_workload(enc_conn, enc_ids)
            finally:
                plain_conn.close()
                enc_conn.close()

            plain_p95 = _p95(plain_timings)
            enc_p95 = _p95(enc_timings)
            run_ratio = enc_p95 / plain_p95 if plain_p95 > 0 else float('inf')
            ratios.append(run_ratio)
            diagnostics.append(
                f"run{run_index}: plain={plain_p95 * 1000:.3f}ms "
                f"enc={enc_p95 * 1000:.3f}ms ratio={run_ratio:.4f}"
            )
        ratio = statistics.median(ratios)

        # Print diagnostics regardless so they appear in -s output.
        print(
            f"\n[SELECT overhead] median_ratio={ratio:.4f}  "
            f"runs={diagnostics}"
        )

        self.assertLessEqual(
            ratio,
            1.15,
            f"SQLCipher SELECT p95 overhead median {ratio:.4f}x exceeds 1.15x bound "
            f"(runs={diagnostics}). "
            f"The encrypted-storage performance bound is 15%. "
            f"Investigate PRAGMA chain ordering or page-cache cold-start. "
            f"Note: the assertion uses median of {_SELECT_MEASUREMENT_RUNS} "
            f"paired runs to reject single-outlier scheduler jitter; a real "
            f"regression should breach the bound in the median of three.",
        )

    def test_sqlcipher_insert_overhead_under_25pct(self) -> None:
        """Encrypted INSERT p95 must be ≤ 1.25× unencrypted INSERT p95.

        Inserts are batched in explicit transactions to avoid measuring
        autocommit overhead. 5000 rows = 20 timed batches each side, so p95
        is not dominated by one sub-millisecond scheduling blip. The asserted
        ratio is the median of three paired p95 runs so a single Windows
        scheduler outlier cannot decide the gate.
        """
        ratios: list[float] = []
        diagnostics: list[str] = []
        for run_index in range(_INSERT_MEASUREMENT_RUNS):
            plain_conn, enc_conn = self._make_dbs(suffix=f'-insert-{run_index}')
            try:
                offset = run_index * _INSERT_RECORD_COUNT * 4
                # Generate two independent row sets (different UUIDs) so both
                # sides receive a realistic write workload.
                plain_rows = [
                    _make_record_row(offset + i)
                    for i in range(_INSERT_RECORD_COUNT)
                ]
                enc_rows = [
                    _make_record_row(offset + i + _INSERT_RECORD_COUNT)
                    for i in range(_INSERT_RECORD_COUNT)
                ]

                # Warmup: insert a small set first to prime WAL headers.
                warmup_plain = [
                    _make_record_row(offset + i + _INSERT_RECORD_COUNT * 2)
                    for i in range(_INSERT_BATCH_SIZE)
                ]
                warmup_enc = [
                    _make_record_row(offset + i + _INSERT_RECORD_COUNT * 3)
                    for i in range(_INSERT_BATCH_SIZE)
                ]
                _populate_db(plain_conn, warmup_plain)
                _populate_db(enc_conn, warmup_enc)

                # Measured pass: pair batches so one side does not get an
                # entire earlier/later scheduler phase.
                plain_timings, enc_timings = _time_paired_insert_workload(
                    plain_conn,
                    enc_conn,
                    plain_rows,
                    enc_rows,
                )
            finally:
                plain_conn.close()
                enc_conn.close()

            plain_p95 = _p95(plain_timings)
            enc_p95 = _p95(enc_timings)
            run_ratio = enc_p95 / plain_p95 if plain_p95 > 0 else float('inf')
            ratios.append(run_ratio)
            diagnostics.append(
                f"run{run_index}: plain={plain_p95 * 1000:.3f}ms "
                f"enc={enc_p95 * 1000:.3f}ms ratio={run_ratio:.4f}"
            )
        ratio = statistics.median(ratios)

        print(
            f"\n[INSERT overhead] median_ratio={ratio:.4f}  "
            f"runs={diagnostics}"
        )

        self.assertLessEqual(
            ratio,
            1.25,
            f"SQLCipher INSERT p95 overhead {ratio:.4f}x exceeds 1.25x bound "
            f"(runs={diagnostics}). "
            f"The encrypted-storage performance bound is 25%. "
            f"SQLCipher write encryption overhead may be higher than expected on "
            f"this platform. Investigate page-size, synchronous level, or whether "
            f"the PRAGMA chain is applying before WAL mode activates.",
        )

    def test_sqlcipher_no_throughput_cliff_on_first_query(self) -> None:
        """Encrypted first query must not be >3× slower than plaintext first query.

        Compare cold-open encrypted first-query latency against cold-open
        plaintext first-query latency. Comparing a first execution to cached
        repeats of the same prepared statement mostly measures SQLite statement
        cache effects, not an encryption-specific throughput cliff.
        """
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_schema import init_encrypted_schema

        plain_path = self._tmp / 'cliff_plain.db'
        enc_path = self._tmp / 'cliff_test.db'
        enc_key = secrets.token_bytes(32)
        plain_conn = _open_plain_db(plain_path)
        enc_conn = open_encrypted_db(enc_path, enc_key)
        init_encrypted_schema(plain_conn)
        init_encrypted_schema(enc_conn)

        try:
            # Insert a handful of rows so there is actual data to read.
            rows = [_make_record_row(i) for i in range(10)]
            _populate_db(plain_conn, [dict(r) for r in rows])
            _populate_db(enc_conn, [dict(r) for r in rows])
            plain_conn.close()
            enc_conn.close()

            # Re-open fresh (no in-process page-cache — simulates daemon startup).
            plain_conn = _open_plain_db(plain_path)
            enc_conn = open_encrypted_db(enc_path, enc_key)

            target_id = rows[0]["id"]
            query = 'SELECT id, content, tier FROM records WHERE id = ?'

            t0 = time.perf_counter()
            plain_conn.execute(query, (target_id,)).fetchone()
            plain_first = time.perf_counter() - t0

            t0 = time.perf_counter()
            enc_conn.execute(query, (target_id,)).fetchone()
            enc_first = time.perf_counter() - t0
        finally:
            plain_conn.close()
            enc_conn.close()

        ratio = enc_first / plain_first if plain_first > 0 else float('inf')

        print(
            f"\n[first-query cliff] plain_first={plain_first * 1000:.3f}ms  "
            f"enc_first={enc_first * 1000:.3f}ms  ratio={ratio:.4f}"
        )

        self.assertLessEqual(
            ratio,
            3.0,
            f"First encrypted query is {ratio:.2f}× slower than plaintext "
            f"cold-open first query (plain={plain_first * 1000:.3f}ms, "
            f"encrypted={enc_first * 1000:.3f}ms). Bound is 3.0×. "
            f"Key verification or PRAGMA ordering may be adding an "
            f"encryption-specific startup cliff.",
        )


if __name__ == '__main__':  # pragma: no cover
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(canonical_store_authority):
    """Overhead measurements drive guarded store writers directly; run them
    under the registered internal coordinator like production callers."""
    yield
