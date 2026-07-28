"""Dev-only query helpers — NOT for production code paths.

Hosts queries that demo / dev UI invokes but normal runtime never executes.
Kept separate from ``storage/__init__.py`` so ``from daecore.storage
import *`` in production code does not accidentally pull dev-only entry
points into the public surface.

The single public entry point is :func:`seed_demo_queries`, called by
``daecore console --demo`` to populate a query log with synthetic entries that
exercise the UI's Queries panel renderer (file-path discriminator for
``brief`` rows, 7d Coverage heatmap taper, tool variety).

Determinism: the seed parameter is forwarded to ``random.Random``;
default ``0xDEAD_BEEF`` produces stable output for reproducible
screenshots. Tests pass their own seed to lock fixtures.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from daecore.storage import open_db
from daecore.storage.index_generations import index_exists


@dataclass(frozen=True)
class SeedDemoResult:
    """Outcome of one :func:`seed_demo_queries` call.

    ``status`` ∈ ``{"seeded", "no_index", "no_chunks"}``.

    - ``"seeded"`` — ``written`` query entries appended to ``log_path``.
    - ``"no_index"`` — ``index_path`` does not exist; nothing written.
    - ``"no_chunks"`` — index opened but empty; nothing written.
    """

    status: str
    written: int
    detail: str = ''


def seed_demo_queries(
    index_path: Path,
    log_path: Path,
    *,
    seed: int = 0xDEAD_BEEF,
    count: int = 30,
) -> SeedDemoResult:
    """Append ``count`` synthetic queries to ``log_path`` sampling from the
    live index at ``index_path``.

    Refuses to run without an index — empty rows degrade the demo. When
    the index exists but holds zero chunks, also refuses (the demo
    needs concrete chunk_ids to render the Queries panel correctly).

    The synthetic queries mix tool names (``recall_*`` + one
    ``brief`` call), spread
    timestamps over the last 7 days with a recency-weighted taper, and
    vary ``cache_hit`` and ``duration_ms`` so the dashboard ribbons show
    realistic variance.
    """
    # This dev-only storage helper is invoked by the operator-plane CLI.
    # Keep observability wiring lazy so the storage package does not acquire a
    # module-level dependency on the higher observability layer.
    from daecore.observability.query_log import QUERY_RESULT_SCHEMA_VERSION
    from daecore.observability.rotate import append_with_rotation

    if not index_exists(index_path):
        return SeedDemoResult(
            status='no_index',
            written=0,
            detail=f'no index at {index_path}',
        )

    rng = random.Random(seed)
    conn = open_db(index_path)
    try:
        # Deterministic id-order so the rng's chunk picks are stable
        # across runs; SQLite's RANDOM() is not seedable, so source-side
        # randomness would break screenshot reproducibility.
        rows = conn.execute(
            'SELECT id, source, source_path, section_path FROM chunks '
            'ORDER BY id LIMIT 40'
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return SeedDemoResult(
            status='no_chunks',
            written=0,
            detail='index has zero chunks',
        )

    chunks = [
        {
            'id': r[0],
            'source': r[1] or '?',
            'source_path': r[2] or '',
            'section_path': r[3],
        }
        for r in rows
    ]

    # Tool/query templates. ``brief`` is intentionally one of
    # the tools so the Queries panel renders its file-path discriminator.
    markdown_context_sample = next(
        (
            c['source_path']
            for c in chunks
            if c['source_path'].replace('\\', '/').endswith('.md')
        ),
        'api/src/payments/stripe.ts',
    )
    samples: list[tuple[str, str]] = [
        ('recall_risks', 'stripe webhook signature verification'),
        ('recall_risks', 'idempotency key collision under retries'),
        ('recall_risks', 'jwt token rotation grace window'),
        ('recall_risks', 'payment failure recovery'),
        ('recall_risks', 'database deadlock under high contention'),
        ('recall_decisions', 'rail switch deadline'),
        ('recall_decisions', 'sqlite vs postgres for embeddings'),
        ('recall_research', 'late chunking for retrieval quality'),
        ('recall_handoffs', 'compliance migration status'),
        ('brief', 'api/src/payments/stripe.ts'),
        ('brief', markdown_context_sample),
    ]

    log_path.parent.mkdir(parents=True, exist_ok=True)

    now = datetime.now(UTC)
    serialized_entries: list[str] = []
    for i in range(count):
        tool, q = rng.choice(samples)
        # Spread over last 7 days, weighted toward recent so the
        # 7d Coverage heatmap has a realistic taper.
        hours_back = rng.choices(
            [rng.uniform(0, 6), rng.uniform(6, 48), rng.uniform(48, 168)],
            weights=[5, 3, 2],
        )[0]
        ts_dt = now - timedelta(hours=hours_back)
        iso_ts = (
            ts_dt.strftime('%Y-%m-%dT%H:%M:%S.')
            + f'{ts_dt.microsecond // 1000:03d}Z'
        )
        entry_id = (
            f'q-{ts_dt.strftime("%Y-%m-%dT%H%M%S-%f")}-demo{i}'
        )
        n_results = rng.randint(2, 5)
        picked = rng.sample(chunks, min(n_results, len(chunks)))
        entry_chunks = []
        for rank, c in enumerate(picked):
            score = round(rng.uniform(0.55, 0.95) - rank * 0.05, 4)
            entry_chunks.append(
                {
                    'chunk_id': c['id'],
                    'source': c['source'],
                    'source_path': c['source_path'],
                    'section_path': c['section_path'],
                    'score': score,
                    'score_layers': {'final': score},
                    'shown': 'delivered',
                }
            )
        entry = {
            'id': entry_id,
            'ts': iso_ts,
            'result_schema_version': QUERY_RESULT_SCHEMA_VERSION,
            'tool': tool,
            'query': q,
            'chunk_count': len(entry_chunks),
            'duration_ms': rng.choice([18, 31, 42, 67, 89, 124, 203]),
            'cache_hit': rng.random() < 0.25,
            'chunks': entry_chunks,
            'channel_status': {
                'corpus': {
                    'attempted': True,
                    'delivered_rows': len(entry_chunks),
                    'computed_only_rows': 0,
                    'degraded': False,
                },
                'memory': {
                    'attempted': False,
                    'delivered_rows': 0,
                    'computed_only_rows': 0,
                    'degraded': False,
                },
            },
        }
        serialized_entries.append(
            json.dumps(entry, ensure_ascii=False, separators=(',', ':')) + '\n'
        )
    if serialized_entries:
        # Demo seeding shares the production writer's logical-log lock and
        # rotation contract. A direct append can tear a live query stream when
        # the daemon records a recall at the same time.
        append_with_rotation(log_path, ''.join(serialized_entries))

    return SeedDemoResult(
        status='seeded',
        written=len(serialized_entries),
        detail=f'from {len(chunks)} chunks → {log_path}',
    )
