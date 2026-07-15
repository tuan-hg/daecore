"""Memory-record projection and reference-graph population for index builds.

Re-derives the index rows whose source of truth is NOT the corpus files:
live memory records (the memory STORE is authoritative; a rebuild wipes and
re-projects them, reusing cached embeddings for unchanged content) and the
`chunk_references` graph edges extracted from freshly indexed chunks. Both
are fail-soft relative to the corpus build: a projection failure degrades
memory recall to the lexical fallback, and the reference wrapper owns its
own transaction so the scoped-absorb path can instead run the `_locked`
body inside the caller's transaction for atomic corpus+refs replacement.

Embedder access and build-pipeline helpers resolve through
`daecore.retrieval.indexer` at call time, so a monkeypatched
`indexer.<name>` is honored regardless of which module hosts the caller.
"""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import storage
from daecore.config import Config
from daecore.parsers import expand_paths
from daecore.term import Progress
from daecore.term import task as _term_task


def _plan_memory_embed(
    config: Config, embedding_cache: dict[str, list[float]] | None = None,
) -> tuple[list, int]:
    """Read the memory store and count how many live records will actually embed.

    Lets the global core fold the memory-embed misses into the unified
    `ingesting` bar by sizing the segment up front. Mirrors
    `project_all_records`' gates exactly (TERMINAL_STATES skip + scanner-flagged
    skip + raw-content
    cache key) so the count never drifts from the work later done. Fail-soft: a
    store-open failure returns ([], 0) and the projection itself also degrades
    soft — the bar simply carries no memory segment.
    """
    try:
        from daecore.memory import MemoryStore
        from daecore.memory.policy import TERMINAL_STATES
        records = MemoryStore(config).list_records()
        cache = embedding_cache or {}
        n = sum(
            1 for r in records
            if r.state not in TERMINAL_STATES
            and (getattr(r, 'metadata', None) or {}).get('scanner_flagged') is not True
            and r.content not in cache
        )
        return records, n
    except Exception as e:  # noqa: BLE001 — fail-soft, mirrors _project_memory_records
        # A store read/decrypt failure here must NOT be silent: the empty result
        # makes _project_memory_records early-return without its own skip print,
        # so a rebuild would atomically swap in an index with ZERO memory rows
        # (recall degraded to lexical) and no operator signal. Emit the same skip
        # message the projection would — exactly once, since records=[] then
        # short-circuits the projection's reader.
        print(
            f"  memory-record projection skipped ({e}); memory recall "
            f"degrades to the lexical fallback until the next refresh",
            file=sys.stderr,
        )
        return [], 0


def _project_memory_records(
    conn, config: Config, *,
    embedding_cache: dict[str, list[float]] | None = None,
    records: list | None = None,
    embedder=None,
    progress=None,
    progress_base: int = 0,
    progress_units_by_content: dict[str, int] | None = None,
) -> int:
    """Re-project every live memory record into the freshly built index.

    The rebuild wiped the chunks table (memory rows included), and the
    memory STORE — not the index — is their source of truth, so the rebuild
    re-derives them the same way it re-derives corpus rows from docs.

    `records` (pre-read by the caller via `_plan_memory_embed`) avoids a second
    store decrypt; None falls back to reading the store here. `embedding_cache`
    (raw content -> prior embedding) lets an unchanged record reuse its vector
    instead of re-embedding — a fully warm memory set never touches the embedder.

    `embedder` is the corpus pass's co-loaded model, reused so the memory phase
    never reloads; None lazy-loads on the first miss. `progress` (+`progress_base`)
    folds the memory-embed misses into the caller's shared cost-weighted
    `ingesting` bar; without it a private `ingesting (memory)` bar is owned (the
    standalone path).

    Fail-soft: a projection failure costs memory-side index freshness only
    (recall falls back to the lexical scorer), never the build. Commits its
    own transaction; runs after the corpus commit so a failure here cannot
    roll back corpus rows.
    """
    try:
        from daecore.memory import index_projection
        from daecore.retrieval import indexer as _ix
        if records is None:
            from daecore.memory import MemoryStore
            records = MemoryStore(config).list_records()
        if not records:
            return 0
        # Reuse the co-loaded embedder; else lazy-build on the first miss only.
        holder: dict[str, object] = {'m': embedder}

        def _embed(texts):
            model = holder.get('m')
            if model is None:
                with _term_task('loading embedder', stream=sys.stderr) as _t:
                    model = _ix.make_embedder(
                        providers=_ix._embedder_providers(),
                        model_id=config.embedder_model,
                    )
                    _t.stop(detail=config.embedder_model)
                holder['m'] = model
            # parallel=None -> in-process (see _build_global_index_core): the spawn
            # worker can't see the custom-encoder registration, so projecting
            # memory records under gte would otherwise crash.
            emb_iter = model.embed(texts, batch_size=_ix.EMBED_BATCH_SIZE, parallel=None)
            out = []
            if progress is not None:
                # Advance the caller's shared cost-weighted `ingesting` bar over
                # the misses.
                done_units = 0
                units_by_content = progress_units_by_content or {}
                for text, emb in zip(texts, emb_iter, strict=True):
                    out.append(emb)
                    done_units += units_by_content.get(
                        text,
                        _ix._estimate_embed_progress_units(text, config.embedder_model),
                    )
                    progress.update(progress_base + done_units)
            else:
                with Progress('  ingesting (memory)', len(texts)) as p:
                    for done, emb in enumerate(emb_iter):
                        out.append(emb)
                        p.update(done + 1)
            return out

        try:
            count = index_projection.project_all_records(
                conn, records, _embed, embedding_cache=embedding_cache,
            )
        finally:
            # Only drop a locally-loaded embedder; a caller-supplied (co-loaded)
            # one is the caller's to free.
            if embedder is None and holder.get('m') is not None:
                del holder['m']
        conn.commit()
        return count
    except Exception as e:  # noqa: BLE001
        print(
            f"  memory-record projection skipped ({e}); memory recall "
            f"degrades to the lexical fallback until the next refresh",
            file=sys.stderr,
        )
        return 0


def _populate_references(conn, raw_chunks, chunk_ids, config: Config) -> int:
    """Build the reference registry, extract refs per chunk, bulk-insert.

    Owns its own BEGIN/commit — the global rebuild calls this AFTER its corpus
    tx has already committed (the temp+swap makes that whole path atomic). The
    scoped per-workspace absorb instead needs ref population to be atomic WITH
    its in-place corpus replacement, so it calls `_populate_references_locked`
    directly inside its open tx rather than this wrapper.
    """
    if not config.graph.enabled or not config.graph.patterns:
        return 0

    from daecore.retrieval import indexer as _ix

    cur = conn.cursor()
    cur.execute('BEGIN')
    try:
        n_inserted = _ix._populate_references_locked(conn, raw_chunks, chunk_ids, config)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return n_inserted


def _populate_references_locked(conn, raw_chunks, chunk_ids, config: Config) -> int:
    """Reference-population body with NO transaction management — the caller
    owns the open transaction.

    Lets the scoped per-workspace absorb run ref population inside the SAME tx
    as its corpus delete+insert, so a ref-extraction failure rolls the whole
    replacement back: no committed-corpus + deleted-refs partial state on the
    shared live index. References FK to chunks inserted earlier in the same tx
    (visible without an intervening commit).
    """
    if not config.graph.enabled or not config.graph.patterns:
        return 0

    from daecore.graph import extract as graph_extract

    indexed_files: list[Path] = []
    for source in config.sources:
        indexed_files.extend(expand_paths(
            source.path,
            source.path_glob,
            source.glob,
            source.recursive,
            config.repo_root,
            exclude_globs=source.exclude_globs,
        ))

    registry = graph_extract.build_reference_registry(
        config.repo_root, indexed_files,
    )
    print(f"  reference registry: {len(registry)} keys", file=sys.stderr)
    compiled = graph_extract.compile_patterns(config.graph)

    n_inserted = 0
    for chunk, cid in zip(raw_chunks, chunk_ids, strict=True):
        refs = graph_extract.extract_references(
            chunk['content'], registry, compiled,
        )
        own_path = chunk.get('source_path') or ''
        refs = [(d, t, c) for d, t, c in refs if d != own_path]
        n_inserted += storage.insert_references(conn, cid, refs)

    print(f"  chunk_references rows: {n_inserted} edges inserted", file=sys.stderr)
    return n_inserted
