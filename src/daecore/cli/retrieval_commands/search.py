"""The search command and snippet rendering."""
from __future__ import annotations

import sys

from daecore import envconf, term
from daecore.cli import data, exit_codes
from daecore.cli.retrieval_commands.refresh import _refuse_live_residency_escalation


def _query_variant_pairs(model, query_text: str, query_embedding) -> list[tuple[str, object]]:
    from daecore.retrieval import query_variant_pairs

    return query_variant_pairs(model, query_text, query_embedding)


# Snippet window + sentence-boundary truncation. 500 chars gives the
# user enough context to judge relevance without dumping a wall of text
# per hit. Cutting at a sentence boundary near the limit keeps the tail
# readable instead of slicing mid-word.
_SNIPPET_WINDOW = 500


_SNIPPET_BOUNDARY_LOOKBACK = 120  # search this far back from cap for a boundary


def _truncate_at_sentence_boundary(text: str, max_chars: int = _SNIPPET_WINDOW) -> str:
    text = (text or '').strip()
    if len(text) <= max_chars:
        return text
    head = text[:max_chars]
    # Prefer a paragraph break, then sentence-ending punctuation, then a space.
    cut_window = head[max(0, max_chars - _SNIPPET_BOUNDARY_LOOKBACK):]
    offset = max_chars - len(cut_window)
    for boundary in ('\n\n', '. ', '! ', '? ', '\n'):
        idx = cut_window.rfind(boundary)
        if idx >= 0:
            return (head[:offset + idx + len(boundary)]).rstrip() + ' …'
    # Fallback: last whitespace before the cap.
    idx = head.rfind(' ')
    if idx > 0:
        return head[:idx].rstrip() + ' …'
    return head + '…'


def _format_search_hit(r: dict) -> str:
    """Render one CLI search result with a date + score + section header.

    Shows both `title` and `section_path` when they're distinct so the
    user can locate the chunk inside the file. Snippet uses sentence-
    boundary truncation at 500 chars.
    """
    score = r.get('score')
    score_str = f"{score:.3f}" if isinstance(score, int | float) else "bm25  "
    date = r.get('date') or '          '  # 10-char placeholder so columns align
    source = r.get('source', '?')
    title = r.get('title') or ''
    section = r.get('section_path') or ''
    if title and section and title != section:
        label = f"{title} -- {section}"
    else:
        label = title or section or '?'
    snippet = _truncate_at_sentence_boundary(r.get('text') or '')
    return (
        f"\n[{score_str}] {date} ({source}) {label}\n"
        f"  {r.get('source_path', '?')}\n"
        f"  {snippet}"
    )


def cmd_search(args):
    import daecore.cli.retrieval_commands as _pkg
    from daecore import storage
    from daecore.retrieval.indexer import (
        _index_is_stale,
        build_index,
        make_embedder,
        query_path_providers,
    )
    from daecore.retrieval.searcher import SemanticSearcher
    from daecore.storage.index_generations import index_exists

    config = _pkg._load_config(args)
    db_path = config.index_path
    if not index_exists(db_path):
        term.step('fail', 'no index', stream=sys.stderr)
        term.fix_hint('daecore refresh', stream=sys.stderr)
        term.summary('search failed', ok=False, stream=sys.stderr)
        return exit_codes.FAILED

    # Staleness check: source mtimes or config-hash drift since the last
    # build. Without this the CLI happily searches an out-of-date or
    # cross-config index. The MCP server has the same check; keeping
    # CLI in parity prevents the two surfaces from diverging silently.
    if _index_is_stale(config):
        if bool(envconf.get('DAECORE_AUTO_REFRESH_ON_STALE')):
            term.step(
                'info', 'index is stale',
                detail='auto-refreshing (DAECORE_AUTO_REFRESH_ON_STALE=1)',
                stream=sys.stderr,
            )
            from daecore.inference.residency import ResidencyEscalationRequired

            try:
                build_index(config)
            except ResidencyEscalationRequired as exc:
                return _refuse_live_residency_escalation(exc)
        else:
            term.step(
                'warn', 'index is stale',
                detail='search results may be out of date', stream=sys.stderr,
            )
            term.fix_hint('daecore refresh', stream=sys.stderr)

    try:
        searcher = SemanticSearcher(
            str(db_path),
            embedder_model=config.embedder_model,
            reranker_model=config.reranker_model,
            announce_drift=False,
        )
    except storage.SchemaMismatchError as e:
        term.step('warn', 'index schema mismatch', detail=str(e), stream=sys.stderr)
        term.fix_hint('daecore refresh', stream=sys.stderr)
        term.summary('search deferred until the index is rebuilt', ok=False, stream=sys.stderr)
        return exit_codes.DRIFT
    try:
        drift_report = getattr(searcher, 'drift_report', None)
        degraded = bool(drift_report and drift_report.degraded)
        if degraded:
            term.step(
                'warn', 'index degraded', detail=drift_report.message,
                stream=sys.stderr,
            )
            term.fix_hint('daecore refresh --all', stream=sys.stderr)

        model = make_embedder(
            providers=query_path_providers(),
            model_id=config.embedder_model,
        )
        q_emb = list(model.embed([storage.EMBED_QUERY_PREFIX + args.query]))[0]

        if args.pipeline == 'dense':
            results = searcher.search(
                q_emb, source_filter=args.source, threshold=args.threshold,
                max_results=args.top_k,
            )
        else:
            results = searcher.hybrid_search(
                args.query, q_emb, source_filter=args.source,
                top_k=args.top_k, top_n=max(args.top_k * 4, 20),
                dense_threshold=args.threshold,
                fusion=config.fusion.mode, alpha=config.fusion.alpha,
                query_variants=_query_variant_pairs(model, args.query, q_emb),
            )

        # A dense pool the lane could not serve at full depth silently omits
        # whatever a source filter would have admitted past the cut, so it is
        # reported alongside the results rather than left to the result count.
        # Reported, NOT folded into `degraded`: exit 3 (DRIFT) is contract-
        # documented as migration-clearable drift, and a corpus-size ceiling
        # is not something `daecore refresh --all` can change — mapping it there
        # gave every large-corpus search a permanently non-zero exit with no
        # clearing action.
        dense_degradation = getattr(searcher, 'dense_degradation', None)
        if dense_degradation is not None:
            term.step(
                'warn', 'dense recall truncated',
                detail=dense_degradation.message, stream=sys.stderr,
            )

        if not results:
            # The default 0.30 threshold is the most common reason a
            # query returns nothing; suggest the relaxation up front so
            # the user doesn't have to read the help to diagnose.
            term.step(
                'info', 'no matches above threshold',
                detail=(
                    'try `--threshold 0.20` to relax the cut, or '
                    '`--pipeline dense` to skip the BM25-fusion floor'
                ),
                stream=sys.stdout,
            )
            term.summary('no search matches found', stream=sys.stdout)
            return exit_codes.DRIFT if degraded else exit_codes.OK

        for r in results:
            data.emit(_format_search_hit(r))
        return exit_codes.DRIFT if degraded else exit_codes.OK
    finally:
        searcher.close()
