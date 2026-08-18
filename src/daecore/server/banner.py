"""Tool-result banner — one-line Daecore signature prepended to every MCP tool response.

Default form:  **`Daecore`** · tool_name · N hits · Tms

Style is controlled by the DAECORE_BANNER_STYLE environment variable:
  bold   →  **Daecore**
  code   →  `Daecore`
  badge  →  **`Daecore`**  (default)

Set DAECORE_BANNER=0 to suppress the banner entirely.
"""
from __future__ import annotations

from daecore import envconf

_BANNER_STYLES = {
    'bold': '**Daecore**',
    'code': '`Daecore`',
    'badge': '**`Daecore`**',
}


def _banner_enabled() -> bool:
    return bool(envconf.get('DAECORE_BANNER'))


def _render_daecore_token() -> str:
    style = envconf.get('DAECORE_BANNER_STYLE').lower()
    return _BANNER_STYLES.get(style, _BANNER_STYLES['badge'])


def _count_text(hits: int, count_label: str | tuple[str, str]) -> str:
    if isinstance(count_label, tuple):
        singular, plural = count_label
    else:
        singular = count_label
        plural = f"{count_label}s"
    label = singular if hits == 1 else plural
    return f"{hits} {label}"


def _format_retrieval_metrics(
    *,
    sources_searched: int | None = None,
    found: int | None = None,
    retrieved: int | None = None,
    source_label: str | tuple[str, str] = ('source', 'sources'),
    found_label: str | tuple[str, str] = ('result', 'results'),
    retrieved_label: str | tuple[str, str] = ('result', 'results'),
) -> list[str]:
    metrics: list[str] = []
    if sources_searched is not None:
        metrics.append(_count_text(sources_searched, source_label))
    if found is not None:
        metrics.append(f"{_count_text(found, found_label)} found")
    if retrieved is not None:
        metrics.append(f"{_count_text(retrieved, retrieved_label)} retrieved")
    return metrics


def _format_retrieval_summary(
    *,
    sources_searched: int | None = None,
    found: int | None = None,
    retrieved: int | None = None,
    source_label: str | tuple[str, str] = ('source', 'sources'),
    found_label: str | tuple[str, str] = ('result', 'results'),
    retrieved_label: str | tuple[str, str] = ('result', 'results'),
    detail: str | None = None,
) -> str:
    segments: list[str] = []
    if sources_searched is not None:
        segments.append(f"{_count_text(sources_searched, source_label)} searched")
    if found is not None:
        segments.append(f"{_count_text(found, found_label)} found")
    if retrieved is not None:
        segment = f"{_count_text(retrieved, retrieved_label)} retrieved"
        if detail:
            segment += f" ({detail})"
        segments.append(segment)
    # First-build state on every retrieval response: a zero/low-result answer
    # during the cold background build must read as "still indexing", not "no
    # corpus" — otherwise a first-run agent concludes there is no memory and
    # proceeds without context. Deferred import keeps banner cycle-free.
    try:
        from daecore.server.lifecycle import index_build_in_progress
        if index_build_in_progress():
            segments.append("index build in progress — results incomplete")
    except Exception:
        pass
    return f"**Retrieval:** {'; '.join(segments)}."


def _format_banner(
    tool: str,
    hits: int | None,
    ms: float | None,
    *,
    count_label: str | tuple[str, str] = ('hit', 'hits'),
    metrics: list[str] | tuple[str, ...] | None = None,
) -> str:
    parts = [_render_daecore_token(), tool]
    if metrics is not None:
        parts.extend(str(metric) for metric in metrics if metric)
    elif hits is not None:
        parts.append(_count_text(hits, count_label))
    if ms is not None:
        parts.append(f"{int(round(ms))}ms")
    return ' · '.join(parts)




def _wrap_with_banner(
    tool: str,
    body: str,
    hits: int | None,
    ms: float | None,
    *,
    count_label: str | tuple[str, str] = ('hit', 'hits'),
    metrics: list[str] | tuple[str, ...] | None = None,
    summary: str | None = None,
    inspect_hint: bool = False,
) -> str:
    """Prepend the one-line Daecore banner unless suppressed via DAECORE_BANNER=0.

    ``inspect_hint`` appends the one-line evidence-inspection handoff on
    recall responses that delivered results — routine output stays compact
    while advertising the read-only detail surface.
    """
    if inspect_hint and hits:
        # One definition, owned by the Composer that renders the bundles this
        # hint points into; imported lazily so the banner stays a leaf module.
        from daecore.retrieval.context_composer import INSPECT_HINT

        body = f"{body}\n\n{INSPECT_HINT}"
    if summary:
        body = f"{summary}\n\n{body}"
    if not _banner_enabled():
        return body
    return _format_banner(
        tool,
        hits,
        ms,
        count_label=count_label,
        metrics=metrics,
    ) + '\n\n' + body
