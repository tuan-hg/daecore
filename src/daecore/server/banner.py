"""Optional one-line Daecore signature for administrative and write tools.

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


def _format_banner(
    tool: str,
    hits: int | None,
    ms: float | None,
    *,
    count_label: str | tuple[str, str] = ('hit', 'hits'),
) -> str:
    parts = [_render_daecore_token(), tool]
    if hits is not None:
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
) -> str:
    """Prepend the one-line Daecore banner unless suppressed via DAECORE_BANNER=0."""
    if not _banner_enabled():
        return body
    return _format_banner(
        tool,
        hits,
        ms,
        count_label=count_label,
    ) + '\n\n' + body
