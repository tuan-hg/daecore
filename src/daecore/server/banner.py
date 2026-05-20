"""Tool-result banner — one-line Daecore signature prepended to every MCP tool response.

Default form:  **`Daecore`** · tool_name · N hits · Tms

Style is controlled by the DAECORE_BANNER_STYLE environment variable:
  bold   →  **Daecore**
  code   →  `Daecore`
  badge  →  **`Daecore`**  (default)

Set DAECORE_BANNER=0 to suppress the banner entirely.
"""
from __future__ import annotations

import os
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


def _format_banner(tool: str, hits: int | None, ms: float | None) -> str:
    parts = [_render_daecore_token(), tool]
    if hits is not None:
        parts.append(f"{hits} hit{'' if hits == 1 else 's'}")
    if ms is not None:
        parts.append(f"{int(round(ms))}ms")
    return ' · '.join(parts)


def _wrap_with_banner(
    tool: str, body: str, hits: int | None, ms: float | None,
) -> str:
    """Prepend the one-line Daecore banner unless suppressed via DAECORE_BANNER=0."""
    if not _banner_enabled():
        return body
    return _format_banner(tool, hits, ms) + '\n\n' + body
