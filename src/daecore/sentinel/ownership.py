"""Parser and renderer for ``_daecore_owned: <key>@<version>`` lines."""
from __future__ import annotations

import re

from daecore.sentinel.types import SentinelError, SentinelKey

_KEY_FRAGMENT = r'[A-Za-z0-9_./-]+'
_VERSION_FRAGMENT = r'[A-Za-z0-9_.-]+'


def _ownership_re(comment_prefix: str) -> re.Pattern[str]:
    escaped = re.escape(comment_prefix)
    return re.compile(
        rf'^[ \t]*{escaped}[ \t]*_daecore_owned:[ \t]*'
        rf'(?P<key>{_KEY_FRAGMENT})@(?P<version>{_VERSION_FRAGMENT})[ \t]*$',
        re.MULTILINE,
    )


def parse_ownership_line(text: str, *, comment_prefix: str) -> tuple[SentinelKey, str] | None:
    """Return ``(key, version)`` for the first ownership line in ``text``.

    Malformed ownership lines are treated as absent. This keeps setup
    engines fail-closed: they refuse to overwrite a file when ownership
    cannot be proven.
    """
    match = _ownership_re(comment_prefix).search(text)
    if not match:
        return None
    key = SentinelKey.parse(match.group('key'))
    if key is None:
        return None
    return key, match.group('version')


def render_ownership_line(
    key: SentinelKey,
    version: str,
    *,
    comment_prefix: str,
) -> str:
    """Render a canonical ownership line and verify it round-trips."""
    line = f'{comment_prefix} _daecore_owned: {key}@{version}'
    parsed = parse_ownership_line(line, comment_prefix=comment_prefix)
    if parsed != (key, version):
        raise SentinelError(f'ownership line does not round-trip: {line!r}')
    return line
