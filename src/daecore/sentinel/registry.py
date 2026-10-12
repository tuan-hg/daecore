"""Canonical inventory of Daecore-owned sentinel keys."""
from __future__ import annotations

from collections.abc import Mapping

from daecore.sentinel.types import SentinelKey

_KNOWN_KEYS: Mapping[str, str] = {
    'shared.skill.daecore-management': '1',
    'claude.mcp.daecore': '1',
    'codex.mcp_servers.daecore': '1',
    'codex.mcp_servers.daecore.env': '1',
    'codex.mcp_servers.daecore.tools.recall': '1',
    'codex.mcp_servers.daecore.tools.timeline': '1',
    'codex.mcp_servers.daecore.tools.recent_context': '1',
    'codex.mcp_servers.daecore.tools.inspect': '1',
    'codex.mcp_servers.daecore.tools.browse': '1',
    'codex.mcp_servers.daecore.tools.explore_link': '1',
    'codex.mcp_servers.daecore.tools.fetch_stats': '1',
    'codex.mcp_servers.daecore.tools.health': '1',
    'codex.mcp_servers.daecore.tools.remember': '1',
    'cursor.mcp.daecore': '1',
    'cursor.hooks.schema': '1',
    'cursor.hooks.continuity': '1',
    'copilot.mcp.daecore': '1',
}

class SentinelRegistry:
    """Static sentinel key registry.

    New Daecore-owned install surfaces are source-code changes: add a
    key here, add/update the setup template, and let the registry tests
    prove the two stayed in sync. A key the templates stop shipping leaves
    the registry.
    """

    def __init__(
        self,
        keys: Mapping[str, str] | None = None,
    ) -> None:
        parsed: dict[SentinelKey, str] = {}
        for raw_key, version in (keys or _KNOWN_KEYS).items():
            key = SentinelKey.parse(raw_key)
            if key is None:
                raise ValueError(f'invalid sentinel key registered: {raw_key!r}')
            parsed[key] = version
        self._versions = parsed

    def __contains__(self, key: SentinelKey) -> bool:
        return key in self._versions

    def known_keys(self) -> frozenset[SentinelKey]:
        """Return every ACTIVE registered sentinel key (excludes retired)."""
        return frozenset(self._versions)

    def version_for(self, key: SentinelKey) -> str | None:
        """Return the current version for ``key``, if registered."""
        return self._versions.get(key)


def known_keys() -> frozenset[SentinelKey]:
    """Return the default registry's known keys."""
    return SentinelRegistry().known_keys()
