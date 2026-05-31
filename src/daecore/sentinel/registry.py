"""Canonical inventory of Daecore-owned sentinel keys."""
from __future__ import annotations

from collections.abc import Mapping

from daecore.sentinel.types import SentinelKey

_KNOWN_KEYS: Mapping[str, str] = {
    'claude.mcp.daecore': '1',
    'claude.hooks.session-start-banner': '1',
    'claude.hooks.session-daemon-autostart': '1',
    'claude.hooks.user-prompt-intent-hint': '1',
    'claude.hooks.pre-agent-daecore-reminder': '1',
    'claude.hooks.stop-write-nudge': '1',
    'claude.hooks.salience-budget-reset': '1',
    'claude.hooks.lib-daecore-client': '1',
    'claude.hooks.lib.risk-domains': '1',
    'claude.hooks.lib-daecore-write-outbox': '1',
    'claude.hooks.lib-daecore-dedup': '1',
    'claude.hooks.lib-daecore-telemetry': '1',
    'codex.mcp_servers.daecore': '1',
    'codex.mcp_servers.daecore.env': '1',
    'codex.mcp_servers.daecore.tools.recall_lessons': '1',
    'codex.mcp_servers.daecore.tools.recall_errors': '1',
    'codex.mcp_servers.daecore.tools.recall_decisions': '1',
    'codex.mcp_servers.daecore.tools.prepare_agent_context': '1',
    'codex.mcp_servers.daecore.tools.remember': '1',
    'cursor.mcp.daecore': '1',
    'cursor.rules.memory-layer': '1',
}


class SentinelRegistry:
    """Static sentinel key registry.

    New Daecore-owned install surfaces are source-code changes: add a
    key here, add/update the setup template, and let the registry tests
    prove the two stayed in sync.
    """

    def __init__(self, keys: Mapping[str, str] | None = None) -> None:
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
        """Return every registered sentinel key."""
        return frozenset(self._versions)

    def version_for(self, key: SentinelKey) -> str | None:
        """Return the current version for ``key``, if registered."""
        return self._versions.get(key)


def known_keys() -> frozenset[SentinelKey]:
    """Return the default registry's known keys."""
    return SentinelRegistry().known_keys()
