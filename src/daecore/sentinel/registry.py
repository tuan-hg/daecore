"""Canonical inventory of Daecore-owned sentinel keys."""
from __future__ import annotations

from collections.abc import Mapping

from daecore.sentinel.types import SentinelKey

_KNOWN_KEYS: Mapping[str, str] = {
    'claude.mcp.daecore': '1',
    'claude.hooks.session-start-banner': '1',
    'claude.hooks.session-daemon-autostart': '1',
    'claude.hooks.user-prompt-salience': '1',
    'claude.hooks.posttooluse-salience': '1',
    'claude.hooks.pre-agent-daecore-reminder': '1',
    'claude.hooks.salience-budget-reset': '1',
    'claude.hooks.lib-daecore-client': '1',
    'claude.hooks.lib-daecore-write-outbox': '1',
    'claude.hooks.lib-daecore-dedup': '1',
    'claude.hooks.lib-daecore-telemetry': '1',
    'codex.mcp_servers.daecore': '1',
    'codex.mcp_servers.daecore.env': '1',
    'codex.mcp_servers.daecore.tools.recall': '1',
    'codex.mcp_servers.daecore.tools.recall_timeline': '1',
    'codex.mcp_servers.daecore.tools.recall_history': '1',
    'codex.mcp_servers.daecore.tools.inspect_memory': '1',
    'codex.mcp_servers.daecore.tools.remember': '1',
    'codex.hooks.session-context-bind': '1',
    'cursor.mcp.daecore': '1',
    'cursor.hooks.schema': '1',
    'cursor.hooks.session-context-bind': '1',
    'cursor.rules.memory-layer': '1',
}

# Retired sentinels: NO LONGER written/owned by Daecore, but still REFERENCED by
# a `remove-by-sentinel` cleanup patch so an update drops the stale
# registration a prior version installed (a renamed hook leaves the old sentinel
# behind otherwise). They are deliberately NOT in `known_keys()` — consumers
# (doctor install checks, drift) must not treat them as currently-owned/installed
# — but the registry knows their version so the template<->registry sync test
# accepts their presence in a removal op rather than flagging an unknown key.
_RETIRED_KEYS: Mapping[str, str] = {
    'claude.hooks.user-prompt-intent-hint': '1',  # renamed -> claude.hooks.user-prompt-salience@1
    'claude.hooks.stop-write-nudge': '1',
    # The per-facet recall tools and the composer collapsed into one `recall`
    # operation with a presentation `focus`. An installed config still carries
    # their grants; the TOML engine prunes owned blocks in its own namespace
    # that the template stopped shipping, so these need no removal op — they
    # are listed so drift tooling reads a leftover as Daecore's own retired
    # key rather than a foreign one.
    'codex.mcp_servers.daecore.tools.recall_risks': '1',
    'codex.mcp_servers.daecore.tools.recall_decisions': '1',
    'codex.mcp_servers.daecore.tools.brief': '1',
}


class SentinelRegistry:
    """Static sentinel key registry.

    New Daecore-owned install surfaces are source-code changes: add a
    key here, add/update the setup template, and let the registry tests
    prove the two stayed in sync. A sentinel that is RETIRED (renamed /
    removed) moves to ``_RETIRED_KEYS`` for as long as a remove-by-sentinel
    cleanup patch still references it.
    """

    def __init__(
        self,
        keys: Mapping[str, str] | None = None,
        retired: Mapping[str, str] | None = None,
    ) -> None:
        parsed: dict[SentinelKey, str] = {}
        for raw_key, version in (keys or _KNOWN_KEYS).items():
            key = SentinelKey.parse(raw_key)
            if key is None:
                raise ValueError(f'invalid sentinel key registered: {raw_key!r}')
            parsed[key] = version
        self._versions = parsed
        retired_parsed: dict[SentinelKey, str] = {}
        for raw_key, version in (retired if retired is not None else _RETIRED_KEYS).items():
            key = SentinelKey.parse(raw_key)
            if key is None:
                raise ValueError(f'invalid retired sentinel key registered: {raw_key!r}')
            retired_parsed[key] = version
        self._retired = retired_parsed

    def __contains__(self, key: SentinelKey) -> bool:
        return key in self._versions

    def known_keys(self) -> frozenset[SentinelKey]:
        """Return every ACTIVE registered sentinel key (excludes retired)."""
        return frozenset(self._versions)

    def retired_keys(self) -> frozenset[SentinelKey]:
        """Return retired sentinels still referenced by a removal patch."""
        return frozenset(self._retired)

    def all_items(self) -> dict[SentinelKey, str]:
        """Active + retired keys with versions — every sentinel the templates
        may legitimately reference (active via upsert, retired via remove)."""
        return {**self._versions, **self._retired}

    def version_for(self, key: SentinelKey) -> str | None:
        """Return the current version for ``key``, if registered."""
        return self._versions.get(key)


def known_keys() -> frozenset[SentinelKey]:
    """Return the default registry's known keys."""
    return SentinelRegistry().known_keys()
