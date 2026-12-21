"""Select agent-memory folders from consent and refresh them for import."""
from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import replace
from pathlib import Path

from daecore import file_probe
from daecore.memory import consent as _consent
from daecore.memory.native_import.contracts import NativeMemorySource
from daecore.memory.native_import.folder_scan import refresh_native_memory_source
from daecore.memory.native_providers import (
    NATIVE_MEMORY_PROVIDERS,
    provider_for_consent_key,
    validate_provider_identity,
)
from daecore.workspace.identity import root_key


def select_consented_native_memory_sources(
    discovered: list[NativeMemorySource],
    *,
    state: dict[str, dict[str, object]],
    include_all_consent: bool,
) -> list[NativeMemorySource]:
    """Select enabled sources from one already-completed discovery pass."""
    by_key: dict[str, list[NativeMemorySource]] = {}
    for source in discovered:
        by_key.setdefault(source.consent_key, []).append(source)
    allowed_keys = {
        provider.consent_key_base
        for provider in NATIVE_MEMORY_PROVIDERS
        if not provider.workspace_scoped
    }
    if include_all_consent:
        allowed_keys.update(
            key for key in state if _supported_consent_key(key)
        )
    else:
        allowed_keys.update(source.consent_key for source in discovered)
    out: list[NativeMemorySource] = []
    for consent_key in sorted(allowed_keys):
        entry = state.get(consent_key)
        if not entry or entry.get('enabled') is not True:
            continue
        live_sources = by_key.get(consent_key, [])
        out.extend(_attributed_sources(live_sources, entry.get('workspace_id')))
        live_path_keys = {root_key(source.path) for source in live_sources}
        routes = _entry_routes(consent_key, entry, already_read=live_path_keys)
        if live_sources and not include_all_consent:
            continue
        live_segments = {source.segment_key for source in live_sources}
        out.extend(_consented_route(route, live_segments) for route in routes)
    return out


def _attributed_sources(sources, prior_workspace):
    """Keep durable attribution through transient registry failures."""
    for source in sources:
        if source.workspace_id is None and prior_workspace:
            source = replace(source, workspace_id=str(prior_workspace))
        yield source


def _entry_routes(
    consent_key: str,
    entry: dict[str, object],
    *,
    already_read: Collection[str] = (),
) -> Iterator[NativeMemorySource]:
    """Build each unchecked route only when requested."""
    source_paths = entry.get('source_paths')
    source_segments = _consent.entry_segments(consent_key, entry)
    kind = str(entry.get('kind') or '')
    if not isinstance(source_paths, list) or not source_paths:
        return iter(())
    validate_provider_identity(kind, consent_key)
    return (
        NativeMemorySource(
            kind=kind,
            path=Path(str(source_path)).expanduser(),
            files=(),
            consent_key=consent_key,
            workspace_id=(
                str(entry['workspace_id']) if entry.get('workspace_id') else None
            ),
            readable=False,
            segment_key=str(source_segments[str(source_path)]),
        )
        for source_path in source_paths
        if root_key(source_path) not in already_read
    )


def _consented_route(route: NativeMemorySource, live_segments: set[str]) -> NativeMemorySource:
    """Do not let two paths claim the same record identities."""
    if route.segment_key in live_segments:
        return route
    try:
        present = file_probe.path_is_dir(route.path)
    except OSError:
        return route
    return refresh_native_memory_source(route) if present else route


def consented_watch_routes() -> list[NativeMemorySource]:
    """Read event destinations without probing any agent folder."""
    return [
        route
        for key, entry in sorted(_consent.consent_state().items())
        if entry.get('enabled') is True
        for route in _entry_routes(key, entry)
    ]


def consented_native_memory_routes() -> list[NativeMemorySource]:
    """Check each connected directory without scanning its contents."""
    routes = []
    for route in consented_watch_routes():
        try:
            readable = file_probe.path_is_dir(route.path)
        except OSError:
            readable = False
        routes.append(replace(route, readable=readable))
    return routes


def refresh_consented_native_memory_sources() -> list[NativeMemorySource]:
    """Scan only the physical roots already named by durable consent."""
    return [
        refresh_native_memory_source(route)
        for route in consented_native_memory_routes()
    ]


def _supported_consent_key(consent_key: str) -> bool:
    try:
        provider_for_consent_key(consent_key)
    except ValueError:
        return False
    return True
