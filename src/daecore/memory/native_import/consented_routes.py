"""The folders consent already names, as sources: for event routing, for catch-up, and beside a fresh scan."""
from __future__ import annotations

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
        if live_sources:
            # Registry attribution is best-effort. A transient read failure (or
            # an temporarily absent registration) must not turn a successfully
            # resolved, consented source into unattributed data on the next
            # automatic sync. Keep the last durable provenance until a newer
            # non-null resolution supersedes it.
            prior_workspace = entry.get('workspace_id')
            for source in live_sources:
                if source.workspace_id is None and prior_workspace:
                    source = replace(
                        source,
                        workspace_id=str(prior_workspace),
                    )
                out.append(source)
        source_paths = entry.get('source_paths')
        source_segments = entry.get('source_segments')
        if not isinstance(source_segments, dict):
            raise _consent.NativeConsentError(
                f'native source {consent_key!r} has no segment identity map'
            )
        kind = str(entry.get('kind') or '')
        if not isinstance(source_paths, list) or not source_paths:
            continue
        validate_provider_identity(kind, consent_key)
        if live_sources and not include_all_consent:
            continue
        live_path_keys = {
            root_key(source.path)
            for source in live_sources
        }
        live_segments = {source.segment_key for source in live_sources}
        for source_path in source_paths:
            if root_key(source_path) in live_path_keys:
                continue
            out.append(_consented_route(NativeMemorySource(
                kind=kind,
                path=Path(str(source_path)),
                files=(),
                consent_key=consent_key,
                workspace_id=(
                    str(entry['workspace_id']) if entry.get('workspace_id') else None
                ),
                readable=False,
                segment_key=str(source_segments[str(source_path)]),
            ), live_segments))
    return out


def _consented_route(route: NativeMemorySource, live_segments: set[str]) -> NativeMemorySource:
    """A consented folder discovery stopped naming: still a source if it is still there.

    A folder whose segment a live one now holds stays unread, because both would
    claim the same record identities.
    """
    if route.segment_key in live_segments:
        return route
    try:
        present = file_probe.path_is_dir(route.path)
    except OSError:
        return route
    return refresh_native_memory_source(route) if present else route


def consented_native_memory_routes() -> list[NativeMemorySource]:
    """Return enabled source roots from consent without source discovery.

    File-event routing needs only the consent unit's kind and root path. Full
    discovery recursively scans every native source and consults the workspace
    registry, so doing it for each filesystem notification is needlessly
    expensive. These intentionally file-empty descriptors must be refreshed
    immediately before import.
    """
    routes: list[NativeMemorySource] = []
    for consent_key, entry in sorted(_consent.consent_state().items()):
        if entry.get('enabled') is not True:
            continue
        kind = str(entry.get('kind') or '')
        source_paths = entry.get('source_paths')
        source_segments = entry.get('source_segments')
        if not isinstance(source_segments, dict):
            raise _consent.NativeConsentError(
                f'native source {consent_key!r} has no segment identity map'
            )
        if not isinstance(source_paths, list) or not source_paths:
            continue
        validate_provider_identity(kind, consent_key)
        for source_path in source_paths:
            path = Path(str(source_path)).expanduser()
            try:
                readable = file_probe.path_is_dir(path)
            except OSError:
                readable = False
            routes.append(NativeMemorySource(
                kind=kind,
                path=path,
                files=(),
                consent_key=consent_key,
                workspace_id=(
                    str(entry['workspace_id']) if entry.get('workspace_id') else None
                ),
                readable=readable,
                segment_key=str(source_segments[str(source_path)]),
            ))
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
