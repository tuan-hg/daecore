"""Find Claude Code's memory folders and place each in its workspace and consent unit."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

from daecore import file_probe, file_read
from daecore.memory import consent as _consent
from daecore.memory.native_import.claude_projects import WorkspaceRoots
from daecore.memory.native_import.contracts import NativeMemorySource
from daecore.memory.native_import.folder_scan import (
    DiscoveryBudget,
    refresh_native_memory_source,
    safe_resolve,
)
from daecore.memory.native_providers import SOURCE_CLAUDE
from daecore.paths import claude_config_home
from daecore.workspace.identity import root_key

_MAX_CLAUDE_SETTINGS_BYTES = 4 * 1024 * 1024


def discover_claude(
    root: Path,
    *,
    include_empty: bool,
    registry: object | None = None,
    budget: DiscoveryBudget | None = None,
) -> list[NativeMemorySource]:
    claude_home = claude_config_home(root)
    budget = budget or DiscoveryBudget.production()
    sources = _project_sources(
        claude_home / 'projects', WorkspaceRoots.registered(registry), include_empty=include_empty, budget=budget,
    )
    custom = _claude_custom_folder(claude_home, root)
    if custom is None:
        return sources
    custom_key = root_key(custom)
    if any(root_key(source.path) == custom_key for source in sources):
        # The setting hands this project's folder to every project.
        return [
            replace(source, workspace_id=None) if root_key(source.path) == custom_key else source
            for source in sources
        ]
    digest = hashlib.sha256(custom_key.encode('utf-8')).hexdigest()[:16]
    source = refresh_native_memory_source(NativeMemorySource(
        kind=SOURCE_CLAUDE,
        path=custom,
        files=(),
        # One folder for every project: it belongs to no workspace, and its
        # consent is its own. No encoded project path starts with the prefix,
        # and the hash keeps apart paths that Claude's encoding would merge.
        workspace_id=None,
        consent_key=f'imported:{SOURCE_CLAUDE}:custom-{digest}',
    ), budget=budget)
    return [*sources, source] if source.files or include_empty else sources


def _claude_custom_folder(claude_home: Path, user_home: Path) -> Path | None:
    """Where user settings point Claude's memory, under the rules Claude applies to the value.

    The result is the real folder, so a linked one gives the same identities and
    file events as a plain one, and None when it is unset, invalid or out of reach.
    A dotfile manager often links the settings file itself, so that resolves too.
    """
    settings_path = safe_resolve(claude_home / 'settings.json')
    if settings_path is None:
        return None
    try:
        settings = json.loads(file_read.read_bounded_regular(
            settings_path, max_bytes=_MAX_CLAUDE_SETTINGS_BYTES,
        ))
    except (OSError, ValueError, RecursionError):
        return None
    value = settings.get('autoMemoryDirectory') if isinstance(settings, dict) else None
    if not isinstance(value, str) or not value or '\0' in value:
        return None
    if value.startswith(('~/', '~\\')):
        below = os.path.normpath(value[2:] or os.curdir)
        if below == os.curdir or below.split(os.sep)[0] == os.pardir:
            return None
        value = os.path.join(user_home, value[2:])
    folder = os.path.normpath(value).rstrip('/\\')
    if not os.path.isabs(folder) or len(folder) < 3 or folder.startswith('\\\\'):
        return None
    resolved = safe_resolve(Path(folder))
    try:
        return resolved if resolved is not None and file_probe.path_is_dir(resolved) else None
    except OSError:
        return None


def _project_sources(
    projects_root: Path, roots: WorkspaceRoots, *, include_empty: bool, budget: DiscoveryBudget,
) -> list[NativeMemorySource]:
    """One source folder for each project Claude keeps memory for."""
    if not file_probe.path_is_dir(projects_root):
        return []
    connected = _claude_workspace_consent_keys(roots)
    sources: list[NativeMemorySource] = []
    for project_dir in _project_dirs(projects_root, budget):
        memory_dir = project_dir / 'memory'
        if not file_probe.path_is_dir(memory_dir):
            continue
        source = refresh_native_memory_source(_placed(memory_dir, roots, connected), budget=budget)
        if source.files or include_empty:
            sources.append(source)
    _reject_segment_collisions(sources)
    return sources


def _project_dirs(projects_root: Path, budget: DiscoveryBudget) -> list[Path]:
    budget.consume(projects_root, directories=1)
    folders = []
    with os.scandir(projects_root) as entries:
        for entry in entries:
            if entry.is_dir():
                budget.consume(projects_root, directories=1)
                folders.append(Path(entry.path))
            else:
                budget.consume(projects_root, files=1)
    return sorted(folders)


def _placed(
    memory_dir: Path, roots: WorkspaceRoots, connected: dict[str, tuple[str, dict[str, str]]],
) -> NativeMemorySource:
    """The folder with its workspace, consent unit and segment."""
    project = memory_dir.parent.name
    place = roots.place(project)
    workspace_id = place.workspace_id if place is not None else None
    segment = place.relative if place is not None else ''
    consent_key = f'imported:{SOURCE_CLAUDE}:{place.root_name if place is not None else project}'
    if workspace_id in connected:
        consent_key, segments = connected[workspace_id]
        segment = _persisted_segment_for_path(segments, memory_dir, default=segment)
    return NativeMemorySource(
        kind=SOURCE_CLAUDE, path=memory_dir, files=(), workspace_id=workspace_id,
        consent_key=consent_key, segment_key=segment,
    )


def _claude_workspace_consent_keys(roots: WorkspaceRoots) -> dict[str, tuple[str, dict[str, str]]]:
    """Persist one Claude source identity per registered workspace.

    A Claude directory may have been connected before its root was absorbed.
    Once that root belongs to a workspace, reuse the existing consent unit when
    exactly one maps there. Several previously independent consent units cannot
    be merged without changing durable imported-record identities, so refuse
    and require an explicit disconnect/reconnect instead of minting a third
    identity or choosing one arbitrarily.
    """

    candidates: dict[str, list[tuple[str, str, dict[str, str], bool]]] = {}
    for consent_key, entry in _consent.consent_state().items():
        if str(entry.get('kind') or '') != SOURCE_CLAUDE:
            continue
        workspace_id = entry.get('workspace_id')
        if not isinstance(workspace_id, str) or not workspace_id:
            places = [roots.place(Path(path).parent.name) for path in entry['source_paths']]
            owners = {place.workspace_id if place is not None else None for place in places}
            if len(owners) != 1 or None in owners:
                continue
            [workspace_id] = owners
        candidates.setdefault(workspace_id, []).append((
            consent_key,
            str(entry.get('source_ref') or consent_key),
            {str(path): str(segment) for path, segment in _consent.entry_segments(consent_key, entry).items()},
            bool(
                entry.get('enabled') is True
                and entry.get('lifecycle') not in {'disconnecting', 'disconnected'}
            ),
        ))

    keys: dict[str, tuple[str, dict[str, str]]] = {}
    for workspace_id, rows in candidates.items():
        active = [row for row in rows if row[3]]
        if len(active) > 1:
            refs = ', '.join(sorted({source_ref for _, source_ref, _, _ in active}))
            raise _consent.NativeConsentError(
                f'workspace {workspace_id!r} now contains multiple connected '
                f'Claude sources ({refs}); Daecore will not merge their stored '
                'identities. Disconnect all of them, run `daecore sync`, then '
                'connect the single workspace source it reports'
            )
        selected = active[0] if active else rows[0] if len(rows) == 1 else None
        if selected is not None:
            keys[workspace_id] = (selected[0], selected[2])
    return keys


def _reject_segment_collisions(sources: list[NativeMemorySource]) -> None:
    """Refuse physical roots that would mint the same record identity."""
    owners: dict[tuple[str, str], str] = {}
    for source in sources:
        key = (source.consent_key, source.segment_key)
        path = str(source.path)
        prior = owners.get(key)
        if prior is not None and prior != path:

            raise _consent.NativeConsentError(
                f'native source {source.consent_key!r} maps both {prior!r} and '
                f'{path!r} to segment {source.segment_key!r}; disconnect and '
                'reconnect that source before syncing'
            )
        owners[key] = path


def _persisted_segment_for_path(
    segments: dict[str, str],
    path: Path,
    *,
    default: str,
) -> str:
    """Preserve route identity across case-only path spelling changes."""

    key = root_key(path)
    for stored_path, segment in segments.items():
        if root_key(stored_path) == key:
            return segment
    return default
