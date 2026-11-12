"""Find Claude Code's memory folders and place each in its workspace and consent unit."""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import replace
from pathlib import Path

from daecore import file_probe, file_read
from daecore.memory import consent as _consent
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
    project_root: Path | None,
    include_empty: bool,
    registry: object | None = None,
    budget: DiscoveryBudget | None = None,
) -> list[NativeMemorySource]:
    claude_home = claude_config_home(root)
    budget = budget or DiscoveryBudget.production()
    sources = _discover_claude_sources(
        claude_home / 'projects',
        project_root=project_root,
        include_empty=include_empty,
        registry=registry,
        budget=budget,
    )
    custom = None if project_root is not None else _claude_custom_folder(claude_home, root)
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


def _discover_claude_sources(
    projects_root: Path,
    *,
    project_root: Path | None,
    include_empty: bool,
    registry: object | None = None,
    budget: DiscoveryBudget | None = None,
) -> list[NativeMemorySource]:
    if not file_probe.path_is_dir(projects_root):
        return []
    registered_workspaces = _claude_project_workspaces(registry)
    expected_project_dir = (
        _encode_claude_project_dir(project_root) if project_root is not None else None
    )
    target_workspace_id = (
        _workspace_containing_path(project_root, registered_workspaces)
        if project_root is not None
        else None
    )
    workspace_consent_keys = _claude_workspace_consent_keys(
        registered_workspaces,
    )
    sources: list[NativeMemorySource] = []
    budget = budget or DiscoveryBudget.production()
    budget.consume(projects_root, directories=1)
    project_dirs = []
    with os.scandir(projects_root) as entries:
        for entry in entries:
            if entry.is_dir():
                budget.consume(projects_root, directories=1)
                project_dirs.append(Path(entry.path))
            else:
                budget.consume(projects_root, files=1)
    for project_dir in sorted(project_dirs):
        encoded_project = project_dir.name
        workspace = _workspace_for_claude_project(
            encoded_project,
            registered_workspaces,
        )
        if (
            target_workspace_id is not None
            and (workspace is None or workspace[0] != target_workspace_id)
        ):
            continue
        if (
            target_workspace_id is None
            and expected_project_dir is not None
            and encoded_project.lower() != expected_project_dir.lower()
        ):
            continue
        memory_dir = project_dir / 'memory'
        if not file_probe.path_is_dir(memory_dir):
            continue
        workspace_id = workspace[0] if workspace is not None else None
        consent_segment = workspace[1] if workspace is not None else encoded_project
        persisted = workspace_consent_keys.get(workspace_id or '')
        consent_key = (
            persisted[0]
            if persisted is not None
            else f'imported:{SOURCE_CLAUDE}:{consent_segment}'
        )
        proposed_segment = workspace[2] if workspace is not None else ''
        segment_key = (
            _persisted_segment_for_path(
                persisted[1], memory_dir, default=proposed_segment,
            )
            if persisted is not None
            else proposed_segment
        )
        source = refresh_native_memory_source(NativeMemorySource(
            kind=SOURCE_CLAUDE,
            path=memory_dir,
            files=(),
            workspace_id=workspace_id,
            consent_key=consent_key,
            segment_key=segment_key,
        ), budget=budget)
        if source.files or include_empty:
            sources.append(source)
    _reject_segment_collisions(sources)
    return sources


def _encode_claude_project_dir(project_root: Path) -> str:
    """Claude Code's folder name for a project: every other character becomes a dash.

    Claude shortens names over 200 characters with a hash of its own, so those
    keep their memory but match no workspace.
    """
    return re.sub(r'[^a-zA-Z0-9]', '-', str(Path(project_root).expanduser().resolve()))


def _claude_project_workspaces(
    registry: object | None = None,
) -> tuple[tuple[str, Path, str], ...]:
    """Registered roots prepared for Claude project-dir attribution.

    A global sweep visits every consented project dir at once, so attribution
    has to follow the dir being scanned rather than one caller-supplied root —
    resolving against a single root would stamp every project with that root's
    workspace, or with None when there is no root at all.

    The encoded root is kept beside the real root. Exact matches are cheap;
    nested projects are verified against real descendants before inheriting a
    workspace, because Claude's encoding is lossy and a string-prefix match
    alone can confuse a sibling path with a child path.
    """
    from daecore.workspace.registry import load_registry

    if registry is not None:
        return _workspace_attribution_rows(registry)
    try:
        return _workspace_attribution_rows(load_registry())
    except Exception:  # noqa: BLE001 — durable consent preserves prior attribution
        return ()


def _workspace_attribution_rows(
    registry: object,
) -> tuple[tuple[str, Path, str], ...]:
    entries = [
        (
            _encode_claude_project_dir(Path(entry.root_path)).lower(),
            Path(entry.root_path).expanduser().resolve(),
            entry.workspace_id,
        )
        for entry in registry.workspaces
        if entry.root_path
    ]
    return tuple(sorted(entries, key=lambda item: len(item[0]), reverse=True))


def _workspace_for_claude_project(
    encoded_project: str,
    workspaces: tuple[tuple[str, Path, str], ...],
) -> tuple[str, str, str] | None:
    """Resolve a Claude directory to workspace id, root key, and relative cwd."""
    target = encoded_project.lower()
    for encoded_root, root, workspace_id in workspaces:
        if target == encoded_root:
            return workspace_id, _encode_claude_project_dir(root), ''
        if target.startswith(f'{encoded_root}-'):
            descendant = _encoded_descendant(root, target)
            if descendant is not None:
                relative = descendant.relative_to(root.resolve()).as_posix()
                return workspace_id, _encode_claude_project_dir(root), relative
    return None


def _workspace_containing_path(
    path: Path,
    workspaces: tuple[tuple[str, Path, str], ...],
) -> str | None:
    """Return the deepest registered workspace containing one real path."""
    try:
        resolved = path.expanduser().resolve()
    except OSError:
        return None
    owners: list[tuple[int, str]] = []
    for _encoded_root, root, workspace_id in workspaces:
        try:
            resolved.relative_to(root.resolve())
        except (OSError, ValueError):
            continue
        owners.append((len(root.parts), workspace_id))
    return max(owners)[1] if owners else None


def _encoded_descendant(root: Path, target: str) -> Path | None:
    """Return the real descendant whose Claude encoding is ``target``.

    Only branches whose encoded path is a prefix of the target are visited, so
    this does not turn native-memory discovery into a recursive workspace scan.
    """
    try:
        resolved_root = root.resolve()
    except OSError:
        return None
    pending = [resolved_root]
    seen = {resolved_root}
    while pending:
        current = pending.pop()
        try:
            children = current.iterdir()
        except OSError:
            continue
        for child in children:
            try:
                if not file_probe.path_is_dir(child):
                    continue
                resolved = child.resolve()
                resolved.relative_to(resolved_root)
            except (OSError, ValueError):
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            encoded = _encode_claude_project_dir(resolved).lower()
            if encoded == target:
                return resolved
            if target.startswith(f'{encoded}-'):
                pending.append(resolved)
    return None


def _claude_workspace_consent_keys(
    workspaces: tuple[tuple[str, Path, str], ...],
) -> dict[str, tuple[str, dict[str, str]]]:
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
            source_paths = entry.get('source_paths')
            if not isinstance(source_paths, list) or not source_paths or not workspaces:
                continue
            resolved = []
            for source_path in source_paths:
                if not isinstance(source_path, str) or not source_path:
                    resolved = []
                    break
                owner = _workspace_for_claude_project(
                    Path(source_path).parent.name,
                    workspaces,
                )
                if owner is None:
                    resolved = []
                    break
                resolved.append(owner[0])
            if not resolved or len(set(resolved)) != 1:
                continue
            workspace_id = resolved[0]
        raw_segments = entry.get('source_segments')
        if not isinstance(raw_segments, dict):
            raise _consent.NativeConsentError(
                f'native source {consent_key!r} has no segment identity map'
            )
        candidates.setdefault(workspace_id, []).append((
            consent_key,
            str(entry.get('source_ref') or consent_key),
            {str(path): str(segment) for path, segment in raw_segments.items()},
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
