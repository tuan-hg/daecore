"""Native-memory source discovery, host scanning, and workspace mapping."""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from daecore import file_probe, file_read
from daecore.filesystem_walk import (
    TraversalIncompleteError,
    TraversalLimits,
    logical_path,
    walk_files,
)
from daecore.memory import consent as _consent
from daecore.memory.mirrored_documents import MAX_NATIVE_MEMORY_BYTES
from daecore.memory.native_import.contracts import (
    NativeMemoryFile,
    NativeMemorySource,
)
from daecore.memory.native_providers import (
    NATIVE_MEMORY_PROVIDERS,
    SOURCE_CLAUDE,
    SOURCE_CODEX,
    provider_for_consent_key,
    provider_for_kind,
    validate_provider_identity,
)
from daecore.paths import claude_config_home
from daecore.workspace.identity import root_key

_ALWAYS_SKIPPED_DIRS = frozenset({'.git', '__pycache__'})
_MAX_CLAUDE_SETTINGS_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class _StoreFiles:
    """What one native store holds; scanning, routing and reporting all ask here.

    ``memory`` names the memory a file holds, from its path inside the store, or
    returns None. ``known_files`` and ``known_dirs`` are the host's other
    contents. Anything else is unrecognized, which is the first sign that a
    host changed where it keeps memory.
    """

    memory: Callable[[tuple[str, ...]], str | None]
    known_files: frozenset[str] = frozenset()
    known_dirs: frozenset[str] = frozenset()

    @property
    def skipped_dirs(self) -> frozenset[str]:
        return _ALWAYS_SKIPPED_DIRS | self.known_dirs


@dataclass
class _DiscoveryBudget:
    files: int
    directories: int

    @classmethod
    def production(cls):
        limits = TraversalLimits.production()
        return cls(limits.files, limits.directories)

    def consume(self, path: Path, *, files: int = 0, directories: int = 0) -> None:
        self.files -= files
        self.directories -= directories
        if self.files < 0 or self.directories < 0:
            kind = 'file' if self.files < 0 else 'directory'
            raise OSError(f'native discovery {kind} budget exhausted: {path}')


def discover_native_memory_sources(
    home_dir: Path | None = None,
    *,
    project_root: Path | None = None,
    include_empty: bool = False,
    registry: object | None = None,
) -> list[NativeMemorySource]:
    """Discover native-memory directories for every catalogued provider."""
    root = home_dir or Path.home()
    sources: list[NativeMemorySource] = []
    budget = _DiscoveryBudget.production()
    for provider in NATIVE_MEMORY_PROVIDERS:
        sources.extend(_DISCOVERY[provider.kind][0](
            root,
            project_root=project_root,
            include_empty=include_empty,
            registry=registry,
            budget=budget,
        ))
    if include_empty:
        return sources
    return [source for source in sources if source.files]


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
            _route_path_key(source.path)
            for source in live_sources
        }
        live_segments = {source.segment_key for source in live_sources}
        for source_path in source_paths:
            if _route_path_key(source_path) in live_path_keys:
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


def _route_path_key(path: Path | str) -> str:
    return root_key(path)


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


def refresh_native_memory_source(
    source: NativeMemorySource,
    *,
    budget: _DiscoveryBudget | None = None,
) -> NativeMemorySource:
    """Read one source's current files immediately before import."""
    store = _store_files(source.kind, source.path)
    memory_dir = source.path
    root = _safe_resolve(memory_dir)
    if root is None:
        return replace(
            source, files=(), readable=False, scan_complete=False,
            withdrawal_safe=False, blocked_files=(), unrecognized=(),
        )
    items: list[NativeMemoryFile] = []
    readable = True
    complete = True
    withdrawal_safe = True
    blocked_files: list[Path] = []
    unrecognized: set[str] = set()
    seen_files: set[str] = set()
    budget = budget or _DiscoveryBudget.production()
    traversal = walk_files(memory_dir, recursive=True, skip_dirs=store.skipped_dirs, containment_root=root,
                           limits=TraversalLimits(files=max(1, budget.files), directories=max(1, budget.directories)))
    if traversal.report.error and traversal.report.error.startswith('Traversal'):
        # A truncated census must not look like deleted native memories or
        # authorize partial reconciliation. No source payload has been read.
        raise TraversalIncompleteError(traversal.report, source=memory_dir)
    budget.consume(memory_dir, files=traversal.report.files_seen, directories=traversal.report.directories_seen)
    complete = traversal.report.complete
    for issue in traversal.report.issues:
        if issue.affects_completeness or issue.reason.startswith('resolves outside'):
            complete = False
            blocked_files.append(memory_dir / issue.rel_path)
            if issue.rel_path in {'', '.'}:
                readable = False
                withdrawal_safe = False
    for item in traversal.files:
        path = item.path
        try:
            is_file = file_probe.path_is_file(path)
        except OSError:
            complete = False
            # The inaccessible entry may be a directory. Preserve any mirrored
            # rows below it without making unrelated deletions ambiguous.
            blocked_files.append(Path(os.path.abspath(path)))
            continue
        if not is_file:
            continue
        resolved = _safe_resolve(path)
        if resolved is None:
            complete = False
            blocked_files.append(Path(os.path.abspath(path)))
            continue
        if not _is_within(resolved, root):
            # An import-shaped symlink that escapes the source is not evidence
            # that a previously mirrored file at this lexical path was deleted.
            if is_importable_native_memory_file(source, path):
                complete = False
                blocked_files.append(Path(os.path.abspath(path)))
            continue
        resolved_key = root_key(resolved)
        if resolved_key in seen_files:
            continue
        seen_files.add(resolved_key)
        rel_parts = resolved.relative_to(root).parts
        if any(part in store.skipped_dirs for part in rel_parts[:-1]):
            continue
        label = store.memory(rel_parts)
        if label is None:
            if rel_parts[-1] not in store.known_files:
                # A folder counts once, however many files it holds.
                unrecognized.add(f'{rel_parts[0]}/' if len(rel_parts) > 1 else rel_parts[0])
            continue
        try:
            stat = resolved.stat()
        except OSError:
            complete = False
            blocked_files.append(resolved)
            continue
        if stat.st_size > MAX_NATIVE_MEMORY_BYTES:
            # Too large to read whole: its earlier mirrors stay as they are, and
            # the import names it as skipped without holding the source pending.
            blocked_files.append(resolved)
            continue
        items.append(NativeMemoryFile(
            path=resolved,
            basename=resolved.name,
            prefix=label,
        ))
    return replace(
        source,
        files=tuple(items),
        readable=readable,
        scan_complete=complete,
        withdrawal_safe=withdrawal_safe,
        blocked_files=tuple(blocked_files),
        unrecognized=tuple(sorted(unrecognized)),
    )


def refresh_consented_native_memory_sources() -> list[NativeMemorySource]:
    """Scan only the physical roots already named by durable consent."""
    return [
        refresh_native_memory_source(route)
        for route in consented_native_memory_routes()
    ]


def _discover_claude_sources(
    projects_root: Path,
    *,
    project_root: Path | None,
    include_empty: bool,
    registry: object | None = None,
    budget: _DiscoveryBudget | None = None,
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
    budget = budget or _DiscoveryBudget.production()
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


def is_importable_native_memory_file(source: NativeMemorySource, path: Path | str) -> bool:
    """Return true if ``path`` holds memory in this source's store."""
    relative = _parts_below(source.path, path)
    if relative is None:
        return False
    store = _store_files(source.kind, source.path)
    if any(part in store.skipped_dirs for part in relative[:-1]):
        return False
    return store.memory(relative) is not None


def _parts_below(root: Path, path: Path | str) -> tuple[str, ...] | None:
    """Path parts of ``path`` beneath ``root``, compared as text without touching the disk."""
    try:
        relative = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
    except ValueError:  # Windows: another drive.
        return None
    parts = Path(relative).parts
    if not parts or parts[0] in {os.curdir, os.pardir}:
        return None
    return parts


def _store_files(kind: str, root: Path) -> _StoreFiles:
    return _DISCOVERY[provider_for_kind(kind).kind][1](root)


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

    key = _route_path_key(path)
    for stored_path, segment in segments.items():
        if _route_path_key(stored_path) == key:
            return segment
    return default


def _supported_consent_key(consent_key: str) -> bool:
    try:
        provider_for_consent_key(consent_key)
    except ValueError:
        return False
    return True


def _safe_resolve(path: Path) -> Path | None:
    try:
        return logical_path(path.resolve(strict=True))
    except OSError:
        return None


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


class _Discoverer(Protocol):
    def __call__(
        self,
        root: Path,
        *,
        project_root: Path | None,
        include_empty: bool,
        registry: object | None,
        budget: _DiscoveryBudget,
    ) -> list[NativeMemorySource]: ...


# The store a provider keeps in one folder.
_StoreResolver = Callable[[Path], _StoreFiles]


def _discover_claude(
    root: Path,
    *,
    project_root: Path | None,
    include_empty: bool,
    registry: object | None = None,
    budget: _DiscoveryBudget | None = None,
) -> list[NativeMemorySource]:
    claude_home = claude_config_home(root)
    budget = budget or _DiscoveryBudget.production()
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
    settings_path = _safe_resolve(claude_home / 'settings.json')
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
    resolved = _safe_resolve(Path(folder))
    try:
        return resolved if resolved is not None and file_probe.path_is_dir(resolved) else None
    except OSError:
        return None


def _discover_codex(
    root: Path,
    *,
    project_root: Path | None,
    include_empty: bool,
    registry: object | None = None,
    budget: _DiscoveryBudget | None = None,
) -> list[NativeMemorySource]:
    del project_root, registry
    override = os.environ.get('CODEX_HOME')
    codex_home = Path(override).expanduser() if override else root / '.codex'
    # Codex versions its store by folder, so a new sibling is a new layout.
    folders = sorted(path.name for path in file_probe.path_glob(codex_home, 'memories*/'))
    sources = []
    for name in folders:
        if name not in _CODEX_STORES:
            continue
        source = refresh_native_memory_source(_codex_source(codex_home, name), budget=budget)
        if source.files or include_empty:
            sources.append(source)
    unknown = tuple(f'{name}/' for name in folders if name not in _CODEX_STORES)
    if not unknown:
        return sources
    if sources:
        first = sources[0]
        sources[0] = replace(first, unrecognized=tuple(sorted({*first.unrecognized, *unknown})))
        return sources
    # Codex keeps nothing Daecore can read, which is the case most worth naming.
    return [replace(_codex_source(codex_home, unknown[0].rstrip('/')), unrecognized=unknown)]


def _codex_source(codex_home: Path, name: str) -> NativeMemorySource:
    return NativeMemorySource(
        kind=SOURCE_CODEX,
        path=codex_home / name,
        files=(),
        workspace_id=None,
        consent_key=f'imported:{SOURCE_CODEX}',
        # The first store's records predate segments and keep their identity.
        segment_key='' if name == 'memories' else name,
    )


def _claude_memory(relative: tuple[str, ...]) -> str | None:
    """Claude names topic files freely, so every Markdown file but its index is memory."""
    name = relative[-1]
    if name == 'MEMORY.md' or not name.lower().endswith('.md'):
        return None
    prefix = name.partition('_')[0]
    return prefix if prefix in ('feedback', 'user', 'reference', 'project') else 'topic'


def _codex_memory(relative: tuple[str, ...]) -> str | None:
    """The first store's consolidated output: its summary and its handbook."""
    if relative in (('memory_summary.md',), ('MEMORY.md',)):
        return relative[0].removesuffix('.md')
    return None


def _codex_v2_memory(relative: tuple[str, ...]) -> str | None:
    """The second store has no handbook: its summary points into per-session recaps."""
    if relative == ('memory_summary.md',):
        return 'memory_summary'
    if len(relative) == 2 and relative[0] == 'rollout_summaries' and relative[1].endswith('.md'):
        return 'rollout_summary'
    return None


_CLAUDE_STORE = _StoreFiles(
    _claude_memory,
    known_files=frozenset({'.consolidate-lock', 'MEMORY.md'}),
)
_CODEX_STORES = {
    # ``raw_memories.md`` is only the input to consolidation, and Codex prunes it.
    'memories': _StoreFiles(
        _codex_memory,
        known_files=frozenset({'phase2_workspace_diff.md', 'raw_memories.md'}),
        known_dirs=frozenset({'.codex-baseline', 'extensions', 'rollout_summaries', 'skills'}),
    ),
    'memories_v2': _StoreFiles(
        _codex_v2_memory,
        known_files=frozenset({'phase2_workspace_diff.md'}),
        known_dirs=frozenset({'.codex-baseline', 'extensions', 'skills'}),
    ),
}
_NO_MEMORY_RULES = _StoreFiles(lambda _relative: None)


def _claude_store(_root: Path) -> _StoreFiles:
    return _CLAUDE_STORE


def _codex_store(root: Path) -> _StoreFiles:
    return _CODEX_STORES.get(root.name, _NO_MEMORY_RULES)


# Each catalog provider's discovery: where its storage is found and which of
# its files are memory. It registers exactly the providers the catalog lists.
_DISCOVERY: dict[str, tuple[_Discoverer, _StoreResolver]] = {
    SOURCE_CLAUDE: (_discover_claude, _claude_store),
    SOURCE_CODEX: (_discover_codex, _codex_store),
}
if set(_DISCOVERY) != {provider.kind for provider in NATIVE_MEMORY_PROVIDERS}:
    raise RuntimeError('native-memory discovery must register exactly the catalog providers')
