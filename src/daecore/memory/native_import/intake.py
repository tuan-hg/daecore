"""Native-memory source discovery: host scanning and workspace mapping.

Module of the :mod:`daecore.memory.native_import` package. The facade
re-exports every function defined here, and bodies resolve the patched
collaborator seams back through ``daecore.memory.native_import`` at call
time, so patches applied to the facade keep intercepting.
"""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from daecore.memory.native_import import (
        NativeMemoryFile,
        NativeMemorySource,
    )


def discover_native_memory_sources(
    home_dir: Path | None = None,
    *,
    project_root: Path | None = None,
    include_empty: bool = False,
) -> list[NativeMemorySource]:
    """Discover importable Claude Code and Codex native-memory directories."""
    root = home_dir or Path.home()
    sources: list[NativeMemorySource] = []
    sources.extend(_discover_claude_sources(
        root,
        project_root=project_root,
        include_empty=include_empty,
    ))
    codex = _discover_codex_source(root, include_empty=include_empty)
    if codex is not None:
        sources.append(codex)
    if include_empty:
        return sources
    return [source for source in sources if source.files]


def consented_native_memory_sources(
    home_dir: Path | None = None,
    *,
    project_root: Path | None = None,
) -> list[NativeMemorySource]:
    """Return enabled sources, retaining missing directories as unavailable."""
    import daecore.memory.native_import as _pkg

    discovered = discover_native_memory_sources(
        home_dir,
        project_root=project_root,
        include_empty=True,
    )
    by_key = {source.consent_key: source for source in discovered}
    state = _pkg.consent_state()
    allowed_keys = {f'imported:{_pkg.SOURCE_CODEX}'}
    if project_root is None:
        allowed_keys.update(
            key for key in state if key.startswith(f'imported:{_pkg.SOURCE_CLAUDE}:')
        )
    else:
        allowed_keys.add(
            f'imported:{_pkg.SOURCE_CLAUDE}:{_encode_claude_project_dir(project_root)}'
        )
    out: list[NativeMemorySource] = []
    for consent_key in sorted(allowed_keys):
        entry = state.get(consent_key)
        if not entry or entry.get('enabled') is not True:
            continue
        source = by_key.get(consent_key)
        if source is not None:
            # Registry attribution is best-effort. A transient read failure (or
            # an temporarily absent registration) must not turn a successfully
            # resolved, consented source into unattributed data on the next
            # automatic sync. Keep the last durable provenance until a newer
            # non-null resolution supersedes it.
            prior_workspace = entry.get('workspace_id')
            if source.workspace_id is None and prior_workspace:
                source = replace(
                    source,
                    workspace_id=str(prior_workspace),
                )
            out.append(source)
            continue
        source_path = entry.get('source_path')
        kind = str(entry.get('kind') or '')
        if not source_path or kind not in {_pkg.SOURCE_CLAUDE, _pkg.SOURCE_CODEX}:
            continue
        out.append(_pkg.NativeMemorySource(
            kind=kind,
            path=Path(str(source_path)),
            files=(),
            consent_key=consent_key,
            workspace_id=(
                str(entry['workspace_id']) if entry.get('workspace_id') else None
            ),
            readable=False,
        ))
    return out


def consented_native_memory_routes() -> list[NativeMemorySource]:
    """Return enabled source roots from consent without source discovery.

    File-event routing needs only the consent unit's kind and root path. Full
    discovery recursively scans every native source and consults the workspace
    registry, so doing it for each filesystem notification is needlessly
    expensive. These intentionally file-empty descriptors must be refreshed
    immediately before import.
    """
    import daecore.memory.native_import as _pkg

    routes: list[NativeMemorySource] = []
    for consent_key, entry in sorted(_pkg.consent_state().items()):
        if entry.get('enabled') is not True:
            continue
        kind = str(entry.get('kind') or '')
        source_path = entry.get('source_path')
        if kind not in {_pkg.SOURCE_CLAUDE, _pkg.SOURCE_CODEX} or not source_path:
            continue
        path = Path(str(source_path)).expanduser()
        try:
            readable = path.is_dir()
        except OSError:
            readable = False
        routes.append(_pkg.NativeMemorySource(
            kind=kind,
            path=path,
            files=(),
            consent_key=consent_key,
            workspace_id=(
                str(entry['workspace_id']) if entry.get('workspace_id') else None
            ),
            readable=readable,
        ))
    return routes


def refresh_native_memory_source(
    source: NativeMemorySource,
) -> NativeMemorySource:
    """Refresh one consent route's current files immediately before import."""
    import daecore.memory.native_import as _pkg

    files, readable = _pkg._scan_importable_files(source.path, source.kind)
    return replace(source, files=tuple(files), readable=readable)


def _discover_claude_sources(
    root: Path,
    *,
    project_root: Path | None,
    include_empty: bool,
) -> list[NativeMemorySource]:
    import daecore.memory.native_import as _pkg
    projects_root = root / '.claude' / 'projects'
    if not projects_root.is_dir():
        return []
    expected_project_dir = (
        _encode_claude_project_dir(project_root) if project_root is not None else None
    )
    # Only needed for the global sweep; skip the registry read when one root
    # was named, since that root resolves directly below.
    registered_workspaces = (
        () if project_root is not None else _claude_project_workspaces()
    )
    sources: list[NativeMemorySource] = []
    for project_dir in sorted(p for p in projects_root.iterdir() if p.is_dir()):
        if (
            expected_project_dir is not None
            and project_dir.name.lower() != expected_project_dir.lower()
        ):
            continue
        memory_dir = project_dir / 'memory'
        if not memory_dir.is_dir():
            continue
        files, readable = _pkg._scan_importable_files(memory_dir, _pkg.SOURCE_CLAUDE)
        if files or include_empty:
            encoded_project = project_dir.name
            sources.append(_pkg.NativeMemorySource(
                kind=_pkg.SOURCE_CLAUDE,
                path=memory_dir,
                files=tuple(files),
                workspace_id=(
                    _workspace_id_for_root(project_root)
                    if project_root is not None
                    else _workspace_id_for_claude_project(
                        encoded_project,
                        registered_workspaces,
                    )
                ),
                consent_key=f'imported:{_pkg.SOURCE_CLAUDE}:{encoded_project}',
                readable=readable,
            ))
    return sources


def _discover_codex_source(root: Path, *, include_empty: bool) -> NativeMemorySource | None:
    import daecore.memory.native_import as _pkg
    override = os.environ.get('CODEX_HOME')
    codex_home = Path(override).expanduser() if override else root / '.codex'
    memory_dir = codex_home / 'memories'
    if not memory_dir.is_dir():
        return None
    files, readable = _pkg._scan_importable_files(memory_dir, _pkg.SOURCE_CODEX)
    if not files and not include_empty:
        return None
    return _pkg.NativeMemorySource(
        kind=_pkg.SOURCE_CODEX,
        path=memory_dir,
        files=tuple(files),
        workspace_id=None,
        consent_key=f'imported:{_pkg.SOURCE_CODEX}',
        readable=readable,
    )


def is_importable_native_memory_file(kind: str, path: Path | str) -> bool:
    """Return true if ``path`` is a known native-memory file for ``kind``."""
    import daecore.memory.native_import as _pkg
    candidate = Path(path)
    if candidate.name == 'MEMORY.md':
        return False
    if candidate.suffix.lower() not in _pkg._TEXT_SUFFIXES:
        return False
    return _map_native_file(kind, candidate.name) is not None


def _scan_importable_files(
    memory_dir: Path,
    kind: str,
) -> tuple[list[NativeMemoryFile], bool]:
    import daecore.memory.native_import as _pkg
    root = _safe_resolve(memory_dir)
    if root is None:
        return [], False
    items: list[NativeMemoryFile] = []
    readable = True
    try:
        paths = sorted(memory_dir.rglob('*'))
    except OSError:
        return [], False
    for path in paths:
        try:
            is_file = path.is_file()
        except OSError:
            readable = False
            continue
        if not is_file:
            continue
        resolved = _safe_resolve(path)
        if resolved is None:
            readable = False
            continue
        if not _is_within(resolved, root):
            continue
        rel_parts = resolved.relative_to(root).parts
        if any(part in _pkg._SKIP_DIR_NAMES for part in rel_parts[:-1]):
            continue
        if not is_importable_native_memory_file(kind, resolved):
            continue
        mapped = _map_native_file(kind, resolved.name)
        assert mapped is not None
        try:
            stat = resolved.stat()
        except OSError:
            readable = False
            continue
        if stat.st_size > _pkg.MAX_NATIVE_MEMORY_BYTES:
            continue
        items.append(_pkg.NativeMemoryFile(
            path=resolved,
            basename=resolved.name,
            prefix=mapped[0],
            memory_type=mapped[1],
        ))
    return items, readable


def _map_native_file(kind: str, filename: str) -> tuple[str, str] | None:
    import daecore.memory.native_import as _pkg
    if kind == _pkg.SOURCE_CLAUDE:
        for prefix in ('feedback', 'user', 'reference', 'project'):
            if filename.startswith(f'{prefix}_') and filename.endswith('.md'):
                return prefix, 'constraint' if prefix != 'project' else 'observation'
        return None
    if kind == _pkg.SOURCE_CODEX:
        if filename == 'memory_summary.md':
            return 'memory_summary', 'constraint'
        if filename == 'raw_memories.md':
            return 'raw_memories', 'observation'
    return None


def _encode_claude_project_dir(project_root: Path) -> str:
    text = str(Path(project_root).expanduser().resolve())
    return ''.join('-' if char in {':', '\\', '/', ' '} else char for char in text)


def _claude_project_workspaces() -> tuple[tuple[str, Path, str], ...]:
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
    try:
        from daecore.workspace.registry import load_registry

        entries = [
            (
                _encode_claude_project_dir(Path(entry.root_path)).lower(),
                Path(entry.root_path).expanduser().resolve(),
                entry.workspace_id,
            )
            for entry in load_registry().workspaces
            if entry.root_path
        ]
        return tuple(sorted(entries, key=lambda item: len(item[0]), reverse=True))
    except Exception:  # noqa: BLE001 — attribution is best-effort provenance
        return ()


def _workspace_id_for_claude_project(
    encoded_project: str,
    workspaces: tuple[tuple[str, Path, str], ...],
) -> str | None:
    """Resolve one encoded Claude project without inventing containment."""
    target = encoded_project.lower()
    for encoded_root, root, workspace_id in workspaces:
        if target == encoded_root:
            return workspace_id
        if (
            target.startswith(f'{encoded_root}-')
            and _encoded_descendant_exists(root, target)
        ):
            return workspace_id
    return None


def _encoded_descendant_exists(root: Path, target: str) -> bool:
    """Return whether a real descendant of ``root`` has ``target`` encoding.

    Only branches whose encoded path is a prefix of the target are visited, so
    this does not turn native-memory discovery into a recursive workspace scan.
    """
    try:
        resolved_root = root.resolve()
    except OSError:
        return False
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
                if not child.is_dir():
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
                return True
            if target.startswith(f'{encoded}-'):
                pending.append(resolved)
    return False


def _workspace_id_for_root(project_root: Path | None) -> str | None:
    """The registered workspace containing ``project_root``, or None.

    Attribution never invents identity: an unknown or unregistered root
    imports unattributed rather than under a synthesized label.
    """
    if project_root is None:
        return None
    try:
        from daecore.workspace.registry import load_registry

        entry = load_registry().workspace_for_path(
            str(Path(project_root).expanduser().resolve())
        )
        return entry.workspace_id if entry is not None else None
    except Exception:  # noqa: BLE001 — attribution is best-effort provenance
        return None


def _safe_resolve(path: Path) -> Path | None:
    try:
        return path.resolve(strict=True)
    except OSError:
        return None


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False
