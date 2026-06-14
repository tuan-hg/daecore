"""`daecore absorb [path]` — register a workspace into the global index.

Absorb is the cross-repo ingestion verb: point it at any workspace (an
explicit path, or the current directory) and daecore derives a stable
`workspace_id` for it, resolves its sources (the repo's `daecore.toml` if
present, else autodetect), shows a confirm panel, and on confirm registers
the workspace in `~/.daecore/config.toml` and rebuilds the shared
`~/.daecore/index.db` tagged by `workspace_id`. Recall then spans every
absorbed workspace (merged) until per-workspace scoping lands.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from daecore.paths import home

_NOISE_DIRS = {'.git', 'node_modules', '.daecore', '__pycache__', '.venv', 'venv'}


def _count_docs(root: Path) -> int:
    """Cheap count of markdown docs under `root` (for the confirm panel)."""
    count = 0
    try:
        for p in root.rglob('*.md'):
            if _NOISE_DIRS & set(p.relative_to(root).parts):
                continue
            count += 1
    except OSError:
        pass
    return count


def cmd_absorb(args) -> int:
    """Register a workspace and (re)build the shared global index."""
    from daecore import term
    from daecore.workspace.identity import identify_workspace
    from daecore.workspace.registry import (
        WorkspaceEntry,
        load_registry,
        register_workspace,
    )

    raw_path = getattr(args, 'path', None)
    root = Path(raw_path).resolve() if raw_path else Path.cwd().resolve()
    if not root.is_dir():
        print(f"ERROR: {root} is not a directory", file=sys.stderr)
        return 1

    ident = identify_workspace(root)

    existing = load_registry()
    is_update = bool(existing and existing.get(ident.workspace_id))
    target_index = home() / 'index.db'

    term.header(
        'daecore absorb', 'update' if is_update else None, stream=sys.stderr,
    )

    # Resolving sources walks the repo tree (autodetect) or parses+validates the
    # repo's daecore.toml, and counts its docs — perceptible, captured, blocking
    # work that emits no output of its own, so it gets a live spinner. The result
    # line carries the resolved counts the context panel then displays.
    toml_path = root / 'daecore.toml'
    with term.task('resolving sources', stream=sys.stderr) as t:
        if toml_path.exists():
            sources_origin = 'toml'
            from daecore.config import load_config
            try:
                cfg = load_config(toml_path, repo_root=root)
                n_sources = len(cfg.sources)
            except Exception as e:  # noqa: BLE001
                t.stop('fail', detail=f'{toml_path.name} invalid')
                print(
                    f"ERROR: {toml_path} is present but invalid: {e}",
                    file=sys.stderr,
                )
                return 1
        else:
            sources_origin = 'autodetect'
            from daecore.auto_init import run_auto_init
            try:
                result = run_auto_init(root, no_prompt=True)
                n_sources = len(result.sources)
            except Exception as e:  # noqa: BLE001
                t.stop('fail', detail='autodetect failed')
                print(f"ERROR: autodetect failed for {root}: {e}", file=sys.stderr)
                return 1
        n_docs = _count_docs(root)
        t.stop(detail=f'{n_sources} source(s) ({sources_origin}) · {n_docs} docs')

    identified_by = ident.derivation
    if ident.git_remote:
        identified_by += f' ({ident.git_remote})'

    term.panel(
        'context',
        [
            ('workspace', ident.display_name),
            ('workspace_id', ident.workspace_id),
            ('root', str(root)),
            ('identified by', identified_by),
            ('sources', f'{n_sources} ({sources_origin})'),
            ('docs', str(n_docs)),
            ('target index', str(target_index)),
        ],
        stream=sys.stderr,
    )

    assume_yes = bool(getattr(args, 'yes', False))
    verb = 'Re-absorb' if is_update else 'Absorb'
    try:
        ok = term.confirm(
            f"{verb} '{ident.display_name}' into your daecore?",
            default=False,
            assume_yes=assume_yes,
        )
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if not ok:
        print("Aborted.")
        return 1

    entry = WorkspaceEntry(
        workspace_id=ident.workspace_id,
        display_name=ident.display_name,
        root_path=str(root),
        git_remote=ident.git_remote,
        sources_origin=sources_origin,
        added_at=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    )
    registry = register_workspace(entry)
    term.step(
        'ok',
        'registered workspace',
        detail=f'{ident.workspace_id} ({ident.display_name})',
        stream=sys.stderr,
    )

    # Rebuild the shared global index from the now-updated registry. Reloading
    # the config picks up global mode (the registry now exists) so index_path
    # resolves to ~/.daecore/index.db and registry_signature is set.
    from daecore.config import load_config as _load
    from daecore.retrieval.indexer import build_global_index
    global_config = _load(repo_root=root)
    if not global_config.is_global:
        print(
            "ERROR: global index mode did not activate after registration",
            file=sys.stderr,
        )
        return 1
    term.step(
        'info',
        'rebuilding the global index',
        detail='across all registered workspaces',
        stream=sys.stderr,
    )
    stats = build_global_index(global_config, registry)
    term.step(
        'ok',
        'global index rebuilt',
        detail=f"{stats['chunk_count']} chunks across "
               f"{stats['workspaces']} workspace(s) -> {target_index}",
        stream=sys.stderr,
    )
    return 0


__all__ = ['cmd_absorb']
