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
from datetime import UTC, datetime
from pathlib import Path

from daecore.cli import exit_codes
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
        print(
            f"ERROR: {root} is not a directory. Check the path, then re-run "
            f"`daecore absorb <path>` against an existing workspace directory.",
            file=sys.stderr,
        )
        return exit_codes.FAILED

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
    # `indexable` is the deliberate emptiness signal: a `daecore.toml` with zero
    # `[[sources]]` resolving to no files, or a convention-discovery run that
    # ADMITTED zero docs (a repo of only junk / no knowledge files). Emptiness
    # keys on the ADMITTED count, not the raw walker-candidate count -- a repo
    # whose only markdown is a telemetry dump has nothing worth registering.
    indexable = False
    with term.task('resolving sources', stream=sys.stderr) as t:
        if toml_path.exists():
            sources_origin = 'toml'
            from daecore.config import load_config
            from daecore.retrieval.indexer import _collect_source_files
            try:
                cfg = load_config(toml_path, repo_root=root)
                n_sources = len(cfg.sources)
                # Indexability keys on RESOLVED files, not declared source count:
                # a `[[sources]]` over an existing-but-empty dir resolves to zero
                # files and would otherwise register a dead workspace that builds
                # a 0-chunk index (the EmptyRebuildError guard never fires on a
                # fresh N=1 absorb). Expanding the sources here -- the same
                # `expand_paths` the build uses -- rejects that at the gate.
                n_resolved = len(_collect_source_files(cfg))
            except Exception as e:  # noqa: BLE001
                t.stop('fail', detail=f'{toml_path.name} invalid')
                print(
                    f"ERROR: {toml_path} is present but invalid: {e}",
                    file=sys.stderr,
                )
                return exit_codes.FAILED
            indexable = n_sources > 0 and n_resolved > 0
        else:
            sources_origin = 'autodetect'
            # Convention discovery via the admission cascade (Stage-1 only here
            # -- a cheap admit/reject count for the indexability gate; the build
            # itself re-runs the cascade with the embedder). No daecore.toml is
            # emitted: the registry records the workspace, admission governs the
            # convention path on every refresh.
            from daecore.admission import build_config_data, classify_workspace
            try:
                report = classify_workspace(root, embed_fn=None)
                data = build_config_data(report)
                n_sources = len(data['sources'])
                indexable = len(report.admitted) > 0
            except Exception as e:  # noqa: BLE001
                t.stop('fail', detail='autodetect failed')
                print(f"ERROR: autodetect failed for {root}: {e}", file=sys.stderr)
                return exit_codes.FAILED
        n_docs = _count_docs(root)
        if not indexable:
            t.stop('fail', detail='nothing to index')
            if toml_path.exists():
                why = (
                    'no [[sources]] in daecore.toml' if n_sources == 0
                    else 'the configured [[sources]] resolve to no files '
                         '(check path / glob / recursive)'
                )
            else:
                why = 'no indexable docs found'
            print(
                f"ERROR: {root} has nothing to index ({why}).\n"
                "  Check the path or add a docs/ folder with markdown files, "
                "then re-run `daecore absorb`.\n"
                "  Nothing was registered.",
                file=sys.stderr,
            )
            return exit_codes.FAILED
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

    if ident.derivation == 'path':
        # No git remote and no first commit: identity falls back to the absolute
        # path. Absorb still proceeds (it IS the deliberate intake verb), but the
        # id is not portable — it changes if the directory moves, so a moved repo
        # re-absorbs as a fresh workspace rather than updating in place.
        term.step(
            'skip',
            'WARNING: workspace id is path-derived (not portable)',
            detail='no git remote or commit history; the id changes if the '
                   'directory moves. Init a git repo for a stable id.',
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
        return exit_codes.FAILED
    if not ok:
        print("Aborted.")
        return exit_codes.FAILED

    entry = WorkspaceEntry(
        workspace_id=ident.workspace_id,
        display_name=ident.display_name,
        root_path=str(root),
        git_remote=ident.git_remote,
        sources_origin=sources_origin,
        added_at=datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ'),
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
    from daecore.retrieval.indexer import build_workspace_index
    global_config = _load(repo_root=root)
    term.step(
        'info',
        'indexing workspace',
        detail=entry.display_name,
        stream=sys.stderr,
    )
    try:
        stats = build_workspace_index(global_config, registry, ident.workspace_id)
    except Exception as e:  # noqa: BLE001 — registry intent persists; index is retryable
        # The workspace is registered (the operator's deliberate intake intent),
        # but the index build failed — typically transient (embedder OOM, model
        # download stall, Ctrl-C) on a valid root. The registry is the
        # durable record of intent and indexing is retryable, so DON'T roll back
        # the entry; a plain `daecore refresh` rebuilds it. Surface the failure
        # honestly so the earlier "registered workspace" step doesn't read as a
        # full success followed by an unhandled traceback.
        term.step(
            'fail', 'indexing failed',
            detail=f'{type(e).__name__}: {e}', stream=sys.stderr,
        )
        print(
            f"ERROR: workspace '{entry.display_name}' was registered, but building "
            f"its index failed. Re-run `daecore refresh` to retry — nothing was "
            f"rolled back.",
            file=sys.stderr,
        )
        return exit_codes.FAILED
    n_ws = stats.get('workspaces', 1)
    if stats.get('scoped'):
        detail = (
            f"{stats['chunk_count']} chunks in workspace "
            f"'{entry.display_name}' -> {target_index}"
        )
    else:
        detail = (
            f"{stats['chunk_count']} chunks across {n_ws} workspace(s) -> {target_index}"
        )
    term.step('ok', 'index updated', detail=detail, stream=sys.stderr)
    return exit_codes.OK


__all__ = ['cmd_absorb']
