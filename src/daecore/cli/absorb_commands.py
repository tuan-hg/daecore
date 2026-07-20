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

import hashlib
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore.cli import exit_codes

_NOISE_DIRS = {'.git', 'node_modules', '.daecore', '__pycache__', '.venv', 'venv'}


@dataclass(frozen=True)
class AbsorbPlan:
    """Immutable workspace-registration and indexing action plan."""

    entry: Any
    target_index: Path
    is_update: bool
    source_count: int
    document_count: int
    workspace_config: Any
    resolved_files: tuple[Path, ...]
    source_preimages: tuple[tuple[Path, str], ...]
    config_path: Path
    config_exists: bool
    config_hash: str | None
    registry: Any


def _close_config_snapshot(config: Any) -> None:
    """Release an authoritative discovery snapshot when intake stops early."""
    snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
    if snapshot_store is not None:
        snapshot_store.close()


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


def _validate_absorb_plan(plan: AbsorbPlan) -> str | None:
    """Revalidate the identity, registry, config, and exact source file set."""
    from daecore.retrieval.indexer import _collect_source_files
    from daecore.workspace.identity import identify_workspace
    from daecore.workspace.registry import load_registry

    current_identity = identify_workspace(Path(plan.entry.root_path))
    if current_identity.workspace_id != plan.entry.workspace_id:
        return 'workspace identity changed after absorb plan resolution'
    try:
        payload = plan.config_path.read_bytes()
    except FileNotFoundError:
        payload = None
    except OSError as exc:
        return f'could not validate workspace config: {exc}'
    if (payload is not None) != plan.config_exists:
        return 'daecore.toml existence changed after absorb plan resolution'
    actual_hash = hashlib.sha256(payload).hexdigest() if payload is not None else None
    if actual_hash != plan.config_hash:
        return 'daecore.toml content changed after absorb plan resolution'
    try:
        current_files = tuple(sorted(_collect_source_files(plan.workspace_config)))
    except Exception as exc:  # noqa: BLE001 - source preflight fails closed
        return f'could not revalidate resolved source files: {exc}'
    if current_files != plan.resolved_files:
        return 'resolved source file set changed after absorb plan resolution'
    for path, expected_hash in plan.source_preimages:
        try:
            actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            return f'could not revalidate source file {path}: {exc}'
        if actual_hash != expected_hash:
            return f'source file content changed after absorb plan resolution: {path}'
    try:
        if load_registry() != plan.registry:
            return 'workspace registry changed after absorb plan resolution'
    except (OSError, ValueError) as exc:
        return f'could not revalidate workspace registry: {exc}'
    return None


def cmd_absorb(args) -> int:
    """Render the connected lifecycle register around workspace intake."""
    from daecore import term

    with term.lifecycle('daecore absorb', stream=sys.stderr) as flow:
        rc = _cmd_absorb(args, flow=flow)
        if not flow.finished:
            flow.finish(
                'complete' if rc == exit_codes.OK else 'failed',
                detail='workspace intake did not reach verified readiness',
            )
        return rc


def _cmd_absorb(args, *, flow) -> int:
    """Register a workspace and (re)build the shared global index."""
    from daecore import term
    from daecore.workspace.identity import identify_workspace
    from daecore.workspace.registry import (
        WorkspaceEntry,
        load_registry,
        register_workspace,
        write_active_workspace,
    )

    raw_path = getattr(args, 'path', None)
    root = Path(raw_path).resolve() if raw_path else Path.cwd().resolve()
    if not root.is_dir():
        flow.stage('preflight', 'Workspace path', detail='not a directory')
        term.step(
            'fail', f'{root} is not a directory',
            detail='choose an existing workspace directory',
            stream=sys.stderr,
        )
        term.fix_hint('daecore absorb <path>', stream=sys.stderr)
        return exit_codes.FAILED

    ident = identify_workspace(root)

    existing = load_registry()
    is_update = bool(existing and existing.get(ident.workspace_id))
    flow.stage('preflight', 'Workspace path', detail=str(root))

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
    try:
        toml_payload = toml_path.read_bytes()
    except FileNotFoundError:
        toml_payload = None
    except OSError as exc:
        term.step(
            'fail', 'workspace configuration is unreadable',
            detail=f'{toml_path}: {exc}', stream=sys.stderr,
        )
        return exit_codes.FAILED
    config_exists = toml_payload is not None
    config_hash = (
        hashlib.sha256(toml_payload).hexdigest()
        if toml_payload is not None
        else None
    )
    cfg = None
    with term.task('resolving sources', stream=sys.stderr) as t:
        if config_exists:
            sources_origin = 'toml'
            from daecore.config import load_config
            from daecore.retrieval import indexer as _indexer
            from daecore.retrieval.indexer import _collect_source_files
            from daecore.retrieval.workspace_resolution import _merge_discovery_lane
            try:
                with term.suspend_live_output(stream=sys.stderr):
                    cfg = load_config(toml_path, repo_root=root)
                    cfg = _merge_discovery_lane(
                        cfg,
                        embedder_model=cfg.embedder_model,
                        embed_for_admission=True,
                        scope_label=root.name,
                        skip_discovery_lane=False,
                    )
                if cfg.discovery.cascade and cfg.discovery_inventory is None:
                    raise ValueError('discovery admission snapshot is unavailable')
                cfg = _indexer._freeze_build_source_plan(cfg)
                n_sources = len(cfg.sources)
                # Indexability keys on RESOLVED files, not declared source count:
                # a `[[sources]]` over an existing-but-empty dir resolves to zero
                # files and would otherwise register a dead workspace that builds
                # a 0-chunk index (the EmptyRebuildError guard never fires on a
                # fresh N=1 absorb). Expanding the sources here -- the same
                # `expand_paths` the build uses -- rejects that at the gate.
                resolved_files = tuple(sorted(_collect_source_files(cfg)))
                n_resolved = len(resolved_files)
                if hashlib.sha256(toml_path.read_bytes()).hexdigest() != config_hash:
                    raise ValueError('daecore.toml changed while resolving sources')
            except Exception as e:  # noqa: BLE001
                _close_config_snapshot(cfg)
                t.stop('fail', detail=f'{toml_path.name} invalid')
                term.step(
                    'fail', 'workspace configuration is invalid',
                    detail=f'{toml_path}: {e}', stream=sys.stderr,
                )
                term.fix_hint(f'daecore absorb "{root}"', stream=sys.stderr)
                return exit_codes.FAILED
            indexable = n_sources > 0 and n_resolved > 0
        else:
            sources_origin = 'autodetect'
            # Resolve the same embed-gated convention plan the build will use.
            # Its disk-backed source snapshot remains attached through approval
            # and is consumed by the scoped build without a second resolve.
            import dataclasses

            from daecore import storage
            from daecore.admission import build_config_data, classify_workspace
            from daecore.config.loader import _build_config
            from daecore.retrieval import indexer as _indexer
            from daecore.retrieval.indexer import _collect_source_files
            model_holder: list = []

            def _embed_fn(texts: list[str]):
                if not model_holder:
                    model_holder.append(_indexer.make_embedder(
                        providers=_indexer._embedder_providers(),
                        model_id=storage.EMBED_MODEL,
                    ))
                return list(model_holder[0].embed(
                    texts,
                    batch_size=_indexer.EMBED_BATCH_SIZE,
                    parallel=None,
                ))

            try:
                with term.suspend_live_output(stream=sys.stderr):
                    report = classify_workspace(
                        root,
                        embed_fn=_embed_fn,
                        embedder_fingerprint=storage.EMBED_MODEL,
                        capture_content_snapshot=True,
                    )
                indexable = bool(report.admitted)
                if indexable:
                    cfg = dataclasses.replace(
                        _build_config(build_config_data(report), None, root),
                        discovery_inventory=report.discovery_inventory,
                        discovery_snapshot_required=True,
                        discovery_content_snapshot_store=report.content_snapshot_store,
                    )
                    cfg = _indexer._freeze_build_source_plan(cfg)
                    resolved_files = tuple(sorted(_collect_source_files(cfg)))
                    n_sources = len(cfg.sources)
                    indexable = n_sources > 0 and bool(resolved_files)
                else:
                    report.content_snapshot_store.close()
                    resolved_files = ()
                    n_sources = 0
            except Exception as e:  # noqa: BLE001
                _close_config_snapshot(cfg)
                t.stop('fail', detail='autodetect failed')
                term.step(
                    'fail', 'workspace autodetect failed',
                    detail=f'{root}: {e}', stream=sys.stderr,
                )
                term.fix_hint(f'daecore absorb "{root}"', stream=sys.stderr)
                return exit_codes.FAILED
        n_docs = len(resolved_files)
        if not indexable:
            _close_config_snapshot(cfg)
            t.stop('fail', detail='nothing to index')
            if config_exists:
                why = (
                    'no [[sources]] in daecore.toml' if n_sources == 0
                    else 'the configured [[sources]] resolve to no files '
                         '(check path / glob / recursive)'
                )
            else:
                why = 'no indexable docs found'
            term.step(
                'fail', 'workspace has nothing to index',
                detail=f'{root}: {why}; nothing was registered',
                stream=sys.stderr,
            )
            term.fix_hint('daecore absorb <path>', stream=sys.stderr)
            return exit_codes.FAILED
        try:
            source_preimages = tuple(
                (path, hashlib.sha256(path.read_bytes()).hexdigest())
                for path in resolved_files
            )
        except OSError as e:
            _close_config_snapshot(cfg)
            t.stop('fail', detail='source snapshot failed')
            term.step(
                'fail', 'workspace source is unreadable',
                detail=f'{type(e).__name__}: {e}', stream=sys.stderr,
            )
            return exit_codes.FAILED
        t.stop(detail=f'{n_sources} source(s) ({sources_origin}) · {n_docs} docs')

    target_index = Path(cfg.index_path)

    identified_by = ident.derivation
    if ident.git_remote:
        identified_by += f' ({ident.git_remote})'

    plan = AbsorbPlan(
        entry=WorkspaceEntry(
            workspace_id=ident.workspace_id,
            display_name=ident.display_name,
            root_path=str(root),
            git_remote=ident.git_remote,
            sources_origin=sources_origin,
            added_at=datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ'),
        ),
        target_index=target_index,
        is_update=is_update,
        source_count=n_sources,
        document_count=n_docs,
        workspace_config=cfg,
        resolved_files=resolved_files,
        source_preimages=source_preimages,
        config_path=toml_path,
        config_exists=config_exists,
        config_hash=config_hash,
        registry=existing,
    )
    flow.stage(
        'resolved',
        'Resolved workspace intake',
        detail=f'{plan.source_count} sources; {plan.document_count} docs; '
               f'{"update" if plan.is_update else "new registration"}',
    )

    term.panel(
        'context',
        [
            ('workspace', ident.display_name),
            ('workspace_id', ident.workspace_id),
            ('root', str(root)),
            ('identified by', identified_by),
            ('sources', f'{plan.source_count} ({sources_origin})'),
            ('docs', str(plan.document_count)),
            ('target index', str(plan.target_index)),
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

    from daecore.cli.approval import approve_binary

    verb = 'Re-absorb' if plan.is_update else 'Absorb'
    flow.stage(
        'approval',
        'Approval',
        detail='--yes' if bool(getattr(args, 'yes', False)) else 'interactive confirmation',
    )
    decision = approve_binary(
        prompt=f"{verb} '{plan.entry.display_name}' into your daecore?",
        assume_yes=bool(getattr(args, 'yes', False)),
        dry_run=False,
        stream=sys.stderr,
    )
    if not decision.approved:
        _close_config_snapshot(plan.workspace_config)
        term.step(
            'skip', 'workspace intake not approved',
            detail=decision.detail or None, stream=sys.stderr,
        )
        if decision.status.value == 'refused':
            term.fix_hint('daecore absorb <path> --yes', stream=sys.stderr)
        flow.finish(
            'failed' if decision.status.value == 'refused' else 'interrupted',
            detail='workspace intake was not approved',
        )
        return exit_codes.FAILED
    flow.approval_granted(
        detail=(
            '--yes approval recorded'
            if bool(getattr(args, 'yes', False))
            else 'interactive approval granted'
        ),
    )

    stale = _validate_absorb_plan(plan)
    if stale:
        _close_config_snapshot(plan.workspace_config)
        term.step(
            'fail',
            'approved absorb plan is stale',
            detail=f'{stale}; nothing was registered or indexed',
            stream=sys.stderr,
        )
        flow.finish(
            'failed',
            detail='approved workspace intake no longer matches disk; nothing changed',
        )
        return exit_codes.FAILED

    entry = plan.entry
    flow.stage('apply', 'Register workspace', detail=entry.display_name)
    try:
        registry = register_workspace(entry, expected_registry=plan.registry)
    except (OSError, ValueError) as exc:
        _close_config_snapshot(plan.workspace_config)
        term.step(
            'fail', 'workspace registration failed', detail=str(exc), stream=sys.stderr,
        )
        flow.finish('failed', detail='workspace registry changed or could not be written')
        return exit_codes.FAILED
    term.step(
        'ok',
        'registered workspace',
        detail=f'{ident.workspace_id} ({ident.display_name})',
        stream=sys.stderr,
    )

    if not plan.registry.workspaces:
        # `plan.registry` is the registry snapshot from BEFORE this absorb
        # (revalidated unchanged by `_validate_absorb_plan` and by
        # `register_workspace`'s `expected_registry` fence), so an empty one
        # here means this is unambiguously the first workspace ever absorbed
        # -- there is no operator `daecore use` choice to clobber. Corpus
        # recall defaults to the active workspace and returns an empty
        # corpus when none resolves, so without this the fresh-install path
        # (absorb, then launch an agent host from outside the repo root)
        # would land in that unresolved state on its very first recall.
        try:
            write_active_workspace(entry.workspace_id)
            term.step(
                'ok',
                'active workspace set',
                detail=f'{ident.workspace_id} (first registered workspace)',
                stream=sys.stderr,
            )
        except OSError as exc:
            term.step(
                'warn',
                'could not set active workspace',
                detail=f'{exc}; run `daecore use {ident.workspace_id}` to set it',
                stream=sys.stderr,
            )

    from daecore.inference.residency import ResidencyEscalationRequired
    from daecore.retrieval.indexer import build_workspace_index
    flow.stage('verify', 'Build and verify index', detail=entry.display_name)
    term.step(
        'info',
        'indexing workspace',
        detail=entry.display_name,
        stream=sys.stderr,
    )
    try:
        # The indexer still owns legacy direct stderr diagnostics. Clear the
        # active lifecycle row around that foreign output so progress can
        # never concatenate onto the rail's live verification stage.
        with term.suspend_live_output(stream=sys.stderr):
            stats = build_workspace_index(
                plan.workspace_config,
                registry,
                ident.workspace_id,
                workspace_config_override=plan.workspace_config,
                expected_source_preimages=plan.source_preimages,
            )
    except ResidencyEscalationRequired as exc:
        # This hardware cannot host a live full index build, so the build core
        # escalated to the exclusive offline maintenance path BEFORE loading any
        # model. Absorb has already registered the workspace (its durable intake
        # intent); only the index build was withheld. `daecore refresh`
        # re-resolves residency and runs the build under maintenance
        # automatically. Mirrors the refresh live-escalation refusal register;
        # str(exc) is the decision's neutral one-sentence reason (no raw
        # hardware telemetry, no private paths), safe to show verbatim.
        _close_config_snapshot(plan.workspace_config)
        term.step(
            'fail', 'index build requires exclusive maintenance',
            detail=str(exc), stream=sys.stderr,
        )
        term.step(
            'warn', 'workspace registration retained',
            detail=f'{entry.display_name}; the index build did not run on this '
                   'hardware and completes under maintenance',
            stream=sys.stderr,
        )
        term.fix_hint('daecore refresh', stream=sys.stderr)
        flow.finish(
            'failed',
            detail='workspace registered; index build deferred to offline maintenance',
        )
        return exit_codes.FAILED
    except Exception as e:  # noqa: BLE001 — registry intent persists; index is retryable
        _close_config_snapshot(plan.workspace_config)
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
        term.step(
            'warn', 'workspace registration retained',
            detail=f'{entry.display_name}; the index build can be retried',
            stream=sys.stderr,
        )
        term.fix_hint('daecore refresh', stream=sys.stderr)
        flow.finish(
            'failed',
            detail='workspace registered; corpus projection remains unavailable',
        )
        return exit_codes.FAILED
    _close_config_snapshot(plan.workspace_config)
    publication_incomplete = stats.get('publication_incomplete')
    if publication_incomplete:
        term.step(
            'warn',
            'publication did not complete',
            detail=(
                f'{publication_incomplete}; the workspace remains registered '
                'and a global refresh completes publication'
            ),
            stream=sys.stderr,
        )
        term.fix_hint('daecore refresh --all', stream=sys.stderr)
        flow.finish(
            'partial',
            detail='workspace registered; index publication remains incomplete',
        )
        return exit_codes.PARTIAL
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
    flow.finish('ready', detail=detail)
    return exit_codes.OK


__all__ = ['cmd_absorb']
