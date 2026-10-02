"""The refresh command: index lifecycle, offline rebuild, and recovery."""
from __future__ import annotations

import sys
import time
from pathlib import Path

from daecore import envconf, term
from daecore.cli import exit_codes
from daecore.retrieval import rebuild
from daecore.retrieval.rebuild import RebuildPreflightState


def _hard_refresh_required(config) -> bool:
    """Package-patchable facade over the canonical served-geometry check."""
    from daecore.config import hard_refresh_required

    return hard_refresh_required(config)


def _maybe_complete_pending_profile_transition(*, cold: bool) -> int | None:
    """Render the activation owner's candidate completion verdict."""
    from daecore.daemon.activation import complete_pending_profile

    def announce(profile_id: str) -> None:
        term.step(
            'info', 'completing the pending profile transition',
            detail=f'{profile_id}: re-embed through the candidate, then switch the pair',
            stream=sys.stdout,
        )

    result = complete_pending_profile(cold=cold, on_start=announce)
    if result is None:
        return None
    if result.status == 'failed':
        term.step('fail', result.label, detail=result.detail, stream=sys.stderr)
        return exit_codes.FAILED
    term.summary(result.label, stream=sys.stdout)
    return exit_codes.DRIFT if result.status == 'drift' else exit_codes.OK


def _render_pair_activation_failure(pair_activation) -> None:
    """Render a failed pair verification with the owner's exact outcome.

    A failed restoration is never an ordinary failure: the journal still
    holds the exact predecessor and only `daecore update` resumes recovery,
    so that state renders distinctly with its recovery hints.
    """
    outcome = pair_activation.outcome
    for note in (outcome.notes if outcome is not None else ()):
        term.step('warn', 'restoration', detail=note, stream=sys.stderr)
    if outcome is not None and outcome.status == 'restoration-failed':
        term.step(
            'fail',
            'profile activation failed and automatic restoration is incomplete',
            detail=outcome.detail,
            stream=sys.stderr,
        )
        term.fix_hint('daecore update', stream=sys.stderr)
        term.fix_hint('daecore doctor', stream=sys.stderr)
        return
    term.step(
        'fail',
        'profile activation did not verify',
        detail=(
            outcome.detail
            if outcome is not None
            else 'the previous runtime and index were restored'
        ),
        stream=sys.stderr,
    )


def _artifact_hygiene_enabled(config) -> bool:
    """Normal authority policy narrowed by the emergency environment stop."""
    return (
        config.maintenance.artifact_prune_enabled
        and not envconf.get('DAECORE_ARTIFACT_PRUNE_DISABLED')
    )


def _render_refresh_preflight(
    config,
    *,
    cold: bool,
    reembed_only: bool,
    refresh_all: bool,
    registry,
    state: RebuildPreflightState | None = None,
) -> RebuildPreflightState:
    """Explain what is known, unknown, reusable, and potentially expensive."""
    from daecore.chunking import CHUNKING_CONTRACT_VERSION, GEOMETRY_VERSION
    from daecore.config import effective_embedder_max_seq
    from daecore.inference.accelerator import accelerator_notice
    from daecore.retrieval import embedders
    from daecore.storage.index import model_policy

    state = state or rebuild.inspect_rebuild(config)
    if reembed_only:
        scope = "existing served corpus"
    elif refresh_all:
        entries = registry.workspaces if registry is not None else ()
        count = len(registry.enabled_workspaces()) if registry is not None else 0
        scope = f"{count} registered workspace{'s' if count != 1 else ''}"
        if len(entries) != count:
            scope += f" ({len(entries) - count} disabled, excluded)"
    else:
        scope = "current registered workspace"
    term.step("info", "scope", detail=scope, stream=sys.stdout)

    embedder_model = (
        getattr(config, "embedder_model", None) or model_policy.EMBED_MODEL
    )
    raw_providers: tuple[str, ...] = ()
    try:
        raw_providers = tuple(embedders.embedder_providers())
        # Registry-filtered: preflight must name what embedding will actually
        # run on, and the demotion warning fires here, before the build.
        providers = tuple(
            embedders.embed_providers_for_model(embedder_model, raw_providers)
        )
    except Exception:  # noqa: BLE001 - the build owns authoritative provider setup
        providers = ()
    # Name the actual device, not just the provider family: "GPU selected"
    # without the hardware identity cannot be checked against reality, and a
    # silent CPU fallback is exactly the state an operator needs to notice.
    device = ""
    try:
        from daecore.inference.accelerator import detect_accelerator_status

        detail_text = detect_accelerator_status().gpu_hardware_detail or ""
        device = detail_text.split(" (UUID")[0].strip()
    except Exception:  # noqa: BLE001 - hardware naming is display-only
        device = ""
    # Terse by contract: name the device, nothing else. Explanations belong
    # to warnings — the only prose here is the one genuinely wrong state
    # (GPU present, no accelerated provider loaded).
    selected = providers[0] if providers else ""
    raw_selected = raw_providers[0] if raw_providers else ""
    demoted = (
        selected == "CPUExecutionProvider"
        and raw_selected not in ("", "CPUExecutionProvider")
    )
    if selected == "WebGpuExecutionProvider":
        compute = f"Vulkan — {device}" if device else "Vulkan"
    elif selected == "CUDAExecutionProvider":
        compute = f"CUDA — {device}" if device else "CUDA"
    elif demoted:
        # An accelerated provider IS loaded; the registered graph excludes
        # it. Distinct from the no-provider state — `daecore doctor` would
        # find nothing to repair here.
        label = raw_selected.replace("ExecutionProvider", "")
        compute = (
            f"CPU — {embedder_model} is not qualified on {label}"
        )
    elif device:
        compute = (
            f"CPU — {device} detected but no accelerated provider loaded; "
            "run `daecore doctor`"
        )
    else:
        compute = "CPU"
    term.step(
        "warn" if (device and not selected.startswith(("WebGpu", "CUDA"))) else "info",
        "indexing compute",
        detail=compute,
        stream=sys.stdout,
    )
    notice = accelerator_notice()
    if notice:
        term.step("info", "accelerator", detail=notice, stream=sys.stdout)

    if state.served_chunks is None:
        served_detail = "no readable served corpus"
    else:
        served_detail = f"{state.served_chunks} corpus chunks currently served"
    term.step("info", "served corpus", detail=served_detail, stream=sys.stdout)

    if state.served_chunks:
        geometry_current = (
            state.served_geometry_version == str(GEOMETRY_VERSION)
            and state.served_chunking_contract_version
            == str(CHUNKING_CONTRACT_VERSION)
        )
        term.step(
            "info",
            "chunk geometry",
            detail=(
                "current; source files are still checked for content changes"
                if geometry_current
                else (
                    "geometry migration required; source files must be reparsed; "
                    "exact new chunk count follows parsing"
                )
            ),
            stream=sys.stdout,
        )

    if cold:
        reuse_detail = "disabled by --cold; every candidate vector will be recomputed"
    elif reembed_only:
        reuse_detail = (
            "disabled by --reembed-only; every existing corpus vector will be recomputed"
        )
    elif not state.served_chunks:
        reuse_detail = "unavailable because no served corpus vectors were found"
    else:
        try:
            shape_matches = (
                state.served_embedder_model == str(config.embedder_model)
                and state.served_embedder_dim
                == str(model_policy.infer_embed_dim(config.embedder_model))
                and state.served_embedder_max_seq
                == str(effective_embedder_max_seq(config.embedder_model))
            )
        except Exception:  # noqa: BLE001 - build validates the complete contract
            shape_matches = False
        if shape_matches and state.served_embedding_semantic_sha256:
            reuse_detail = (
                "eligible for byte-identical text after full embedding-contract "
                "validation; exact reuse count follows preparation"
            )
        else:
            reuse_detail = (
                "not eligible from the served generation because the embedding "
                "contract or vector shape changed"
            )
    term.step("info", "vector reuse", detail=reuse_detail, stream=sys.stdout)

    if state.candidate_name:
        durable = "durable work present"
        if state.candidate_chunks is not None and state.candidate_vectors is not None:
            durable = (
                f"{state.candidate_chunks} chunks and "
                f"{state.candidate_vectors} vectors already durable"
            )
        candidate_detail = (
            f"{state.candidate_name}: {durable}; "
            + (
                "--cold will retire it without reuse"
                if cold
                else "resume requires semantic contract validation"
            )
        )
        term.step("info", "unserved candidate", detail=candidate_detail, stream=sys.stdout)
        if state.candidate_chunks is not None and state.served_chunks is not None:
            delta = state.candidate_chunks - state.served_chunks
            # Growth is the ordinary direction for a corpus (new files, new
            # workspaces). Only a LARGE relative jump warrants attention —
            # it can mean the admission cascade started indexing content the
            # operator did not intend — and the row must name the actual
            # review command, not a bare instruction to "review admission".
            large_growth = (
                delta > 0
                and (
                    state.served_chunks == 0
                    or delta > state.served_chunks // 4
                )
            )
            if delta > 0:
                size_detail = (
                    f"{delta:,} more chunks than the served corpus — expected "
                    "when files or workspaces were added"
                    + (
                        "; review the largest prepared sources below; "
                        "press Ctrl-C now if they are unexpected"
                        if large_growth
                        else ""
                    )
                )
            elif delta < 0:
                size_detail = f"{abs(delta):,} fewer chunks than the served corpus"
            else:
                size_detail = "same chunk count as the served corpus"
            term.step(
                "warn" if large_growth else "info",
                "candidate corpus size",
                detail=size_detail,
                stream=sys.stdout,
            )
        if state.candidate_top_sources:
            largest = ", ".join(
                f"{path} ({count:,})"
                for path, count in state.candidate_top_sources
            )
            term.step(
                "info",
                "largest prepared sources",
                detail=largest,
                stream=sys.stdout,
            )

    if state.historical_embed_ms is not None:
        term.step(
            "info",
            "measured vector rate",
            detail=(
                f"{state.historical_embed_ms:.1f} ms/vector on the last comparable "
                "run; an ETA starts only after exact misses are known"
            ),
            stream=sys.stdout,
        )
    if state.inspection_error:
        term.step(
            "warn",
            "preflight evidence incomplete",
            detail=(
                f"{state.inspection_error}; the build still validates every reuse "
                "decision before publishing"
            ),
            stream=sys.stdout,
        )
    return state


def _render_refresh_partial_warnings(
    *,
    memory_projection_degraded: bool,
    memory_projection_error_type: str | None,
    publication_incomplete,
    unavailable_workspaces=None,
) -> None:
    """Render the shared partial-publication verdict for every refresh path."""

    if publication_incomplete:
        term.step(
            'warn',
            'publication did not complete',
            detail=(
                f'{publication_incomplete}; the published generation is being '
                'served and a rerun completes it'
            ),
            stream=sys.stderr,
        )
    if memory_projection_degraded:
        term.step(
            'warn',
            'memory projection incomplete',
            detail=(
                f'{memory_projection_error_type or "unknown error"}; '
                'corpus index published without memory vectors'
            ),
            stream=sys.stderr,
        )
    if publication_incomplete or memory_projection_degraded:
        term.fix_hint('daecore refresh --all', stream=sys.stderr)
    if unavailable_workspaces:
        term.step('warn', 'some workspace corpus remains unavailable',
                  detail='; '.join(f'{key}: {value}' for key, value in unavailable_workspaces.items()),
                  stream=sys.stderr)
        term.fix_hint('daecore status', stream=sys.stderr)


def _render_refresh_build_receipt(result: dict) -> int:
    """Render a plain-language receipt for corpus and vector work."""
    chunk_count = int(result.get('chunk_count', 0) or 0)
    mode = str(result.get('mode') or 'full')
    mode_label = {
        'full': 'full source refresh',
        'cold': 'cold source refresh',
        'reembed': 'vector-only refresh',
        'scoped': 'workspace source refresh',
    }.get(mode, mode.replace('-', ' ') + ' refresh')
    term.step(
        'ok',
        'corpus',
        detail=f'{chunk_count} chunks indexed · {mode_label}',
        stream=sys.stdout,
    )

    reused = int(result.get('cached', 0) or 0)
    embedded = int(result.get('embedded', 0) or 0)
    metrics = result.get('metrics')
    metrics = metrics if isinstance(metrics, dict) else {}
    reused_candidate = int(metrics.get('vectors_reused_candidate', 0) or 0)
    reused_serving = int(metrics.get('vectors_reused_serving', 0) or 0)
    reuse_breakdown = []
    if reused_serving:
        reuse_breakdown.append(f'{reused_serving} by byte-identical text')
    if reused_candidate:
        reuse_breakdown.append(f'{reused_candidate} resumed from the candidate')
    reused_text = f'{reused} reused'
    if reuse_breakdown:
        reused_text += f" ({', '.join(reuse_breakdown)})"
    term.step(
        'ok',
        'vectors',
        detail=f'{reused_text}; {embedded} newly generated',
        stream=sys.stdout,
    )
    return chunk_count


def _refresh_workspace_root(args) -> Path:
    """Resolve the workspace root `refresh` acts on: an explicit internal
    override (the daemon convergence pass), else the invocation directory.
    Workspace policy itself comes from the configuration authority; the root
    only selects WHICH registered workspace the scoped refresh targets."""
    explicit_root = getattr(args, 'workspace_root', None)
    if explicit_root is not None:
        return Path(explicit_root).expanduser().resolve()
    workspace_id = getattr(args, '_workspace_id', None)
    if workspace_id:
        from daecore.workspace.registry import load_registry

        registry = load_registry()
        entry = registry.get(workspace_id) if registry is not None else None
        if entry is not None and entry.root_path:
            return Path(entry.root_path)
    return Path.cwd().resolve()


def _print_no_workspace_registered(*, stream) -> None:
    """Render the empty-registry precondition shared by refresh paths."""
    term.step('fail', 'no workspace registered', stream=stream)
    term.fix_hint('daecore absorb <path>', stream=stream)


def _require_registered_workspace(args):
    """Intake gate for `refresh`: refuse an unregistered or disabled workspace.

    A workspace daecore has never absorbed is not silently intaken into the
    shared global memory — nor built into a throwaway per-repo index — just
    because `refresh` ran in it. `absorb` is the deliberate, trust-gated intake
    verb (its confirm panel is the trust gate); `refresh` only re-indexes what
    has already been intaken.

    Returns the registered workspace entry to proceed, or the exit code to
    abort with (guidance already printed). Returning the entry rather than
    ``None`` is what keeps the scoped build's target and the header's name one
    resolved fact instead of two lookups that can disagree.
    """
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import (
        display_label,
        selector_argument,
        workspace_owning_path,
    )

    root = _refresh_workspace_root(args)
    reg = load_registry()
    if reg is None or not reg.workspaces:
        # No registered workspace at all. `refresh` re-indexes what `absorb` (or
        # the confirm-gated `install`) has deliberately intaken; it does NOT
        # silently absorb the current directory. Refuse and point the operator
        # at the intake verb rather than building a throwaway per-repo index.
        _print_no_workspace_registered(stream=sys.stderr)
        return exit_codes.FAILED
    # Running from a subdirectory carries the same workspace evidence as every
    # other request-local resolver. The deepest registered root owns it.
    registered = workspace_owning_path(reg, root)
    if registered is not None:
        if registered.disabled:
            label = display_label(registered, reg)
            token = selector_argument(registered, reg)
            term.state_notice(
                'Workspace is disabled',
                detail=f'{label} is excluded from indexing',
                action_label='enable',
                action=f'daecore enable {token}',
                stream=sys.stderr,
            )
            return exit_codes.DISABLED
        return registered

    from daecore.workspace.identity import default_display_name

    term.panel(
        'workspace',
        [
            ('workspace', default_display_name(root)),
            ('root', str(root)),
        ],
        stream=sys.stderr,
    )
    term.step('fail', 'workspace is not registered', stream=sys.stderr)
    term.fix_hint('daecore absorb <path>', stream=sys.stderr)
    return exit_codes.FAILED


def _announce_build_wait(budget):
    term.step(
        'info', 'index busy',
        detail=(
            'an automatic build owns the generation lifecycle; '
            'asked it to yield at its next durable batch — '
            f'waiting up to {int(budget)}s'
        ),
        stream=sys.stderr,
    )


def cmd_refresh(
    args,
    *,
    config_override=None,
    connected: bool = False,
    flow=None,
    workspace_config_overrides=None,
    registry_override=None,
):
    """Rebuild an index with a connected lifecycle on the operator surface."""
    if flow is not None:
        return _cmd_refresh(
            args,
            config_override=config_override,
            connected=True,
            flow=flow,
            finish_flow=False,
            workspace_config_overrides=workspace_config_overrides,
            registry_override=registry_override,
        )
    if connected:
        return _cmd_refresh(
            args,
            config_override=config_override,
            connected=True,
            workspace_config_overrides=workspace_config_overrides,
            registry_override=registry_override,
        )
    with term.lifecycle('Index refresh', stream=sys.stdout) as flow:
        cold = bool(getattr(args, 'cold', False))
        flow.stage(
            'resolved',
            'Resolving refresh request',
            detail=(
                'reembed existing chunks'
                if bool(getattr(args, 'reembed_only', False))
                else 'all registered workspaces · cold'
                if cold and bool(getattr(args, 'rebuild_global', False))
                else 'all registered workspaces'
                if getattr(args, 'rebuild_global', False)
                else 'current registered workspace'
            ),
        )
        rc = _cmd_refresh(
            args,
            config_override=config_override,
            connected=True,
            flow=flow,
            finish_flow=True,
            workspace_config_overrides=workspace_config_overrides,
            registry_override=registry_override,
        )
        if not flow.finished:
            flow.finish(
                'complete' if rc == exit_codes.OK else 'failed',
                detail='refresh did not reach a verified index receipt',
            )
        return rc


def _cmd_refresh(
    args,
    *,
    config_override=None,
    connected: bool = False,
    flow=None,
    finish_flow: bool = False,
    workspace_config_overrides=None,
    registry_override=None,
):
    import daecore.cli.retrieval_commands as _pkg
    from daecore import term
    cold = bool(getattr(args, 'cold', False))
    if cold and not bool(getattr(args, 'rebuild_global', False)):
        term.step(
            'fail',
            '--cold requires --all',
            detail='cold mode always rebuilds every registered workspace',
            stream=sys.stderr,
        )
        term.fix_hint('daecore refresh --all --cold', stream=sys.stderr)
        return exit_codes.USAGE
    reembed_only = bool(getattr(args, 'reembed_only', False))
    requested_all = bool(getattr(args, 'rebuild_global', False))
    # Resolve hard authority drift before the cwd gate. A plain refresh is
    # workspace-scoped only in the ordinary case; applying a model/index
    # geometry change is installation-wide and must work from any directory.
    if config_override is not None:
        config = config_override
    else:
        config = getattr(args, '_daecore_resolved_config', None)
        if config is None:
            config = _pkg._load_config(args)
    complete_profile_transition = bool(
        getattr(args, '_complete_profile_transition', False)
    )
    if not reembed_only and not cold and not complete_profile_transition:
        pending_rc = _maybe_complete_pending_profile_transition(cold=False)
        if pending_rc is not None:
            return pending_rc
    pair_activation = None
    if complete_profile_transition:
        from daecore.daemon import activation
        from daecore.inference import profile as execution_profile

        plan = activation.plan_pending_completion()
        active = execution_profile.active_profile()
        if (
            plan is None
            or active.provenance != 'pending-candidate'
            or Path(sys.prefix).resolve() != plan.candidate.resolve()
        ):
            term.step(
                'fail',
                'profile completion was not launched by its staged candidate',
                detail='rerun `daecore refresh` from the active installation',
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        previous_record = execution_profile.load_state_strict()
        if previous_record is None:
            term.step(
                'fail', 'pending profile transition disappeared',
                detail='rerun `daecore update --accelerator auto`',
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        pair_activation = activation.PairActivationSession(plan, previous_record)
        requested_all = True
    # Install has already approved one exact workspace, authority revision,
    # registry, and source snapshot, and hands them here as overrides. A missing
    # first generation is expected on that path and must not widen the approved
    # scoped build into an unrelated all-workspace cold refresh.
    approved_scoped_inputs = workspace_config_overrides is not None
    hard_pending = bool(
        not cold
        and not approved_scoped_inputs
        and _pkg._hard_refresh_required(config)
    )
    refresh_all = requested_all or hard_pending
    # `--all` and `--reembed-only` are maintenance ops on the resolved
    # (global) index used by update/import/install/embedder-swap: they rebuild or
    # re-vector EXISTING rows and intake nothing, so they skip the per-workspace
    # cwd gate ("rebuild the index", not "intake this directory"). A bare
    # `refresh` additionally requires the cwd workspace to be registered (it is
    # the per-workspace re-index path). `refresh --all` also owns an existing
    # memory-only index created before any corpus intake; that exception is
    # admitted only after a read-only proof that no corpus rows could be lost.
    # reembed-only stays registry-gated: the package-data migration owner is the
    # full refresh, and a fresh home still has nothing to rebuild.
    scoped_entry = None
    if refresh_all or reembed_only:
        from daecore.workspace.registry import load_registry
        reg = load_registry()
        if reg is None or not reg.workspaces:
            if not (
                refresh_all
                and reg is not None
                and rebuild.memory_only_index_exists(config)
            ):
                _print_no_workspace_registered(stream=sys.stderr)
                return exit_codes.FAILED
        if not reg.enabled_workspaces():
            if reg.workspaces:
                term.state_notice(
                    'Every registered workspace is disabled',
                    detail='nothing to rebuild',
                    action_label='enable',
                    action='daecore enable <workspace>',
                    stream=sys.stderr,
                )
                return exit_codes.DISABLED
    else:
        gate = _pkg._require_registered_workspace(args)
        if isinstance(gate, int):
            return gate
        scoped_entry = gate
    if reembed_only and hard_pending and not complete_profile_transition:
        # Re-embedding only rewrites vectors already present in the served
        # corpus. It cannot apply an index relocation, reranker change, or
        # LoRA geometry swap, so accepting it here would publish a misleading
        # partial result and leave configuration state split across receipts.
        term.step(
            'fail',
            'hard configuration change cannot use --reembed-only',
            detail='run the ordinary refresh so Daecore can rebuild the full index',
            stream=sys.stderr,
        )
        term.fix_hint('daecore refresh', stream=sys.stderr)
        return exit_codes.FAILED
    if hard_pending and not complete_profile_transition:
        # The ordinary verb selects the minimum *correct* rebuild.  A hard
        # authority swap cannot reuse the prior generation safely, so promote
        # it internally to the one clean global path; operators need not know
        # or repeat the implementation flag.
        cold = True
        refresh_all = True
        term.step(
            'info',
            'hard configuration change',
            detail='refreshing every workspace without reusable build state',
            stream=sys.stdout,
        )
    # Default `refresh` re-indexes ONLY the current workspace, which the
    # registration gate above already resolved; `--all` rebuilds
    # every registered workspace and leaves the scoped target unset.
    sub = (
        'reembed' if reembed_only
        else 'all workspaces · cold' if cold
        else 'all workspaces' if refresh_all
        else scoped_entry.display_name
    )
    if not connected:
        term.header('Index refresh', sub, stream=sys.stdout)
    if flow is not None:
        flow.stage(
            'preflight',
            'Validating refresh target',
            detail=f'{sub} · {config.index_path}',
        )
    term.step('info', 'index', detail=str(config.index_path), stream=sys.stdout)
    # Resolve the live registry once for the non-reembed paths and refuse a
    # registry that drifted since a refresh was approved. Hoisted out of the
    # build dispatch so the try below wraps only the build core, where a
    # backstop residency escalation can surface.
    live_registry = None
    if not reembed_only:
        from daecore.workspace.registry import load_registry
        live_registry = load_registry()
        if registry_override is not None and live_registry != registry_override:
            term.step(
                'fail',
                'workspace registry changed after refresh approval',
                detail='rerun the approving command',
                stream=sys.stderr,
            )
            return exit_codes.FAILED
    # Bind the residency decision before any crash-recovery work. Publication
    # completion can rerun admission/classification/vector stages; allowing it
    # to execute here would put model-heavy mutation in the live lane even when
    # dispatch admitted this command only under exclusive maintenance.
    from daecore.inference.residency import ResidencyMode
    _residency = getattr(args, '_daecore_residency_decision', None)
    if _residency is not None and _residency.mode is ResidencyMode.OFFLINE_REQUIRED:
        if pair_activation is not None:
            pair_activation.capture_daemon_state()
        try:
            offline_rc = _cmd_refresh_offline(
                args,
                config,
                _residency,
                reembed_only=reembed_only,
                cold=cold,
                registry_override=registry_override or live_registry,
                workspace_config_overrides=workspace_config_overrides,
                attempt_publication_recovery=refresh_all and not cold,
                connected=connected,
                flow=flow,
                finish_flow=finish_flow,
                pair_activation=pair_activation,
            )
        except BaseException:
            # An interrupt escaping the offline scope after activation must
            # restore the previous pair immediately, mirroring the online
            # leg; crash recovery would converge it later, but the operator
            # is still here.
            if pair_activation is not None and pair_activation.activated:
                pair_activation.rollback()
            raise
        if pair_activation is not None:
            if not pair_activation.activated:
                if offline_rc in (exit_codes.OK, exit_codes.DRIFT):
                    # The build finished without reaching the publication
                    # boundary (for example a withheld config-revision gate):
                    # nothing moved, so a success claim would be false.
                    term.step(
                        'fail',
                        'profile pair was not activated',
                        detail=(
                            'the rebuild finished without publishing the '
                            'candidate pair; the candidate remains pending — '
                            'rerun `daecore refresh`'
                        ),
                        stream=sys.stderr,
                    )
                    return exit_codes.FAILED
            elif offline_rc in (exit_codes.OK, exit_codes.DRIFT):
                if not pair_activation.verify_or_rollback(
                    candidate_already_running=bool(
                        pair_activation.daemon_was_running
                    ),
                ):
                    _render_pair_activation_failure(pair_activation)
                    return exit_codes.FAILED
            else:
                pair_activation.rollback()
        return offline_rc

    # Crash-after-flip recovery. A generation whose publication never completed
    # is ALREADY SERVED and strictly fresher than the one it replaced, so the
    # repair is to finish it rather than to build over it. Probing costs one
    # small read of the pointed generation, and only the whole-index path can
    # reach it: scoped and reembed builds never attest a publication. Explicit
    # cold mode requests a new clean-room generation, so it bypasses this warm
    # completion shortcut.
    if refresh_all and not cold:
        recovery = _complete_interrupted_publication(
            config, registry_override or live_registry,
        )
        if recovery is not None:
            recovery_rc, note = recovery
            if flow is not None:
                flow.stage(
                    'verify', 'Completing interrupted publication', detail=note,
                )
                if finish_flow:
                    flow.finish(
                        'ready' if recovery_rc == exit_codes.OK else 'partial',
                        detail=note,
                    )
            return recovery_rc

    _render_refresh_preflight(
        config,
        cold=cold,
        reembed_only=reembed_only,
        refresh_all=refresh_all,
        registry=registry_override or live_registry,
    )
    if flow is not None:
        flow.stage(
            'apply',
            'Building and publishing index generation',
            detail=sub,
        )

    t0 = time.perf_counter()
    from daecore.inference.residency import ResidencyEscalationRequired
    from daecore.storage.index import generations as gens

    def _run_build():
        return rebuild.rebuild_index(
            config,
            registry_override or live_registry,
            workspace_id=None if refresh_all or reembed_only else scoped_entry.workspace_id,
            reembed_only=reembed_only,
            cold=cold,
            workspace_config_overrides=workspace_config_overrides,
            generation_activator=pair_activation.activate if pair_activation is not None else None,
        )

    try:
        # Operator priority: while this fence is up, an in-flight automatic
        # build yields at its next durable batch boundary and the daemon
        # defers new index mutation; removing it (context exit) is the resume
        # signal for automatic synchronization.
        with gens.manual_build_priority('manual refresh'):
            result = rebuild.wait_for_manual_build(_run_build, on_wait=_announce_build_wait)
    except ResidencyEscalationRequired as exc:
        # Backstop for a race: the build core decided it needs the exclusive
        # offline path after this live scope was already admitted. Refuse
        # WITHOUT entering the fence (never fence from a live scope) and tell
        # the operator to rerun — a rerun re-resolves residency and enters
        # offline maintenance automatically.
        return _refuse_live_residency_escalation(exc)
    except BaseException:
        if pair_activation is not None and pair_activation.activated:
            pair_activation.rollback()
        raise
    # A completed global rebuild proves this host had room for the build the
    # daemon may have deferred, so clear any durable residency-skip marker —
    # otherwise doctor/status nag forever on a host that has since recovered.
    # Reached only after the build returned (a failure returned above) and only
    # for the whole-index rebuild the marker tracks.
    if refresh_all:
        from daecore.retrieval.resource_posture import clear_daemon_residency_skip
        clear_daemon_residency_skip(config)
    elapsed = time.perf_counter() - t0
    chunk_count = int(result.get('chunk_count', 0) or 0)
    # Publication continues past the pointer flip; a withheld completion leaves
    # the fresher generation SERVED and only withholds the success claim, so it
    # reports as a partial refresh rather than a failure.
    publication_incomplete = result.get('publication_incomplete')
    memory_projection_degraded = bool(result.get('memory_projection_degraded'))
    _render_refresh_partial_warnings(
        memory_projection_degraded=memory_projection_degraded,
        memory_projection_error_type=result.get('memory_projection_error_type'),
        publication_incomplete=publication_incomplete,
        unavailable_workspaces=result.get('unavailable_workspaces'),
    )
    _render_refresh_build_receipt(result)
    # Posterior-less memory records are NOT fixed by refresh: it re-projects
    # memory records but never re-classifies them. Incomplete readable records
    # are classifier stamp debt, so the journal-bound recovery command can
    # resume that exact obligation without reopening free-form scope selection.
    # Advisory — a failure here must never fail the refresh.
    try:
        from daecore.memory.facet_restamp import needs_facet_restamp
        from daecore.memory.store import MemoryStore

        # This is an advisory read after publication, not a writer.  A fresh
        # installation with no owned memory must remain store-less; creating
        # an empty store here manufactures a classifier migration that no user
        # data actually owes.
        memory_store = MemoryStore(config, create=False)
        try:
            stale_memory = sum(
                1
                for batch in memory_store.iter_record_batches(
                    include_inactive=True,
                    batch_size=256,
                )
                for record in batch
                if needs_facet_restamp(record)
            )
        finally:
            memory_store.close()
        if stale_memory:
            term.step(
                'warn', f'{stale_memory} memory record(s) need reclassification',
                detail=(
                    'refresh does not reclassify memory; run '
                    '`daecore memory reclassify`'
                ),
                stream=sys.stdout,
            )
    except Exception:  # noqa: BLE001 — the state warning is advisory
        pass
    # Indexed zero chunks usually means a stale path or wrong glob.
    # Surfacing the per-source paths the indexer actually expanded helps
    # the user spot a typo without hunting through the authority stanza.
    if chunk_count == 0:
        from daecore.retrieval.workspace_resolution import configured_source_entries

        source_entries = configured_source_entries(config)
        term.step(
            'warn', 'no chunks indexed',
            detail='configured source paths and globs matched nothing',
            stream=sys.stderr,
        )
        term.panel(
            'configured sources',
            [
                (
                    f'{entry.workspace_name}:{s.name}',
                    f"path={s.path or s.path_glob or '?'} glob={s.glob!r} "
                    f"recursive={s.recursive}",
                )
                for entry in source_entries
                for s in (entry.source,)
            ],
            stream=sys.stderr,
        )
        term.fix_hint('daecore refresh', stream=sys.stderr)
    # Artifact-hygiene sweep: every temp/backup file is reusable or
    # auto-pruned. Best-effort — a sweep failure must never
    # fail a refresh that already succeeded. The authority setting is normal
    # policy; DAECORE_ARTIFACT_PRUNE_DISABLED is the wider emergency override.
    try:
        if _artifact_hygiene_enabled(config):
            from daecore.memory.canonical.access_lock import store_access
            from daecore.paths import home as _home
            from daecore.storage.janitor import execute_prune, plan_prune
            if flow is not None:
                flow.stage(
                    'apply',
                    'Pruning superseded artifacts',
                    detail='best-effort hygiene sweep',
                )
            _report = execute_prune(plan_prune(_home(), index_paths=(Path(config.index_path),)), backup_lease=store_access)
            for error in _report.get('errors', ()):
                term.step('warn', 'cleanup pending', detail=error, stream=sys.stderr)
            if _report['deleted']:
                term.step(
                    'info', 'prune',
                    detail=(
                        f"removed {_report['bytes_reclaimed']:,} B of file data across "
                        f"{_report['deleted']} superseded artifact(s)"
                    ),
                    stream=sys.stdout,
                )
    except Exception as exc:  # noqa: BLE001 — hygiene does not undo a successful refresh
        term.step('warn', 'cleanup pending', detail=str(exc), stream=sys.stderr)
    # A running daemon keeps serving the generation (and the embedder) it
    # opened at boot until it reopens; generation-aware daemons reopen on
    # their next request, older runtimes never do, and an embedder swap
    # (--reembed-only) always needs a model reload. Bounce the daemon after
    # a successful refresh so every runtime serves the fresh index
    # immediately — restart is graceful (drain + spawn) and connected hosts
    # reattach through their relay on the next tool call.
    restart_failed = False
    if pair_activation is not None:
        if not pair_activation.activated:
            term.step(
                'fail',
                'profile pair was not activated',
                detail='the candidate remains pending; rerun `daecore refresh`',
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        restart_failed = not pair_activation.verify_or_rollback()
        if restart_failed:
            _render_pair_activation_failure(pair_activation)
    elif chunk_count > 0 and not bool(getattr(args, '_skip_daemon_restart', False)):
        alive = False
        try:
            from daecore.daemon.status import build_snapshot as _build_snap
            alive = bool(_build_snap().get('alive'))
        except Exception:  # noqa: BLE001 — liveness probe is best-effort
            pass
        if alive:
            if flow is not None:
                flow.stage(
                    'apply',
                    'Restarting daemon',
                    detail='published generation serves immediately',
                )
            try:
                from daecore.cli.restart_commands import cmd_restart
                restart_rc = cmd_restart(
                    args,
                    flow=term.child_flow(stream=sys.stdout),
                )
                if restart_rc != exit_codes.OK:
                    restart_failed = True
                    term.step(
                        'warn',
                        'daemon restart deferred',
                        detail='the daemon may still serve the previous generation',
                        stream=sys.stdout,
                    )
                    term.fix_hint('daecore restart', stream=sys.stdout)
            except Exception as e:  # noqa: BLE001 — refresh already succeeded
                restart_failed = True
                term.step(
                    'warn', 'daemon',
                    detail=(
                        f"automatic restart failed ({e}) -- the daemon is "
                        "serving the previous index; run `daecore restart`"
                    ),
                    stream=sys.stdout,
                )
                term.fix_hint('daecore restart', stream=sys.stdout)
    if flow is not None:
        flow.stage(
            'verify',
            'Verifying refresh receipt',
            detail=f'indexed {chunk_count} chunk(s)',
        )
        if finish_flow:
            flow.finish(
                (
                    'ready'
                    if chunk_count > 0
                    and not restart_failed
                    and not memory_projection_degraded
                    and not publication_incomplete
                    and not result.get('unavailable_workspaces')
                    else 'partial'
                ),
                detail=(
                    f'indexed {chunk_count} chunk(s)'
                    + ('; daemon restart deferred' if restart_failed else '')
                    + (
                        '; memory projection incomplete'
                        if memory_projection_degraded
                        else ''
                    )
                    + (
                        '; publication did not complete'
                        if publication_incomplete
                        else ''
                    )
                ),
            )
    elif not connected:
        term.summary(
            f"indexed {chunk_count} chunks",
            elapsed=term._fmt_secs(elapsed),
            ok=chunk_count > 0,
            stream=sys.stdout,
        )
    if restart_failed:
        return exit_codes.FAILED
    if memory_projection_degraded or publication_incomplete:
        return exit_codes.DRIFT
    if result.get('unavailable_workspaces'):
        return exit_codes.PARTIAL
    return exit_codes.OK


def _complete_interrupted_publication(config, registry):
    """Finish an interrupted publication instead of rebuilding over it.

    Returns ``None`` when there is nothing to complete, so the caller runs the
    ordinary rebuild it was asked for. Otherwise ``(exit_code, note)``: the
    served generation was reconciled against current sources, and the code
    reports whether the publication now holds. A withheld completion is
    non-success WITHOUT any rollback — the generation keeps serving either way,
    and a rerun retries the completion.
    """
    from daecore.retrieval.rebuild import complete_interrupted_publication

    outcome = complete_interrupted_publication(config, registry)
    if outcome is None or outcome.requires_rebuild:
        return None
    if not outcome.complete:
        note = str(outcome.reason or 'the sources did not settle')
        term.step(
            'fail',
            'interrupted publication not completed',
            detail=note,
            stream=sys.stderr,
        )
        term.fix_hint('daecore refresh --all', stream=sys.stderr)
        return exit_codes.DRIFT, note
    note = (
        f'reconciled in {outcome.rounds} round(s) '
        f'({outcome.applied_created} created, {outcome.applied_changed} '
        f'changed, {outcome.applied_deleted} deleted)'
    )
    # A durable receipt, not a routine progress line: this is the only record an
    # operator gets that the previous refresh never finished publishing.
    term.step(
        'ok',
        'completed a previously interrupted publication',
        detail=note,
        persistent=True,
        stream=sys.stdout,
    )
    return exit_codes.OK, note


def _refuse_live_residency_escalation(exc) -> int:
    """Neutral refusal when a LIVE build reports it needs the offline path.

    ``str(exc)`` is the residency decision's neutral one-sentence reason (no raw
    hardware telemetry, no private paths), safe to show an operator verbatim. No
    fence is entered from this live scope; a rerun re-resolves residency and
    enters offline maintenance automatically. That is a real remedy even at the
    processor-only host-memory floor: the fence stops the daemon and re-probes,
    so the rerun measures a host this one could not.
    """
    term.step(
        'fail',
        'refresh requires exclusive maintenance',
        detail=str(exc),
        stream=sys.stderr,
    )
    term.fix_hint('daecore refresh', stream=sys.stderr)
    return exit_codes.FAILED


def _cmd_refresh_offline(
    args,
    config,
    decision,
    *,
    reembed_only: bool,
    cold: bool = False,
    registry_override=None,
    workspace_config_overrides=None,
    attempt_publication_recovery: bool = False,
    connected: bool = False,
    flow=None,
    finish_flow: bool = False,
    pair_activation=None,
) -> int:
    """Rebuild the index under the exclusive offline maintenance fence.

    Entered when the dispatch seam escalated a resource-heavy refresh to the
    offline operation type. Mirrors the offline migration flow: enter the fence
    inside the already-admitted operation scope, run the rebuild (marking cutover
    at the pointer flip), then verify the current identity and reopen — binding
    the residency decision this operation was admitted under into the reopen
    evidence. ``domain_operation_scope`` reuses the admitted offline context and
    refuses to borrow any other, so the fence is never entered from a live scope.
    """
    import uuid

    import daecore.cli.retrieval_commands as _pkg
    from daecore.daemon.maintenance.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.manifest import MaintenancePhase
    from daecore.operations.refresh_recovery import (
        RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND,
    )
    from daecore.operations.registry import REFRESH_OFFLINE_OPERATION_TYPE
    from daecore.operations.runtime import domain_operation_scope
    from daecore.storage.index.pointer import read_pointer

    operation_type = REFRESH_OFFLINE_OPERATION_TYPE
    journal_id = uuid.uuid4().hex
    publication_recovery = None
    recovery_was_entered = False
    result = None
    term.step(
        'info',
        'maintenance',
        detail=(
            'resource-heavy rebuild requires exclusive maintenance; entering '
            'offline automatically'
        ),
        stream=sys.stdout,
    )
    try:
        with domain_operation_scope(operation_type) as operation:
            fence = enter_offline_maintenance(
                config,
                operation_context=operation,
                operation_journal_kind=RESOURCE_ESCALATED_REFRESH_JOURNAL_KIND,
                operation_journal_id=journal_id,
            )
            with fence:
                try:
                    if attempt_publication_recovery:
                        recovery_was_entered = True
                        publication_recovery = _pkg._complete_interrupted_publication(
                            config, registry_override,
                        )
                        if publication_recovery is None:
                            recovery_was_entered = False
                    if publication_recovery is None:
                        result = rebuild.rebuild_in_maintenance(
                            config,
                            before_publish=fence.before_index_publication,
                            reembed_only=reembed_only,
                            cold=cold,
                            registry_override=registry_override,
                            workspace_config_overrides=workspace_config_overrides,
                            generation_activator=pair_activation.activate if pair_activation is not None else None,
                        )
                except BaseException as exc:
                    # A failure before cutover (or during rollback) reopens on
                    # the frozen identity: the build kernel never tore the
                    # serving pointer, so the prior generation is intact. A
                    # failure AFTER cutover defers to adjudicated recovery
                    # (fence __exit__), which the recovery adapter converges by
                    # attesting the current durable index.
                    if (
                        recovery_was_entered
                        and fence.manifest.phase is MaintenancePhase.FENCED
                    ):
                        # Publication recovery can mutate the already-served
                        # generation without a pointer cutover. Verify the
                        # selected current identity; claiming the frozen entry
                        # identity here would be false after a partial apply.
                        fence.verify_current_and_reopen(evidence={
                            'schema_version': 1,
                            'operation_type': operation_type,
                            'journal_id': journal_id,
                            'outcome': 'publication-recovery-failed',
                            'error_type': type(exc).__name__,
                        })
                    elif fence.manifest.phase in {
                        MaintenancePhase.FENCED,
                        MaintenancePhase.ROLLBACK,
                    }:
                        fence.verify_frozen_and_reopen(evidence={
                            'schema_version': 1,
                            'operation_type': operation_type,
                            'journal_id': journal_id,
                            'outcome': (
                                'preflight-refused'
                                if fence.manifest.phase is MaintenancePhase.FENCED
                                else 'rolled-back'
                            ),
                            'error_type': type(exc).__name__,
                        })
                    raise
                if publication_recovery is not None:
                    recovery_rc, recovery_note = publication_recovery
                    try:
                        pointer = read_pointer(config.index_path)
                        generation = pointer.generation if pointer is not None else None
                    except Exception:  # noqa: BLE001 - advisory evidence only
                        generation = None
                    fence.verify_current_and_reopen(evidence={
                        'schema_version': 1,
                        'operation_type': operation_type,
                        'journal_id': journal_id,
                        'outcome': (
                            'publication-recovered'
                            if recovery_rc == exit_codes.OK
                            else 'publication-recovery-incomplete'
                        ),
                        'residency': decision.to_payload(),
                        'generation': generation,
                        'note': recovery_note,
                    })
                else:
                    assert result is not None
                    chunk_count = int(result.get('chunk_count', 0))
                    memory_projection_degraded = bool(
                        result.get('memory_projection_degraded')
                    )
                    publication_incomplete = result.get('publication_incomplete')
                    try:
                        pointer = read_pointer(config.index_path)
                        generation = pointer.generation if pointer is not None else None
                    except Exception:  # noqa: BLE001 - generation is advisory evidence only
                        generation = None
                    fence.verify_current_and_reopen(evidence={
                        'schema_version': 1,
                        'operation_type': operation_type,
                        'journal_id': journal_id,
                        'outcome': (
                            'profile-pair-awaiting-verification'
                            if pair_activation is not None
                            else 'index-rebuilt'
                        ),
                        'mode': 'cold' if cold else (
                            'reembed' if reembed_only else 'full'
                        ),
                        'residency': decision.to_payload(),
                        'generation': generation,
                        'chunk_count': chunk_count,
                        'publication_incomplete': publication_incomplete,
                    })
    except Exception as exc:  # noqa: BLE001 - the offline surface renders neutrally
        # Any offline failure renders a neutral refusal, mirroring the offline
        # migration surface: a fence that could not be entered/held (a
        # concurrent lifecycle operation holds the lease), a build failure
        # (already reopened on the frozen identity above), or a cutover-phase
        # failure deferred to adjudicated recovery. Fence entry/exit has already
        # cleaned up or armed recovery, so no partial index is ever served.
        # The exception: this scope IS the offline destination, so a
        # host-memory floor reached here has nowhere left to escalate to and
        # must not send the operator back around the same command.
        from daecore.cli.common import host_memory_floor_refusal

        floor = host_memory_floor_refusal(exc, subject='refresh')
        title = floor.title if floor else 'offline refresh did not complete'
        term.step(
            'fail',
            title,
            detail=floor.detail if floor else str(exc),
            stream=sys.stderr,
        )
        term.fix_hint(
            floor.fix if floor else 'daecore refresh', stream=sys.stderr,
        )
        return exit_codes.FAILED
    if publication_recovery is not None:
        recovery_rc, recovery_note = publication_recovery
        if recovery_rc == exit_codes.OK and not reembed_only:
            from daecore.retrieval.resource_posture import clear_daemon_residency_skip

            clear_daemon_residency_skip(config)
        if flow is not None:
            flow.stage(
                'verify', 'Completed interrupted publication', detail=recovery_note,
            )
            if finish_flow and not flow.finished:
                flow.finish(
                    'ready' if recovery_rc == exit_codes.OK else 'partial',
                    detail=recovery_note,
                )
        return recovery_rc
    assert result is not None
    # The fence reopened cleanly, so the resource-heavy whole-index rebuild the
    # daemon deferred has now run under the exclusive path; clear the durable
    # residency-skip marker so doctor/status stop nagging. A reembed does not
    # perform that deferred rebuild, so it leaves the marker in place. Any
    # failure returned above, so this clear is success-gated.
    if not reembed_only:
        from daecore.retrieval.resource_posture import clear_daemon_residency_skip
        clear_daemon_residency_skip(config)
    # The fence has reopened and, when one was running before maintenance,
    # restored the daemon; render the verdict.
    _render_refresh_partial_warnings(
        memory_projection_degraded=memory_projection_degraded,
        memory_projection_error_type=result.get('memory_projection_error_type'),
        publication_incomplete=publication_incomplete,
        unavailable_workspaces=result.get('unavailable_workspaces'),
    )
    _render_refresh_build_receipt(result)
    if flow is not None:
        if finish_flow and not flow.finished:
            flow.finish(
                (
                    'ready'
                    if chunk_count > 0
                    and not memory_projection_degraded
                    and not publication_incomplete
                    and not result.get('unavailable_workspaces')
                    else 'partial'
                ),
                detail=f'rebuilt {chunk_count} chunk(s) under exclusive maintenance',
            )
    elif not connected:
        term.summary(
            f'indexed {chunk_count} chunks under exclusive maintenance',
            ok=chunk_count > 0,
            stream=sys.stdout,
        )
    if memory_projection_degraded or publication_incomplete:
        return exit_codes.DRIFT
    if result.get('unavailable_workspaces'):
        return exit_codes.PARTIAL
    return exit_codes.OK
