"""Refresh preflight observations, build receipts and operator guidance."""
from __future__ import annotations

import sys
from dataclasses import dataclass

from daecore import exit_codes, term
from daecore.retrieval import rebuild_preflight
from daecore.retrieval.build.results import PublicationStatus
from daecore.retrieval.rebuild_preflight import RebuildPreflightState


def preflight(
    config,
    *,
    cold: bool,
    refresh_all: bool,
    registry,
    state: RebuildPreflightState | None = None,
) -> RebuildPreflightState:
    """Explain what is known, unknown, reusable, and potentially expensive."""
    from daecore.chunking.contract import CHUNKING_CONTRACT_VERSION, GEOMETRY_VERSION
    from daecore.config import effective_embedder_max_seq
    from daecore.inference.accelerator import accelerator_notice
    from daecore.retrieval import embedders
    from daecore.storage.index import model_policy

    state = state or rebuild_preflight.inspect_rebuild(config)
    _show_scope(registry, refresh_all)
    _ComputeObservation.observe(config, model_policy, embedders).show(accelerator_notice)
    _show_served(state, GEOMETRY_VERSION, CHUNKING_CONTRACT_VERSION)
    _show_reuse(config, state, cold, model_policy, effective_embedder_max_seq)
    _show_candidate(state, cold)
    if state.historical_embed_ms is not None:
        term.step(
            "info",
            "Measured vector rate",
            detail=(
                f"{state.historical_embed_ms:.1f} ms/vector on the last comparable "
                "run; an ETA starts only after exact misses are known"
            ),
            stream=sys.stdout,
        )
    if state.inspection_error:
        term.step(
            "warn",
            "Could not read the current index state",
            detail=f"{state.inspection_error}; the refresh still checks everything it reuses before publishing",
            stream=sys.stdout,
        )
    return state


def _show_scope(registry, refresh_all):
    if refresh_all:
        entries = registry.workspaces if registry is not None else ()
        count = len(registry.enabled_workspaces()) if registry is not None else 0
        scope = f"{count} registered workspace{'s' if count != 1 else ''}"
        if len(entries) != count:
            scope += f" ({len(entries) - count} disabled, excluded)"
    else:
        scope = "current registered workspace"
    term.step("info", "Scope", detail=scope, stream=sys.stdout)


@dataclass(frozen=True)
class _ComputeObservation:
    """Display facts about selected and available execution providers."""

    model: str
    selected: str
    raw_selected: str
    device: str
    # Setup timed the GPU and kept the CPU, so a GPU beside CPU indexing is no fault.
    cpu_measured: bool = False

    @classmethod
    def observe(cls, config, model_policy, embedders):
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
        from daecore.inference import profile

        measured = profile.cpu_kept_by_timing(profile.load_state().record, profile.load_speed_check())
        return cls(embedder_model, selected, raw_selected, device, measured)

    def show(self, accelerator_notice):
        demoted = (
            self.selected == "CPUExecutionProvider"
            and self.raw_selected not in ("", "CPUExecutionProvider")
        )
        if self.selected in ("WebGpuExecutionProvider", "CUDAExecutionProvider"):
            from daecore.runtime_contracts import provider_label

            label = provider_label(self.selected)
            compute = f"{label} — {self.device}" if self.device else label
        elif demoted:
            # An accelerated provider IS loaded; the registered graph excludes
            # it. Distinct from the no-provider state — `daecore doctor` would
            # find nothing to repair here, so the warning names no fix.
            label = self.raw_selected.replace("ExecutionProvider", "")
            term.step("warn" if self.device else "info", "Indexing on the CPU",
                      detail=f"{self.model} is not qualified to run on {label}", stream=sys.stdout)
            compute = None
        elif self.device and not self.cpu_measured:
            # The one wrong state here: a GPU that indexing cannot use.
            term.step("warn", "Indexing on the CPU", detail=f"{self.device} found, but no GPU runtime is loaded",
                      fix="daecore doctor", stream=sys.stdout)
            compute = None
        else:
            compute = "CPU"
        if compute is not None:
            term.step("info", "Indexing compute", detail=compute, stream=sys.stdout)
        notice = accelerator_notice()
        if notice:
            term.step("info", "Accelerator", detail=notice, stream=sys.stdout)


def _show_served(state, geometry_version, chunking_version):
    if state.served_chunks is None:
        served_detail = "no readable served corpus"
    else:
        served_detail = f"{term.count(state.served_chunks, 'passage')} currently served"
    term.step("info", "Served corpus", detail=served_detail, stream=sys.stdout)

    if state.served_chunks:
        geometry_current = (
            state.served_geometry_version == str(geometry_version)
            and state.served_chunking_contract_version
            == str(chunking_version)
        )
        term.step(
            "info",
            "Passage geometry",
            detail=(
                "current; source files are still checked for content changes"
                if geometry_current
                else (
                    "geometry migration required; source files must be reparsed; "
                    "exact new passage count follows parsing"
                )
            ),
            stream=sys.stdout,
        )


def _show_reuse(config, state, cold, model_policy, effective_embedder_max_seq):
    if cold:
        reuse_detail = "disabled by --cold; every candidate vector will be recomputed"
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
    term.step("info", "Vector reuse", detail=reuse_detail, stream=sys.stdout)


def _show_candidate(state, cold):
    if state.candidate_name:
        durable = "durable work present"
        if state.candidate_chunks is not None and state.candidate_vectors is not None:
            durable = (
                f"{term.count(state.candidate_chunks, 'passage')} and "
                f"{term.count(state.candidate_vectors, 'vector')} already durable"
            )
        candidate_detail = (
            f"{state.candidate_name}: {durable}; "
            + (
                "--cold will retire it without reuse"
                if cold
                else "resume requires semantic contract validation"
            )
        )
        term.step("info", "Unserved candidate", detail=candidate_detail, stream=sys.stdout)
        if state.candidate_chunks is not None and state.served_chunks is not None:
            delta = state.candidate_chunks - state.served_chunks
            # Growth is the ordinary direction for a corpus (new files, new
            # workspaces). Only a LARGE relative jump warrants attention —
            # it can mean discovery started indexing content the
            # operator did not intend — and the row must name the actual
            # review command, not a bare instruction to "review admission".
            large_growth = (
                delta > 0
                and (
                    state.served_chunks == 0
                    or delta > state.served_chunks // 4
                )
            )
            if large_growth:
                # The sources stay listed beneath it, so the warning can be acted on before work starts.
                term.step("warn", f"{term.count(delta, 'more passage')} than the index serves now",
                          detail="expected after adding files or workspaces; if the largest sources below are "
                                 "unexpected, press Ctrl-C now", stream=sys.stdout)
                for path, count in state.candidate_top_sources or ():
                    term.paragraph(f"{path}  {term.count(count, 'passage')}", indent=4, copy=True,
                                   stream=sys.stdout)
                return
            if delta > 0:
                size_detail = (f"{term.count(delta, 'more passage')} than the served corpus — expected "
                               "when files or workspaces were added")
            elif delta < 0:
                size_detail = f"{term.count(abs(delta), 'fewer passage')} than the served corpus"
            else:
                size_detail = "same passage count as the served corpus"
            term.step("info", "Candidate corpus size", detail=size_detail, stream=sys.stdout)
        if state.candidate_top_sources:
            largest = ", ".join(
                f"{path} ({count:,})"
                for path, count in state.candidate_top_sources
            )
            term.step(
                "info",
                "Largest prepared sources",
                detail=largest,
                stream=sys.stdout,
            )


def refresh_exit(status: PublicationStatus, *, restart_failed: bool = False) -> int:
    if restart_failed:
        return exit_codes.FAILED
    if status.incomplete or status.memory_degraded:
        return exit_codes.DRIFT
    if status.unavailable:
        return exit_codes.PARTIAL
    return exit_codes.OK


def partial_warnings(status: PublicationStatus) -> None:
    """Render the shared partial-publication verdict for every refresh path."""

    if status.incomplete:
        term.step(
            'warn',
            ('The new index is serving, but switching to it did not finish' if status.serving_incomplete
             else 'The new index was not switched in'),
            detail=status.incomplete,
            stream=sys.stderr,
        )
    if status.memory_degraded:
        term.step(
            'warn',
            'Memories left out of the new index',
            detail='it was published without embeddings for memories',
            stream=sys.stderr,
        )
    if status.incomplete or status.memory_degraded:
        term.fix_hint('daecore refresh --all', stream=sys.stderr)
    if status.unavailable:
        names = _workspace_names()
        term.step('warn', 'Some workspaces were not refreshed; they keep the files they last indexed',
                  detail='; '.join(f'{names.get(key, key)}: {_UNREFRESHED.get(value, value)}'
                                   for key, value in status.unavailable.items()),
                  stream=sys.stderr)
        term.fix_hint('daecore status', stream=sys.stderr)


# Why a workspace kept the files it last indexed, by the build's outcome for it.
_UNREFRESHED = {'unavailable': 'its folder could not be reached', 'root unlisted': 'its folder could not be listed'}


def _workspace_names() -> dict[str, str]:
    """Each workspace's name as screens show it, by its id; empty when the registry cannot be read."""
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import display_label

    try:
        registry = load_registry()
    except Exception:  # noqa: BLE001 - a warning never fails over the names it adds
        return {}
    return {entry.workspace_id: display_label(entry, registry) for entry in registry.workspaces}



def build_receipt(result: dict) -> int:
    """Render a plain-language receipt for corpus and vector work."""
    chunk_count = int(result.get('chunk_count', 0) or 0)
    mode = str(result.get('mode') or 'full')
    mode_label = {
        'full': 'full source refresh',
        'cold': 'cold source refresh',
        'scoped': 'workspace source refresh',
    }.get(mode, mode.replace('-', ' ') + ' refresh')
    term.step(
        'ok',
        'Corpus',
        detail=f"{term.count(chunk_count, 'passage')} indexed · {mode_label}",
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
        'Vectors',
        detail=f'{reused_text}; {embedded} newly generated',
        stream=sys.stdout,
    )
    return chunk_count



def verified_receipt(
    flow,
    *,
    chunk_count: int,
    restart_failed: bool,
    status: PublicationStatus,
    finish: bool,
) -> None:
    """Report the published index as verified, and close the flow when the command owns it."""
    flow.stage(
        'verify',
        'Verifying refresh receipt',
        detail=f'indexed {term.count(chunk_count, "passage")}',
    )
    if finish:
        flow.finish(
            (
                'ready'
                if chunk_count > 0 and refresh_exit(status, restart_failed=restart_failed) == exit_codes.OK
                else 'partial'
            ),
            detail=(
                f'indexed {term.count(chunk_count, "passage")}'
                + ('; Daecore restart deferred' if restart_failed else '')
                + (
                    '; memories left out of the index'
                    if status.memory_degraded
                    else ''
                )
                + (
                    '; switching to the new index did not finish'
                    if status.incomplete
                    else ''
                )
            ),
        )


def publication_outcome(complete, note):
    if not complete:
        term.step(
            'fail',
            'The interrupted refresh could not be finished',
            detail=note,
            stream=sys.stderr,
        )
        term.fix_hint('daecore refresh --all', stream=sys.stderr)
        return exit_codes.DRIFT, note
    # A durable receipt, not a routine progress line: this is the only record an
    # operator gets that the previous refresh never finished publishing.
    term.step(
        'ok',
        'Finished the refresh that was interrupted',
        detail=note,
        persistent=True,
        stream=sys.stdout,
    )
    return exit_codes.OK, note



def residency_refusal(exc) -> int:
    """Neutral refusal when a LIVE build reports it needs the offline path.

    ``str(exc)`` is the residency decision's neutral one-sentence reason (no raw
    hardware telemetry, no private paths), safe to show an operator verbatim. No
    fence is entered from this live scope; a rerun re-resolves residency and
    enters offline maintenance automatically. That is a real remedy even at the
    processor-only host-memory floor: the fence stops the daemon and re-probes,
    so the rerun measures a host this one could not.
    """
    # Running it again stops Daecore for the refresh, which measures memory this run could not.
    term.step(
        'fail',
        'This refresh needs Daecore stopped',
        detail=f'{exc} Running it again stops Daecore while it works.',
        stream=sys.stderr,
    )
    term.fix_hint('daecore refresh', stream=sys.stderr)
    return exit_codes.FAILED



def announce_build_wait(budget):
    term.step(
        'info', 'Index busy',
        detail=(
            'an automatic update is running; asked it to pause at its next save point, '
            f'waiting up to {int(budget)}s'
        ),
        stream=sys.stderr,
    )



def no_workspace_registered(*, stream) -> None:
    """Render the empty-registry precondition shared by refresh paths."""
    term.step('fail', 'No workspace registered', stream=stream)
    term.fix_hint('daecore add <path>', stream=stream)
