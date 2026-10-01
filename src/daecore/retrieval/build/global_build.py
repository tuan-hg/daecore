"""The full rebuild of the global index."""
from __future__ import annotations

import dataclasses
import sys
import time
from collections.abc import Callable
from pathlib import Path

from daecore import envconf, term
from daecore.config import Config
from daecore.inference import residency
from daecore.retrieval import embedders, freshness, workspace_resolution
from daecore.retrieval.build import discovery, facets
from daecore.retrieval.build import publication as build_publication
from daecore.retrieval.build import residency as build_residency
from daecore.storage.index import connections, metadata, model_policy

LAST_INDEX_DURATION_MS_META = 'last_index_duration_ms'


def build_index(config: Config) -> dict:
    """Full corpus rebuild — the single convenience entry point.

    Thin wrapper over the SOLE build core (`build_global_index`): loads the
    workspace registry and rebuilds every registered workspace into the shared
    index. A single-repo user is the N=1 degenerate case (one absorbed
    workspace), so there is no separate single-repo build path.

    The build core owns atomicity (temp-build + atomic swap, strictly safer than
    the old in-place snapshot/restore — the live index is never touched until the
    swap) and the empty-rebuild guard (`DAECORE_ALLOW_EMPTY_REBUILD=1` relaxes
    it).

    Raises if no workspace has been absorbed yet — `daecore absorb` (or the
    confirm-gated `daecore install`) is the deliberate intake that registers the
    first workspace. In steady state this is unreachable: an index exists only
    after an absorb, so any caller holding a populated index already has a
    registry.
    """
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    if registry is None or not registry.workspaces:
        raise discovery.EmptyRebuildError(
            "no workspace registered — nothing to build. Run `daecore absorb` "
            "here first (or `daecore install`) to intake this repo as a "
            "workspace; `daecore refresh` then rebuilds the shared index."
        )
    result = build_global_index(config, registry)
    return result


def _discard_generation(target: Path) -> None:
    """Best-effort removal of an uncommitted generation file + its sidecars."""
    for f in (target, Path(str(target) + '-wal'), Path(str(target) + '-shm')):
        try:
            f.unlink()
        except OSError:
            pass


def _journal_full_build_query_withdrawals(
    *,
    serving: str | Path,
    target: str | Path,
    encryption_key: bytes | None,
) -> set[str]:
    """Carry pending work and journal the full-build corpus difference.

    This runs before the pointer flip.  The full build already paid for a
    complete corpus walk, so comparing exact identities here adds no scan to
    ordinary foreground mutation.  The target transaction is the durable
    handoff; the canonical memory store is never opened by the indexer.
    """
    from daecore.memory.projection_outbox import (
        carry_query_result_withdrawals,
        enqueue_query_result_withdrawals,
    )

    target_conn = connections.open_db(target, encryption_key=encryption_key)
    serving_conn = None
    try:
        serving_path = Path(serving)
        if serving_path.exists():
            serving_conn = connections.open_db_readonly(
                serving_path,
                encryption_key=encryption_key,
                allow_wal=True,
                metadata_only=True,
            )
            carry_query_result_withdrawals(target_conn, serving_conn)
            previous_ids = {
                str(row['id'])
                for row in serving_conn.execute(
                    'SELECT id FROM chunks WHERE memory_id IS NULL'
                ).fetchall()
            }
        else:
            previous_ids = set()
        current_ids = {
            str(row['id'])
            for row in target_conn.execute(
                'SELECT id FROM chunks WHERE memory_id IS NULL'
            ).fetchall()
        }
        withdrawn_ids = previous_ids - current_ids
        enqueue_query_result_withdrawals(target_conn, withdrawn_ids)
        target_conn.commit()
        target_conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        return withdrawn_ids
    except BaseException:
        target_conn.rollback()
        raise
    finally:
        if serving_conn is not None:
            serving_conn.close()
        target_conn.close()


def build_global_index(
    config: Config,
    registry,
    *,
    cold: bool = False,
    persist_workspace_availability: bool = True,
    workspace_config_overrides: dict[str, Config | None] | None = None,
    workspace_source_preimages: (
        dict[str, tuple[tuple[Path, str], ...]] | None
    ) = None,
    precommit_validator: Callable[[Path], None] | None = None,
    generation_activator: (
        Callable[..., object] | None
    ) = None,
    target_encryption_key: bytes | None = None,
    yield_to_manual_priority: bool = False,
) -> dict:
    """Build and publish one global generation under the lifecycle lease.

    Duration is stamped HERE, at the sole build core, so every caller
    (`daecore refresh`, `absorb`, the wrapper `build_index`) records it —
    stamping only in a wrapper left generational builds without the meta and
    `reports stats` showing an unknown build time. Stamped on full publication
    only: a withheld publication keeps the previous successful duration.
    """
    from daecore.storage.index import generations as gens

    config = discovery._pin_build_authority_revision(config, registry)
    started = time.perf_counter()
    with gens.generation_lease(config.index_path):
        result = _build_global_index_leased(
            config,
            registry,
            cold=cold,
            persist_workspace_availability=persist_workspace_availability,
            workspace_config_overrides=workspace_config_overrides,
            workspace_source_preimages=workspace_source_preimages,
            precommit_validator=precommit_validator,
            generation_activator=generation_activator,
            target_encryption_key=target_encryption_key,
            yield_to_manual_priority=yield_to_manual_priority,
        )
    if 'publication_incomplete' not in result:
        duration_ms = (time.perf_counter() - started) * 1000
        result[LAST_INDEX_DURATION_MS_META] = duration_ms
        _record_last_index_duration(str(config.index_path), duration_ms)
        build_publication._clear_corpus_watcher_pause()
    return result


def _resolve_rebuild_source(index_path: str | Path) -> tuple[Path, bool]:
    """Resolve the served source for a rebuild and expose pointer repair state.

    Reads must fail closed when generations are activated but the pointer is
    unusable. Rebuilds are the recovery path, so they substitute the logical
    base while carrying an explicit flag that routing code uses to force the
    global repair path.
    """
    from daecore.storage.index import pointer

    base = Path(index_path)
    try:
        return pointer.resolve_index_path(base), False
    except pointer.GenerationActivationError:
        return base, True


def _served_rebuild_nonce(index_path: str | Path) -> str | None:
    """The current generation's narrow-gap mutation token, read-only.

    Reads the committed WAL snapshot because the served generation is live: a
    running daemon holds an uncheckpointed WAL almost continuously, and the
    forensic default would refuse the read outright. The snapshot is also the
    only value worth comparing. The paired check in `daemon.activation`
    re-reads this nonce after the daemon stops and its WAL is folded into the
    main file, so a pre-WAL read here would hand that check a stale token and
    fail a healthy transition as a source that changed underneath it.
    """
    connection = connections.open_db_readonly(index_path, allow_wal=True)
    try:
        return metadata.get_meta(connection, 'rebuild_nonce')
    finally:
        connection.close()


def _build_global_index_leased(
    config: Config,
    registry,
    *,
    cold: bool = False,
    persist_workspace_availability: bool = True,
    workspace_config_overrides: dict[str, Config | None] | None = None,
    workspace_source_preimages: (
        dict[str, tuple[tuple[Path, str], ...]] | None
    ) = None,
    precommit_validator: Callable[[Path], None] | None = None,
    generation_activator: (
        Callable[..., object] | None
    ) = None,
    target_encryption_key: bytes | None = None,
    yield_to_manual_priority: bool = False,
) -> dict:
    """Atomic global rebuild from the registry. Used by `daecore absorb` /
    `daecore refresh`.

    Builds a fresh GENERATION file side-by-side, refuses to install a 0-chunk
    result over a populated index, verifies the artifact with PRAGMA
    quick_check, then installs it with one atomic pointer flip
    (`storage.index.generations`).
    The serving index file is never renamed over or mutated, so a live daemon
    — a legitimate concurrent writer via its watcher and memory-outbox
    projections — can keep serving its open generation through the entire
    build; distinct generation filenames give each database its own WAL/SHM
    sidecars, which kills the swap-under-stale-sidecars corruption observed
    2026-07-07. A FULL rebuild reconstructs every registered workspace, so a
    previously-absorbed workspace can never be silently dropped.
    Explicit cold mode retires any resumable candidate and recomputes every
    classifier facet, corpus vector, and memory vector. It still reads the
    serving generation for source-loss guards and stable projection identity.
    `DAECORE_ALLOW_EMPTY_REBUILD=1` forces an empty install.

    Publication continues past the flip: the served generation is reconciled
    once more and attested complete, all under this build's generation lease.
    When that completion is withheld the result carries the single key
    `publication_incomplete` — the neutral reason string — which callers map to
    a non-success exit or a recorded event. Its ABSENCE is the success signal,
    so a caller that never learned about it cannot report a failure as a pass;
    the durable record of a completed publication is the generation's own
    publication phase and evidence, not this dict.
    """
    # Key-provisioning order: settle the home's master key BEFORE the first
    # index open. On a fresh home this mints the single master under the
    # store's provisioning rules; the get-only index-key resolution then
    # derives from that same master instead of caching a machine-derived
    # fallback that the mid-build store bootstrap would immediately orphan.
    from daecore.memory.store import ensure_master_key_provisioned
    from daecore.storage.index import generations as gens
    ensure_master_key_provisioned(config)

    src_path = Path(config.index_path)
    serving, _pointer_repair_required = _resolve_rebuild_source(src_path)
    allow_empty = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))
    residency_decision, classifier_providers, embed_lease = _plan_build_residency(
        config, serving, cold=cold,
    )
    # The prior best throughput under this build's stack, read BEFORE the build
    # overwrites it — a fresh candidate always folds best==last, so a healthy run
    # can only be told from a regression against the pre-build baseline.
    prior_ingest_perf = build_residency._read_ingest_perf_record(serving)

    resolved_workspace_configs: dict[str, Config] = {}
    try:
        from daecore.retrieval.build.capture import start_hint_capture
        from daecore.retrieval.build.metrics import BuildMetrics
        from daecore.retrieval.build.pipeline import run_candidate_pipeline

        build_metrics = BuildMetrics()
        admit_started = time.perf_counter()
        registry, prepared, skipped, unavailable = _prepare_workspaces(
            config,
            registry,
            cold=cold,
            allow_empty=allow_empty,
            persist_workspace_availability=persist_workspace_availability,
            workspace_config_overrides=workspace_config_overrides,
            workspace_source_preimages=workspace_source_preimages,
            embed_lease=embed_lease,
            classifier_providers=classifier_providers,
            resolved_workspace_configs=resolved_workspace_configs,
        )
        build_metrics.add_stage("admit", time.perf_counter() - admit_started)
        admit_started = time.perf_counter()
        sealed = _seal_build_contract(config, prepared, embed_lease)
        build_metrics.add_stage("admit", time.perf_counter() - admit_started)

        acquisition, assessment = _acquire_candidate(
            src_path,
            cold=cold,
            contract=sealed.contract,
            source_revision=sealed.source_revision,
            target_encryption_key=target_encryption_key,
            build_metrics=build_metrics,
        )
        target = acquisition.target
        build_metrics.candidate_adopted = acquisition.adopted
        build_metrics.quarantined_files = len(acquisition.quarantined)
        compatibility = (
            assessment.compatibility if acquisition.adopted and assessment else None
        )

        def _empty_rebuild_guard(chunk_count: int) -> None:
            _refuse_empty_publication(
                chunk_count,
                serving=serving,
                allow_empty=allow_empty,
                unavailable=unavailable,
                target=target,
            )

        # File-system hints are captured from here — after the candidate target
        # is owned — so events observed during the build are available as replay
        # and liveness evidence. They never decide what is read or published.
        hint_session = start_hint_capture(item.config for item in prepared)
        try:
            result = run_candidate_pipeline(
                config,
                workspaces=tuple(prepared),
                candidate_path=target,
                serving_path=serving if serving.exists() else None,
                contract=sealed.contract,
                source_revision=sealed.source_revision,
                compatibility=compatibility,
                finalized_candidate=bool(
                    acquisition.adopted and assessment and assessment.finalized
                ),
                # Reconciliation below needs the sealed source revision to
                # compare against, and moves the corpus rows a receipt would
                # hash; the candidate is finalized once it has settled.
                finalize=False,
                target_encryption_key=target_encryption_key,
                embedder=embed_lease,
                classifier=sealed.classifier,
                metrics=build_metrics,
                decision=residency_decision,
                geometry=sealed.geometry,
                reuse_inference_artifacts=not cold,
                yield_to_manual_priority=yield_to_manual_priority,
            )
            result['skipped'] = skipped
            result['unavailable_workspaces'] = unavailable
            result['mode'] = 'cold' if cold else 'full'

            _empty_rebuild_guard(result.get('chunk_count', 0))

            with build_metrics.measure("verify"):
                reconcile_outcome = build_publication._reconcile_candidate_before_flip(
                    config,
                    target=target,
                    prepared=prepared,
                    resolved_workspace_configs=resolved_workspace_configs,
                    session=hint_session,
                    target_encryption_key=target_encryption_key,
                    result=result,
                    # The same operator override the empty-rebuild guard reads:
                    # without it a workspace root that vanished mid-build fails
                    # the capture closed instead of applying as deletions.
                    allow_empty=allow_empty,
                )

            if (
                reconcile_outcome.applied_created
                or reconcile_outcome.applied_changed
                or reconcile_outcome.applied_deleted
            ):
                # Reconciliation can remove the last chunk of every workspace, so
                # the destructive-publish refusal is re-evaluated on what will
                # actually be published rather than on the pre-reconcile candidate.
                _empty_rebuild_guard(result.get('chunk_count', 0))

            _journal_full_build_query_withdrawals(
                serving=serving,
                target=target,
                encryption_key=target_encryption_key,
            )

            with build_metrics.measure("verify"):
                config_withheld = _verify_before_commit(
                    config,
                    registry,
                    target,
                    sealed,
                    resolved_workspace_configs=resolved_workspace_configs,
                    workspace_source_preimages=workspace_source_preimages,
                    precommit_validator=precommit_validator,
                )
                if config_withheld is not None:
                    # The candidate stays on disk exactly like a pre-flip
                    # interruption: its committed rows and vectors are the
                    # next build's reusable work, and that build resolves
                    # under the advanced configuration revision.
                    result['publication_incomplete'] = config_withheld
                    return result
            with build_metrics.measure("commit"):
                pointer = _activate_generation(
                    src_path,
                    target,
                    generation_activator=generation_activator,
                    target_encryption_key=target_encryption_key,
                )
            from daecore.testing.crashpoints import crashpoint

            crashpoint('post-flip-before-reconcile')
            _drop_finalized_build_receipt(target, target_encryption_key)

            # Publication is not finished at the flip. Still under this build's
            # generation lease, and with the same capture session covering the
            # window, the served generation is reconciled against a fresh
            # complete inventory and only then attested complete. A failure here
            # is REPORTED, never rolled back: the served generation is strictly
            # fresher than the one it replaced.
            with build_metrics.measure("verify"):
                publication = build_publication._complete_publication_after_flip(
                    config,
                    served=pointer.path,
                    generation=pointer.generation,
                    configs=[item.config for item in prepared],
                    resolved_workspace_configs=resolved_workspace_configs,
                    session=hint_session,
                    target_encryption_key=target_encryption_key,
                    # Same authorization the pre-flip guard above runs on: a
                    # post-flip reconcile may not wipe what a pre-flip build
                    # would have been refused for producing.
                    allow_empty=allow_empty,
                    result=result,
                )
            if not publication.complete:
                result['publication_incomplete'] = publication.reason
        finally:
            hint_session.close()
        # A build that ran coresident (auto, not an operator override) and whose
        # throughput did not regress is empirical proof this host sustains both
        # models at once — persist it so a later constrained/unknown-total build
        # can trust coresidency. Never written after sequential/CPU/override.
        if (
            residency_decision.mode is residency.ResidencyMode.CORESIDENT
            and residency_decision.override is None
        ):
            build_residency._maybe_write_residency_profile(
                config,
                sealed.classifier,
                measured=result.get('ingest_perf_last') or {},
                prior_perf=prior_ingest_perf,
            )
        with build_metrics.measure("prune"):
            gens.prune_generations(src_path)
        result['metrics'] = build_metrics.as_dict()
        if ('publication_incomplete' not in result and config.authority_geometry_hash is not None
                and persist_workspace_availability):
            from daecore.workspace.availability import mark_caught_up

            for item in prepared:
                if not mark_caught_up(item.entry):
                    result.setdefault('unavailable_workspaces', {})[item.entry.workspace_id] = (
                        'availability changed after publication; catch-up remains pending'
                    )
        return result
    finally:
        embed_lease.release()
        for pcfg in resolved_workspace_configs.values():
            discovery._release_discovery_content_snapshot(pcfg)


def _plan_build_residency(config: Config, serving: Path, *, cold: bool):
    """The residency decision, the classifier's providers under it, and the build's embedder lease.

    The residency gate runs BEFORE any workspace resolution so the admission Stage-3
    embedder can never load ahead of a decision that would forbid it. COLD when
    no populated index serves this root yet, else FULL; both escalate the same
    way (decide() branches only DELTA out of escalation eligibility).
    """
    build_class = (
        residency.BuildClass.COLD
        if cold or not _existing_index_is_populated(str(serving))
        else residency.BuildClass.FULL
    )
    embedder_providers = embedders.embed_providers_for_model(
        getattr(config, 'embedder_model', None) or model_policy.EMBED_MODEL,
    )
    residency_decision = build_residency._residency_gate(
        config,
        build_class,
        embedder_providers=embedder_providers,
    )
    classifier_providers = (
        ["CPUExecutionProvider"]
        if residency_decision.mode
        is residency.ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER
        else None
    )
    embed_lease = embedders._BuildEmbedderLease(
        model_id=config.embedder_model,
        providers=embedder_providers,
        cpu_batch_cap=(
            residency.CPU_EMBEDDER_CONSTRAINED_BATCH
            if residency_decision.rule == residency.CPU_CONSTRAINED_RULE
            else None
        ),
    )
    return residency_decision, classifier_providers, embed_lease


def _prepare_workspaces(
    config: Config,
    registry,
    *,
    cold: bool,
    allow_empty: bool,
    persist_workspace_availability: bool,
    workspace_config_overrides: dict[str, Config | None] | None,
    workspace_source_preimages: dict[str, tuple[tuple[Path, str], ...]] | None,
    embed_lease,
    classifier_providers,
    resolved_workspace_configs: dict[str, Config],
):
    """Resolve, admit and freeze every enabled workspace for the build.

    Returns the registry (availability may replace it), the prepared workspaces, the workspaces skipped, and
    the unavailable ones with their reasons. Each resolved config is registered in
    ``resolved_workspace_configs`` as soon as it exists, so the caller's release sees every snapshot store
    even when preparation raises midway.
    """
    from daecore.retrieval.build.pipeline import PreparedWorkspace

    prepared: list[PreparedWorkspace] = []
    skipped: list[str] = []
    disabled_entries = registry.disabled_workspaces()
    if disabled_entries:
        term.step(
            'skip',
            'disabled workspaces excluded',
            detail=(
                f"{len(disabled_entries)} workspace(s) stay out of this "
                "build: "
                + ", ".join(e.display_name for e in disabled_entries)
                + "; re-enable with `daecore enable <workspace>`"
            ),
            stream=sys.stderr,
        )
        if not registry.enabled_workspaces():
            # A registry whose every workspace is disabled must not
            # publish: the zero-membership build below would replace the
            # served generation with an empty one. (A registry with zero
            # REGISTERED workspaces keeps its existing semantics — the
            # empty-install paths pin them.)
            raise discovery.EmptyRebuildError(
                "every registered workspace is disabled — refusing to "
                "publish an empty index. Re-enable one with "
                "`daecore enable <workspace>`."
            )
    unavailable = {}
    if config.authority_geometry_hash is not None:
        from daecore.workspace.availability import prepare_refresh

        registry, unavailable = prepare_refresh(registry, persist=persist_workspace_availability)
    for entry in registry.enabled_workspaces():
        if entry.workspace_id in unavailable:
            continue
        if (workspace_config_overrides is not None
                and entry.workspace_id in workspace_config_overrides
                and workspace_config_overrides[entry.workspace_id] is None):
            unavailable[entry.workspace_id] = 'unavailable when sources were approved'
            continue
        pcfg = (
            workspace_config_overrides.get(entry.workspace_id)
            if workspace_config_overrides is not None
            else None
        )
        if pcfg is None:
            # --cold re-derives EVERYTHING from scratch, admission
            # verdicts included: the flag's contract is a trust-nothing
            # rebuild, so it must not read the decision cache even though
            # re-scoring identical content is expensive (Stage-3 runs
            # deliberate batch-1 CPU forwards for determinism).
            pcfg = workspace_resolution.resolve_workspace_config(
                entry,
                embedder_model=config.embedder_model,
                embed_for_admission=True,
                scope_label='all workspaces',
                reuse_admission_decisions=not cold,
                embed_lease=embed_lease,
            )
        if pcfg is None:
            skipped.append(entry.workspace_id)
            continue
        # Register for the finally-release IMMEDIATELY: the identity check,
        # snapshot admission, and source-plan freeze below can all raise
        # while pcfg's discovery_content_snapshot_store is already live —
        # an unregistered raise would leak its transient on-disk copies on
        # every retried build. Re-registered after each transform so the
        # release always sees the current store.
        resolved_workspace_configs[entry.workspace_id] = pcfg
        configured_workspace_id = str(pcfg.workspace_id or "")
        if configured_workspace_id and configured_workspace_id != entry.workspace_id:
            raise ValueError(
                "workspace config identity does not match its registry entry"
            )
        if not configured_workspace_id:
            pcfg = dataclasses.replace(
                pcfg,
                workspace_id=entry.workspace_id,
            )
            resolved_workspace_configs[entry.workspace_id] = pcfg
        discovery._require_complete_discovery_snapshot(pcfg)
        if pcfg.discovery_content_snapshot_store is None:
            from daecore.admission.discovery import DiscoveryContentSnapshotStore

            pcfg = dataclasses.replace(
                pcfg,
                discovery_content_snapshot_store=DiscoveryContentSnapshotStore(),
            )
            resolved_workspace_configs[entry.workspace_id] = pcfg
        pcfg = discovery._freeze_build_source_plan(pcfg)
        resolved_workspace_configs[entry.workspace_id] = pcfg
        expected_preimages = (
            workspace_source_preimages.get(entry.workspace_id)
            if workspace_source_preimages is not None
            else None
        )
        discovery._validate_source_preimages(expected_preimages)
        prepared.append(PreparedWorkspace(
            entry=entry,
            config=pcfg,
            classifier=facets._load_ingest_classifier(
                pcfg, providers=classifier_providers,
            ),
        ))
    # Admission uses a deterministic CPU-only session shared across the
    # workspace loop. Drop it before any dense-provider session can be
    # constructed by the pipeline.
    embed_lease.release_admission()
    if skipped and not allow_empty:
        raise discovery.EmptyRebuildError(
            "registered workspace(s) could not be resolved completely; "
            "refusing to publish an index that would remove their content: "
            f"{skipped}. Restore the workspace roots or set "
            "DAECORE_ALLOW_EMPTY_REBUILD=1 to authorize destructive removal."
        )
    if skipped:
        term.step(
            'warn',
            'registered workspaces skipped',
            detail=(
                f'{len(skipped)} missing or unbuildable workspace(s): {skipped}'
            ),
            stream=sys.stderr,
        )
    if unavailable:
        term.step('skip', 'unavailable workspace roots excluded',
                  detail='; '.join(f'{key} ({registry.get(key).root_path}): {reason}' for key, reason in unavailable.items()),
                  stream=sys.stderr)
    return registry, prepared, skipped, unavailable


@dataclasses.dataclass(frozen=True)
class _SealedContract:
    """What the candidate is built against, and how to recompute the contract before the flip."""

    geometry: object
    classifier: object
    source_revision: object
    contract: object
    current: Callable[[], object]


def _seal_build_contract(config: Config, prepared, embed_lease) -> _SealedContract:
    """Stage the embedder bundle and seal the semantic contract the candidate is built against."""
    from daecore.retrieval.build.identity import (
        passage_geometry_for_config,
        resolved_config_sha256_from_configs,
        select_build_classifier,
        semantic_contract_for_build,
        source_revision_from_configs,
        stage_embedder_bundle,
    )

    # Stage exact bundle bytes before sealing the contract without paying
    # inference-session construction. The pipeline constructs the model
    # lazily only when a corpus or memory vector is actually missing.
    embedder_bundle = stage_embedder_bundle(config.embedder_model) if prepared else None
    geometry = (
        passage_geometry_for_config(
            config,
            embedder_bundle_path=embedder_bundle,
        )
        if prepared
        else None
    )
    classifier = select_build_classifier(item.classifier for item in prepared)
    source_revision = source_revision_from_configs(
        item.config for item in prepared
    )
    def _current_semantic_contract():
        return semantic_contract_for_build(
            config,
            resolved_config_sha256=resolved_config_sha256_from_configs(
                item.config for item in prepared
            ),
            classifier=classifier,
            encrypted_index=True,
            embedder_bundle_path=embedder_bundle,
            passage_counter_sha256=(
                geometry.counter.identity if geometry is not None else "0" * 64
            ),
            passage_total_tokens=(geometry.max_total_tokens if geometry is not None else 1),
        )

    contract = _current_semantic_contract()
    # Both build-local sessions are created from `config.embedder_model`
    # before the contract exists. Assert the sealed dense contract retains
    # that model identity.
    assert contract.embedder_model == embed_lease.model_id
    return _SealedContract(
        geometry=geometry,
        classifier=classifier,
        source_revision=source_revision,
        contract=contract,
        current=_current_semantic_contract,
    )


def _acquire_candidate(
    src_path: Path,
    *,
    cold: bool,
    contract,
    source_revision,
    target_encryption_key: bytes | None,
    build_metrics,
):
    """Adopt a resumable candidate generation or begin a fresh one; cold mode quarantines the candidate.

    Returns the acquisition and, when a candidate was probed, its assessment.
    """
    from daecore.retrieval.build.candidate import assess_candidate
    from daecore.storage.index import generations as gens

    assessment = None

    def _probe(candidate: Path) -> bool:
        nonlocal assessment
        assessment = assess_candidate(
            candidate,
            expected_contract=contract,
            expected_source_revision=source_revision,
            encryption_key=target_encryption_key,
        )
        return assessment.resumable

    with build_metrics.measure("verify"):
        if cold:
            quarantined = gens.quarantine_next_generation_candidate(src_path)
            acquisition = gens.CandidateAdoption(
                target=gens.begin_generation(src_path),
                adopted=False,
                quarantined=quarantined,
            )
        else:
            acquisition = gens.adopt_or_begin_generation(
                src_path,
                adopt_probe=_probe,
            )
    return acquisition, assessment


def _refuse_empty_publication(
    chunk_count: int,
    *,
    serving: Path,
    allow_empty: bool,
    unavailable: dict,
    target: Path,
) -> None:
    """Refuse to publish an empty candidate over a populated index, discarding the candidate."""
    if (
        chunk_count == 0
        and _existing_index_is_populated(str(serving))
        and not allow_empty
    ):
        # Root exclusions authorize only their own corpus withdrawal.
        # A healthy workspace becoming empty, or losing memory rows,
        # still triggers the original destructive-publication guard.
        if unavailable:
            prior = connections.open_db_readonly(str(serving), allow_wal=True)
            try:
                owners = prior.execute(
                    'SELECT DISTINCT workspace_id, memory_id IS NOT NULL FROM chunks'
                ).fetchall()
            finally:
                prior.close()
            if all(not memory and owner in unavailable for owner, memory in owners):
                return
        _discard_generation(target)
        raise discovery.EmptyRebuildError(
            "global rebuild produced 0 chunks across all registered "
            "workspaces but the existing index is non-empty — refusing to "
            "wipe it. Check the registered workspace roots for "
            "moved/empty repos. Set DAECORE_ALLOW_EMPTY_REBUILD=1 to force."
        )


def _verify_before_commit(
    config: Config,
    registry,
    target: Path,
    sealed: _SealedContract,
    *,
    resolved_workspace_configs: dict[str, Config],
    workspace_source_preimages: dict[str, tuple[tuple[Path, str], ...]] | None,
    precommit_validator: Callable[[Path], None] | None,
) -> str | None:
    """Recheck the candidate's inputs just before the flip.

    Returns the reason the configuration revision withholds publication, or None when the flip may go ahead.
    """
    from daecore.retrieval.build.identity import BuildIdentityError

    if workspace_source_preimages is not None:
        for preimages in workspace_source_preimages.values():
            discovery._validate_source_preimages(preimages)
    drift_notes: list[str] = []
    for entry in registry.enabled_workspaces():
        pcfg = resolved_workspace_configs.get(entry.workspace_id)
        if pcfg is not None:
            drift_notes += freshness._publication_drift_notes(
                pcfg,
                inventory=discovery._workspace_discovery_eligible(pcfg),
            )
    freshness._report_publication_drift(drift_notes)
    if precommit_validator is not None:
        precommit_validator(target)
    if sealed.current().sha256 != sealed.contract.sha256:
        raise BuildIdentityError(
            "build semantic inputs changed after candidate admission; "
            "retry the refresh against one stable artifact set"
        )
    return discovery._config_revision_gate(
        list(resolved_workspace_configs.values()),
        root_config=config,
        registry=registry,
    )


def _activate_generation(
    src_path: Path,
    target: Path,
    *,
    generation_activator: Callable[..., object] | None,
    target_encryption_key: bytes | None,
):
    """Flip the pointer to the candidate, through the caller's activator when one is given."""
    from daecore.storage.index import generations as gens

    if generation_activator is None:
        return gens.commit_generation(
            src_path,
            target,
            encryption_key=target_encryption_key,
        )  # quick_check + atomic pointer flip
    return generation_activator(
        src_path,
        target,
        target_encryption_key,
        expected_source_rebuild_nonce=(
            _served_rebuild_nonce(src_path)
        ),
    )


def _drop_finalized_build_receipt(target: Path, target_encryption_key: bytes | None) -> None:
    """Clear the finalized build receipt from the published generation; a failure only defers it."""
    try:
        from daecore.retrieval.build.state import (
            clear_finalized_build_receipt,
        )

        published = connections.open_db(
            target,
            encryption_key=target_encryption_key,
        )
        try:
            clear_finalized_build_receipt(published)
            published.commit()
            published.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            published.close()
    except Exception as exc:  # noqa: BLE001 - compact receipt is inert
        term.step(
            'warn',
            'build receipt cleanup deferred',
            detail=str(exc),
            stream=sys.stderr,
        )


def _record_last_index_duration(db_path: str, duration_ms: float) -> None:
    """Persist the last successful full-index duration as index metadata."""

    try:
        conn = connections.open_db(db_path)
        try:
            metadata.set_meta(conn, LAST_INDEX_DURATION_MS_META, f'{duration_ms:.3f}')
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 untriaged
        from daecore.term import emit_line
        emit_line(
            f"  WARNING: could not record last index duration: {exc}",
            stream=sys.stderr,
        )


def _existing_index_is_populated(db_path: str) -> bool:
    """RO probe: does an existing index file have ≥1 chunk row?

    The empty-rebuild guard must refuse to replace a populated serving
    generation. Treats corrupt/unreadable as "not populated" so a legitimate
    rebuild can replace a broken file.

    A live WAL is not that condition. The served generation carries one
    whenever a daemon is running, so the read takes the committed WAL
    snapshot; the forensic default would raise, the blanket except below would
    read that as "not populated", and the guard would silently stand down for
    the whole time a daemon is up. The same false answer downgrades a re-embed
    into a full rebuild and picks a COLD build class over FULL.
    """
    p = Path(db_path)
    from daecore.storage.index.generations import index_exists
    from daecore.storage.index.pointer import GenerationActivationError
    try:
        if not index_exists(p):
            return False
    except GenerationActivationError:
        # Activated but pointerless: no generation can be served or read, so
        # for every consumer of this probe the installation holds no usable
        # index. Raising here would wedge the very rebuild that heals the
        # pointer (this probe sits on the build-class and fallback decisions),
        # and a leftover legacy base file is forbidden content that must not
        # count as populated either.
        return False
    try:
        ro_conn = connections.open_db_readonly(db_path, allow_wal=True, metadata_only=True)
        try:
            row = ro_conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'"
            ).fetchone()
            if not row:
                return False
            count = ro_conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
            return count > 0
        finally:
            ro_conn.close()
    except Exception:  # noqa: BLE001 — unreadable/corrupt is intentionally not populated
        return False
