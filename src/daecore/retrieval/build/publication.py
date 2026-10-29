"""Publishing a candidate generation: inventory deltas, reconciliation around the switch,
the memory-store watermark, completion evidence, and interrupted-publication recovery."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

from daecore import envconf, file_probe, term
from daecore.config import Config
from daecore.retrieval import delta, workspace_resolution
from daecore.retrieval.build import discovery
from daecore.retrieval.build import ingest as build_ingest
from daecore.storage.index import connections, profiles


def _memory_store_watermark(config: Config) -> dict:
    """Observe the memory store's projection watermark as publication evidence.

    Strictly an observation: the corpus reconcile never consumes, acknowledges,
    or clears a canonical projection obligation — those belong to the projection
    worker alone. A store that cannot report identity records absent evidence
    rather than failing a build.
    """
    try:
        from daecore.memory.store import MemoryStore

        # Publication evidence is a read.  A corpus-only installation must not
        # gain an empty canonical memory store merely because a build recorded
        # its completion watermark.
        store = MemoryStore(config, create=False)
        try:
            snapshot = store.read_identity_snapshot()
        finally:
            # Close the observation handle: an open store.enc blocks file
            # replacement (restore/import) for the rest of this process on
            # Windows.
            store.close()
    except Exception as exc:  # noqa: BLE001 - evidence is never a gate
        return {'unavailable': term.reason(exc)}
    return {
        key: snapshot.get(key)
        for key in (
            'record_count',
            'projection_outbox_count',
            'projection_outbox_max_seq',
            'schema_version',
            'semantic_sha256',
        )
    }


def _generation_number(path: Path) -> int:
    """The generation number a candidate/served file is named for.

    The publication attestation is bound to this number, so it is read from the
    one place that cannot drift from what the pointer will name: the filename
    the flip installs.
    """
    head, separator, tail = Path(path).name.rpartition('.gen-')
    if not (separator and head and tail.isdigit()):
        raise ValueError(f'{path} is not an index generation file')
    return int(tail)


def _apply_inventory_delta(
    pcfg: Config,
    item,
    *,
    index_path: Path,
    admission_state: dict[str, Config] | None = None,
):
    """Apply one reconcile delta pinned to *index_path*; report what landed.

    The parser reports the digest of the bytes it actually consumed. A live
    reread must still match that capture for this item to settle. A before/after
    path digest alone cannot attest an intervening capture (an ABA swap). The
    freshness watermark is never bumped here: the build already stamped it
    before reading any source, and advancing it per file would claim currency
    for sources this pass never read.
    """
    from daecore.retrieval.build.reconcile import DeltaApplication

    workspace_id = str(getattr(item, "workspace_id", "") or "")
    effective_config = (
        admission_state.get(workspace_id, pcfg)
        if admission_state is not None
        else pcfg
    )
    normalized = str(item.normalized_path)
    if normalized.startswith('@absolute:'):
        raise ValueError('external source identities are outside the authorized workspace')
    abs_path = Path(effective_config.repo_root) / normalized
    delta_config = effective_config
    refresh_discovered_admission = False
    if file_probe.path_is_file(abs_path):
        match = delta.matching_source(effective_config, abs_path)
        if match is not None and match[0].origin == "discovered":
            delta_config = build_ingest.reconcile_discovered_admission(
                effective_config,
                match[1],
                present=True,
            )
            refresh_discovered_admission = True
    else:
        previous_source = next(
            (
                source
                for source in effective_config.sources
                if source.name == str(getattr(item, "source_name", "") or "")
            ),
            None,
        )
        if previous_source is not None and previous_source.origin == "discovered":
            delta_config = build_ingest.reconcile_discovered_admission(
                effective_config,
                normalized,
                present=False,
            )
            refresh_discovered_admission = True
    result = delta.delta_update_for_file(
        dataclasses.replace(delta_config, index_path=index_path),
        abs_path,
        bump_watermark=False,
        refresh_discovered_admission=refresh_discovered_admission,
    )
    if admission_state is not None and delta_config is not effective_config:
        admission_state[workspace_id] = delta_config
    after = delta._file_sha256_for_delta(abs_path, root=effective_config.repo_root)
    capture = result.get('parse_outcome') or {}
    consumed = capture.get('input_content_hash')
    return DeltaApplication(
        action=str(result.get('action') or ''),
        content_sha256=consumed if consumed is not None and consumed == after else None,
    )


def _report_drift(drift: str | None) -> None:
    """Name what a full build left to the next sync, as a scoped build does."""
    if drift:
        term.step(
            'warn',
            'Workspace sources changed during indexing',
            detail=f'{drift}; changed files are picked up by the next sync',
            stream=sys.stderr,
        )


def _reconcile_candidate_before_flip(
    config: Config,
    *,
    target: Path,
    prepared,
    resolved_workspace_configs: dict[str, Config],
    session,
    target_encryption_key: bytes | None,
    result: dict,
    allow_empty: bool = False,
    checked_sources=None,
):
    """Converge the built candidate onto current sources, then finalize it.

    Runs after the candidate is built but before any precommit validator or the
    pointer flip, so a source that moved while the build ran is reflected in
    what gets published instead of merely being reported as drift. A
    non-quiescent or unreadable verdict — a workspace root that vanished
    mid-build included — raises and the candidate is left intact for the next
    build to adopt. ``allow_empty`` carries the operator's destructive
    override into the capture, exactly as the post-flip pass threads it.
    """
    from daecore.retrieval.build.reconcile import attest_captured_inventory, reconcile_before_flip
    from daecore.retrieval.build.state import (
        finalize_build_state,
        record_publication_evidence,
    )

    # Carry the reconciled admission receipt into the post-flip pass.  A file
    # can change in both publication windows; starting the second window from
    # the original build receipt would otherwise discard the first window's
    # newly approved fingerprints.
    admission_state = resolved_workspace_configs

    def _apply_delta(item, change_kind: str):
        pcfg = resolved_workspace_configs.get(item.workspace_id)
        if pcfg is None:
            raise ValueError(
                f'reconcile observed workspace {item.workspace_id!r}, which this '
                'build did not resolve'
            )
        # Aim the single-file delta at the UNSERVED candidate: a generation path
        # has no pointer sibling, so it resolves to itself instead of to the
        # served generation, while the storage boundary still derives the
        # encryption key from the logical base. A vanished file takes the same
        # function's file-missing delete path.
        return _apply_inventory_delta(
            pcfg,
            item,
            index_path=target,
            admission_state=admission_state,
        )

    conn = connections.open_db(target, encryption_key=target_encryption_key)
    try:
        outcome = (attest_captured_inventory(conn, checked_sources.inventory(), generation=_generation_number(target))
                   if checked_sources is not None else reconcile_before_flip(
                       conn, [item.config for item in prepared], generation=_generation_number(target),
                       session=session, apply_delta=_apply_delta, allow_empty=allow_empty))
        _report_drift(outcome.drift)
        record_publication_evidence(conn, {
            'source_basis': outcome.source_basis,
            'rounds': outcome.rounds,
            'inventory_sha256': outcome.inventory_sha256,
            'applied_created': outcome.applied_created,
            'applied_changed': outcome.applied_changed,
            'applied_deleted': outcome.applied_deleted,
            'hints_observed': outcome.hints_observed,
            'hint_coverage': outcome.hint_coverage,
            'memory': _memory_store_watermark(config),
        })
        finalize_build_state(conn)
        conn.commit()
        conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        result['chunk_count'] = profiles.get_chunk_count(conn)
        result['workspace_chunks'] = profiles.get_workspace_chunk_counts(conn)
        return outcome
    finally:
        conn.close()


def _post_flip_delta_applier(
    resolved_workspace_configs: dict[str, Config],
    *,
    served: Path,
):
    """Aim single-file deltas at the exact SERVED generation.

    Pinned like the pre-flip applier pins the candidate: a workspace config
    carries its own ``index_path``, and resolving through it could aim the
    delta at a DIFFERENT index (or none at all) while THIS generation is the
    one whose completion the applies must earn. A generation path has no
    pointer sibling, so it resolves to itself, and the storage boundary still
    derives the encryption key from the logical base.
    """
    admission_state = dict(resolved_workspace_configs)

    def _apply_delta(item, change_kind: str):
        pcfg = resolved_workspace_configs.get(item.workspace_id)
        if pcfg is None:
            raise ValueError(
                f'reconcile observed workspace {item.workspace_id!r}, which this '
                'publication did not resolve'
            )
        return _apply_inventory_delta(
            pcfg,
            item,
            index_path=served,
            admission_state=admission_state,
        )

    return _apply_delta


def _publication_completion_evidence(config: Config, outcome) -> dict:
    return {
        'source_basis': outcome.source_basis,
        'complete': outcome.complete,
        'reason': outcome.reason,
        'rounds': outcome.rounds,
        'inventory_sha256': outcome.inventory_sha256,
        'applied_created': outcome.applied_created,
        'applied_changed': outcome.applied_changed,
        'applied_deleted': outcome.applied_deleted,
        'hints_observed': outcome.hints_observed,
        'hint_coverage': outcome.hint_coverage,
        'memory': _memory_store_watermark(config),
    }


def _complete_publication_after_flip(
    config: Config,
    *,
    served: Path,
    generation: int,
    configs,
    resolved_workspace_configs: dict[str, Config],
    session,
    target_encryption_key: bytes | None = None,
    allow_empty: bool = False,
    result: dict | None = None,
    checked_sources=None,
):
    """Reconcile the now-served generation and attest its publication complete.

    Runs under the SAME generation lease the flip ran under: the flip is not the
    end of publication, and releasing the lease at the pointer write would let a
    second builder start from a generation whose completion is still unproven.

    Never unwinds anything on failure — see :func:`reconcile_after_flip`. That
    holds for an unexpected failure too: the pointer has already moved, so every
    error here is reported as a withheld completion rather than raised into a
    caller that could read it as "the build failed" and act on the generation.

    ``allow_empty`` carries the operator's authorization for a reconcile that
    would empty the served generation. Reading the override is this layer's job:
    the reconcile loop is pure, and this is the same env gate the pre-flip
    empty-rebuild guard consults.
    """
    from daecore.retrieval.build.reconcile import (
        PublicationOutcome,
        attest_captured_inventory,
        reconcile_after_flip,
    )
    from daecore.retrieval.build.state import (
        PUBLICATION_COMPLETION_META,
        record_publication_evidence,
    )

    try:
        conn = connections.open_db(served, encryption_key=target_encryption_key)
        try:
            outcome = (attest_captured_inventory(conn, checked_sources.inventory(), generation=generation, after_flip=True)
                       if checked_sources is not None else reconcile_after_flip(
                conn,
                configs,
                generation=generation,
                session=session,
                apply_delta=_post_flip_delta_applier(
                    resolved_workspace_configs, served=served,
                ),
                allow_empty=allow_empty,
            ))
            record_publication_evidence(
                conn,
                _publication_completion_evidence(config, outcome),
                key=PUBLICATION_COMPLETION_META,
            )
            conn.commit()
            _report_drift(outcome.drift)
            if result is not None:
                result['chunk_count'] = profiles.get_chunk_count(conn)
                result['workspace_chunks'] = profiles.get_workspace_chunk_counts(conn)
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - a served generation is never unwound
        return PublicationOutcome(
            complete=False,
            source_basis='captured' if checked_sources is not None else 'live',
            reason=(
                f'publication could not be completed against generation '
                f'{generation}: {term.reason(exc)}'
            ),
        )
    return outcome


def _interrupted_publication_pointer(config: Config):
    """The served generation whose publication never completed, if any.

    One small read of the pointed generation, taken before any build machinery
    is resolved. Any state this cannot interpret — no pointer, an unusable one,
    a generation that carries no attestation of its own — is reported as
    "nothing to recover" so the caller runs the ordinary build it was asked
    for; a full rebuild republishes and heals regardless.
    """
    from daecore.retrieval.build.reconcile import PUBLICATION_COMPLETE
    from daecore.retrieval.build.state import read_earned_publication_state
    from daecore.storage.index import pointer as _pointer

    try:
        pointer = _pointer.read_pointer(Path(config.index_path))
        if pointer is None:
            return None
        conn = connections.open_db_readonly(pointer.path, allow_wal=True, require_current_schema=True, metadata_only=True)
        try:
            state = read_earned_publication_state(
                conn, generation=pointer.generation,
            )
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 - an unreadable probe is not a crash report
        return None
    if state is None or state.phase == PUBLICATION_COMPLETE:
        return None
    return pointer


def complete_interrupted_publication(config: Config, registry):
    """Finish a publication that was interrupted after the pointer flip.

    A generation whose publication never completed is ALREADY SERVED and
    strictly fresher than the one it replaced, so the repair is to finish it —
    hash reconciliation against current sources, then the completion receipt —
    not to build over it. Returns ``None`` when there is nothing to complete
    (the caller then runs its ordinary build), or the
    :class:`PublicationOutcome` of the attempt.

    Workspace configs are reconstructed from the manifest the interrupted build
    persisted, so the fresh inventory is derived from the same source
    membership the attestation describes. A workspace that cannot be resolved
    refuses the whole pass: its files would be absent from the capture and read
    as deletions, and reconciliation would then strip that workspace out of the
    generation it is supposed to be completing.
    """
    from daecore.retrieval.build.capture import HintCaptureSession
    from daecore.retrieval.build.reconcile import PublicationOutcome
    from daecore.storage.index import generations as gens

    if registry is None or not registry.workspaces:
        return None
    if _interrupted_publication_pointer(config) is None:
        return None
    if config.authority_geometry_hash is not None:
        from daecore.workspace.availability import prepare_refresh

        registry, unavailable = prepare_refresh(registry)
        if unavailable:
            # A fresh build can explicitly exclude these roots and earn a new
            # receipt; the interrupted receipt describes different membership.
            return PublicationOutcome(complete=False, requires_rebuild=True,
                                      reason=f'workspace roots are unavailable: {", ".join(unavailable)}; a fresh build must exclude them')

    with gens.generation_lease(Path(config.index_path)):
        # Re-read under the lease: a concurrent builder may have completed the
        # publication, or flipped past it, since the unlocked probe.
        pointer = _interrupted_publication_pointer(config)
        if pointer is None:
            return None

        resolved_workspace_configs: dict[str, Config] = {}
        skipped: list[str] = []
        try:
            for entry in registry.enabled_workspaces():
                pcfg = workspace_resolution.resolve_workspace_config(
                    entry,
                    embedder_model=config.embedder_model,
                    embed_for_admission=True,
                    # The interrupted build pinned this workspace's source set
                    # into the index it published; reusing it keeps the capture
                    # comparable to what the generation attested.
                    manifest_index_path=pointer.path,
                    scope_label='all workspaces',
                )
                if pcfg is None:
                    skipped.append(entry.workspace_id)
                    continue
                if not str(pcfg.workspace_id or ''):
                    pcfg = dataclasses.replace(
                        pcfg, workspace_id=entry.workspace_id,
                    )
                resolved_workspace_configs[entry.workspace_id] = pcfg
            if skipped:
                return PublicationOutcome(
                    complete=False,
                    reason=(
                        'registered workspace(s) could not be resolved, so a '
                        'complete source inventory cannot be captured and their '
                        'content would read as deleted: '
                        f'{skipped}. Restore the workspace roots, then rerun.'
                    ),
                )
            outcome = _complete_publication_after_flip(
                config,
                served=pointer.path,
                generation=pointer.generation,
                configs=list(resolved_workspace_configs.values()),
                resolved_workspace_configs=resolved_workspace_configs,
                # No observer covers a recovery window: hints are evidence, and
                # the complete inventory capture is the authority either way.
                session=HintCaptureSession(),
                # The override means the same thing on a recovery pass as on a
                # build: without it, a completion that would empty the served
                # generation is withheld rather than applied.
                allow_empty=bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD')),
            )
        finally:
            for pcfg in resolved_workspace_configs.values():
                discovery.release_discovery_content_snapshot(pcfg)
        if outcome.complete:
            _clear_corpus_watcher_pause()
        return outcome


def _clear_corpus_watcher_pause(*, scope: str | None = None) -> None:
    """Clear only pause state repaired by a completed publication."""
    try:
        from daecore.corpus_pause import clear_corpus_pause

        clear_corpus_pause(scope=scope)
    except OSError as exc:
        term.step(
            'warn',
            'Watcher remains paused',
            detail=f'index published, but the durable pause could not be cleared: {exc}',
            stream=sys.stderr,
        )
