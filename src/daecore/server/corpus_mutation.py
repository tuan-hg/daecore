"""Live corpus mutation: per-file deltas and authoritative workspace rebuilds."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

from daecore import envconf, exception_text, file_probe
from daecore.config import Config
from daecore.filesystem_walk import logical_relative_path
from daecore.relay_support.diagnostics import stderr_note
from daecore.server import watch_events, watch_routing
from daecore.stage_timings import FILE_UPDATE_STAGES, CallTimings, bind_timings, stage

if TYPE_CHECKING:
    from daecore.server.watcher import WatcherService


class CorpusMutation:
    """Apply watched-file deltas and policy rebuilds to the served index.

    Routing stays with the watcher: this owner asks it which workspace owns a
    path and tells it when the routing view or the watch coverage must change.
    """

    def __init__(self, watcher: WatcherService, serving) -> None:
        self._watcher = watcher
        self._serving = serving

    def _withheld_for_index_fault(self, scope: str) -> bool:
        """Leave an unusable index to the operator's rebuild instead of repairing it here.

        A policy rebuild can widen into a full one that would replace the faulty
        generation unannounced; `daecore refresh --all` rebuilds under the current
        policy anyway, so the request is finished with a skip receipt.
        """
        if self._serving.index_fault() is None:
            return False
        watch_events.append_reindex_event({'kind': 'watcher_rebuild_skipped', 'scope': scope, 'reason': 'index-fault'})
        stderr_note(f'daecore live-reindex: rebuild of {scope} withheld; the index needs `daecore refresh --all`')
        return True

    def apply_delta_event(
        self, abs_path: Path, config: Config | None = None, *, replay: bool = False,
    ) -> bool | None:
        """Worker entry: normalize, delta, log, invalidate caches.

        Runs on the queue worker thread. Acquires ``_rebuild_lock`` so
        background-rebuild + swap cannot interleave with the per-file write.
        Queue callers pass the OWNING workspace's ``config`` they resolved at
        enqueue/recovery time; when omitted it is resolved here. ``False`` is a
        bounded RETRY signal to the queue (escalating to scope recovery after
        repeated failures), not a silent skip. ``None`` is ordinary backpressure
        and defers without spending that retry budget. ``replay`` marks the
        startup sweep's work in the event log.
        """
        # The config carries the right repo_root, sources, and workspace_id so
        # the delta is scoped to that workspace's rows in the shared index. None
        # means no registered workspace owns this path -> skip. Registry loading
        # fails LOUD on an unreadable/legacy registry; converting the raise into
        # a bounded retry keeps the queue worker alive while the receipt in the
        # event log names the cause.
        if config is None:
            try:
                if self._watcher._unverified_workspace(abs_path) is not None:
                    return None
                config = self._watcher._config_for_event_path(abs_path)
            except Exception as e:  # noqa: BLE001 — never crash the queue worker
                stderr_note(
                    f"daecore live-reindex: delta deferred for {abs_path} "
                    f"(workspace resolution failed: {e})"
                )
                return False
        if config is None:
            return True
        registry = self._watcher._cached_registry()
        from daecore.workspace.identity import root_key

        entry = registry.get(config.workspace_id) if registry is not None else None
        if (entry is None or entry.disabled or entry.availability != 'available'
                or root_key(entry.root_path) != root_key(config.repo_root)):
            return True  # A queued event cannot restore a removed or moved root.
        timings = CallTimings(time.perf_counter(), FILE_UPDATE_STAGES)
        with bind_timings(timings):
            return self._apply_owned_delta(abs_path, config, entry, replay=replay, timings=timings)

    def _apply_owned_delta(
        self, abs_path: Path, config: Config, entry, *, replay: bool, timings: CallTimings,
    ) -> bool | None:
        """Apply one event for a workspace that still owns its root, and record where the time went."""
        from daecore.retrieval import workspace_resolution
        from daecore.retrieval.build.discovery import DiscoveryPolicyDriftError
        from daecore.retrieval.delta import (
            delta_update_discovered_file,
            delta_update_for_file,
            unchanged_source_projection,
        )
        from daecore.storage.index import errors
        from daecore.workspace.identity import root_key

        if envconf.get('DAECORE_LIVE_REINDEX_DEBUG'):
            stderr_note(f"  APPLY: {abs_path}")

        try:
            rel_posix = logical_relative_path(abs_path, config.repo_root)
        except (OSError, ValueError):
            return True  # outside repo
        with stage('lookup'):
            route = watch_routing.corpus_event_route(config, abs_path)
            ignored = route is None and watch_routing._corpus_event_is_ignored(config, abs_path)
        if ignored:
            return True
        if file_probe.path_is_file(abs_path) and route is None:
            return True

        try:
            from daecore.storage.index.generations import GenerationLeaseHeldError, generation_lease

            with self._serving.index_updates(), generation_lease(config.index_path):
                current = self._watcher._cached_registry().get(entry.workspace_id)
                if (current is None or current.disabled or current.availability != 'available'
                        or root_key(current.root_path) != root_key(config.repo_root)):
                    return True
                # The event was routed with the receipt of its time; judge the
                # file against the one the served generation pins now. When
                # that generation was published under another policy, route
                # the event again. An empty routing view (the current policy
                # not yet applied, or its state unreadable) decides nothing,
                # so the event waits for it.
                routed = config
                with stage('lookup'):
                    try:
                        config = workspace_resolution.with_published_discovery(config)
                    except workspace_resolution.WorkspaceConfigObsolete:
                        self._watcher._invalidate_workspace_routing()
                        config = self._watcher._config_for_event_path(abs_path)
                        if config is None:
                            return None
                        config = workspace_resolution.with_published_discovery(config)
                    if config is not routed:
                        route = watch_routing.corpus_event_route(config, abs_path)
                        if route is None and (file_probe.path_is_file(abs_path)
                                              or watch_routing._corpus_event_is_ignored(config, abs_path)):
                            return True
                # A file whose bytes the index already projected changes nothing:
                # a policy change rebuilds the whole workspace and never arrives
                # as a file event. Ending here keeps a read-triggered or touched
                # file from re-running admission and an index
                # transaction; the event still records the replay.
                result = unchanged_source_projection(config, abs_path)
                if result is None:
                    # One daemon-owned resident session embeds every incremental
                    # change. The handle is lazy: only a delta that actually
                    # inserts chunks resolves (and, cold, constructs) the
                    # session — a deletion stays model-free. A suspended
                    # corpus-embedding role raises at that first embed and the
                    # generic failure path defers this event for retry.
                    document_embedder = self._serving.delta_embedder
                    if route == "discovered":
                        result, config = delta_update_discovered_file(
                            config, abs_path, document_embedder=document_embedder,
                        )
                        workspace_id = str(config.workspace_id or "")
                        if workspace_id:
                            self._watcher._remember_workspace_config(workspace_id, config)
                            self._watcher.readmission_settled(workspace_id)
                    else:
                        result = delta_update_for_file(
                            config, abs_path, document_embedder=document_embedder,
                        )
        except GenerationLeaseHeldError:
            # Another process is publishing. The queue retries this event;
            # ordinary writer backpressure is not an indexing error.
            return None
        except DiscoveryPolicyDriftError as e:
            # The served receipt was decided under another admission policy,
            # as after an update. The whole workspace is admitted again in the
            # background; this event waits for that publication.
            return self._watcher.readmission_needed(config, e.drifted)
        except (
            errors.PassageGeometryMismatchError,
            errors.EmbeddingCompatibilityMismatchError,
        ) as e:
            # Both are whole-index contract changes a per-file delta can never
            # repair: the stored passage layout or the stored vectors' embedding
            # compatibility no longer matches the active runtime. Pause once and
            # require the authoritative rebuild.
            drift_reason = (
                'embedding_compatibility_drift'
                if isinstance(e, errors.EmbeddingCompatibilityMismatchError)
                else 'passage_geometry_drift'
            )
            pause_scope = str(config.workspace_id or Path(config.repo_root).resolve())
            newly_latched = watch_routing._latch_corpus_pause_guarded(
                scope=pause_scope,
                reason=drift_reason,
                detail=str(e),
                required_action='daecore refresh --all',
            )
            if newly_latched is None:
                return False
            if newly_latched:
                changed = (
                    'embedding compatibility changed'
                    if drift_reason == 'embedding_compatibility_drift'
                    else 'passage geometry changed'
                )
                stderr_note(
                    f'daecore live-reindex: {changed}; automatic '
                    'updates paused until `daecore refresh --all` completes'
                )
                watch_events.append_reindex_event({
                    'kind': 'watcher_paused',
                    'scope': pause_scope,
                    'reason': drift_reason,
                    'detail': str(e),
                    'required_action': 'daecore refresh --all',
                    'pid': os.getpid(),
                })
            return True
        except Exception as e:  # noqa: BLE001 — never crash the watcher
            stderr_note(
                f"daecore live-reindex: delta failed for {abs_path} ({e})"
            )
            watch_events.append_reindex_event({
                'kind': 'error', 'source_path': rel_posix,
                'inserted': 0, 'deleted': 0, 'unchanged': 0, 'chunk_count': 0,
                'error': str(e),
            })
            return False
        if envconf.get('DAECORE_LIVE_REINDEX_DEBUG'):
            stderr_note(f"  RESULT: {result}")

        ended = time.perf_counter()
        duration_ms = int((ended - timings.started) * 1000)

        event = {
            'kind': result['action'],
            'source_path': result['source_path'],
            'inserted': result['inserted'],
            'deleted': result['deleted'],
            'unchanged': result['unchanged'],
            'chunk_count': result['chunk_count'],
            'inserted_ids': result.get('inserted_ids', []),
            'deleted_ids': result.get('deleted_ids', []),
            'duration_ms': duration_ms,
            'stage_ms': {
                name.removesuffix('_ms'): round(spent, 1)
                for name, spent in timings.snapshot(ended).items()
            },
        }
        if replay:
            event['replay'] = True
        if result.get('content_unchanged') is not None:
            event['content_unchanged'] = bool(result['content_unchanged'])
        watch_events.append_reindex_event(event)
        return True

    def rebuild_workspace(self, scope: str) -> bool | None:
        """Re-resolve and atomically republish one workspace after a policy edit.

        A corpus-policy change (an authority-file save touching this workspace's
        stanza or the global ignore layer) can both add and remove files, so a
        per-path delta cannot be authoritative. Rebuild the complete workspace
        through the ordinary generation path, which may reuse valid cached work
        and never requests ``--cold``. The build core probes the root before
        resolving its current policy. True means this queue item is finished;
        obsolete scopes emit a skip receipt without publishing a generation.
        None means an expected fence (another publisher's lease or a manual
        refresh's priority) deferred it, which is not a failed attempt.
        """
        from daecore.retrieval.build.vectors import BuildCancelled
        from daecore.retrieval.rebuild import rebuild_index
        from daecore.storage.index.generations import GenerationLeaseHeldError
        try:
            registry = self._watcher._cached_registry()
            entry = registry.get(scope) if registry is not None else None
            if entry is None or entry.disabled or entry.availability not in {'available', 'catchup'}:
                reason = 'unregistered' if entry is None else 'disabled' if entry.disabled else entry.availability
                watch_events.append_reindex_event({'kind': 'watcher_rebuild_skipped', 'scope': scope, 'reason': reason})
                return True
            if self._withheld_for_index_fault(scope):
                return True
            global_config = watch_routing.automatic_corpus_config(self._serving.config(), registry)
            if global_config is None:
                return False
            with self._serving.index_updates():
                result = rebuild_index(
                    global_config,
                    registry,
                    workspace_id=scope,
                    # Automatic background work: steps aside for a live manual
                    # refresh (the BuildCancelled handler below) instead of
                    # holding the generation lease against it. Operator absorb
                    # calls the same function WITHOUT this flag on purpose.
                    yield_to_manual_priority=True,
                )
        except BuildCancelled as exc:
            # The build yielded to a manual refresh's priority fence at a durable
            # batch boundary. The queue retries it after the fence clears (new
            # admissions defer at the quiescence gate meanwhile).
            watch_events.append_reindex_event({
                'kind': 'watcher_rebuild_preempted',
                'scope': scope,
                'detail': str(exc),
                'pid': os.getpid(),
            })
            stderr_note(
                f'daecore live-reindex: workspace rebuild for {scope} yielded '
                'to a manual refresh; it retries after the manual run completes'
            )
            return None
        except GenerationLeaseHeldError:
            # Another process is publishing; ordinary writer backpressure.
            return None
        except Exception as exc:  # noqa: BLE001 - classify below; queue stays alive
            stderr_note(
                f'daecore live-reindex: workspace policy rebuild failed for '
                f'{scope} ({exception_text.reason(exc)})'
            )
            watch_events.append_reindex_event({
                'kind': 'watcher_policy_rebuild_failed',
                'scope': scope,
                'detail': exception_text.reason(exc),
                'pid': os.getpid(),
            })
            return False

        withheld = result.get('publication_incomplete')
        if withheld:
            watch_events.append_reindex_event({
                'kind': 'watcher_rebuild_withheld',
                'scope': scope,
                'detail': str(withheld),
                'recovery': 'workspace-policy-rebuild',
            })
            return False

        # Rebuild the complete routing view from the published manifests. The
        # pre-publication sentinel may be `{}`, and filling only this scope
        # would strand every other workspace outside live routing.
        self._watcher._invalidate_workspace_routing()
        if scope in result.get('unavailable_workspaces', {}):
            watch_events.append_reindex_event({
                'kind': 'watcher_rebuild_skipped', 'scope': scope,
                'reason': 'workspace-unavailable-after-publication',
                'detail': result['unavailable_workspaces'][scope],
            })
            self._watcher._ensure_corpus_watch_coverage()
            return True
        recovery = (
            'workspace-policy-rebuild'
            if result.get('scoped') is True
            else 'global-policy-rebuild'
        )
        watch_events.append_reindex_event({
            'kind': 'watcher_recovered',
            'scope': scope,
            'recovery': recovery,
            'path_count': int(result.get('chunk_count', 0) or 0),
        })
        self._watcher.workspaces_republished((scope,) if result.get('scoped') is True else None)
        self._watcher._ensure_corpus_watch_coverage()
        return True

    def rebuild_all(self) -> bool | None:
        """One cache-aware full-generation build after a global policy change.

        A save touching the global ignore layer or several workspace stanzas
        obsoletes every workspace's corpus at once: one
        generation build with a single atomic pointer flip replaces N scoped
        rebuilds and keeps the published index a consistent revision. Serving
        continues on the prior generation throughout; the routing config map is
        dropped afterwards so live events re-resolve under the new policy.
        None means an expected fence deferred it, as for one workspace.
        """
        from daecore.retrieval.build.vectors import BuildCancelled
        from daecore.retrieval.rebuild import rebuild_index
        from daecore.storage.index.generations import GenerationLeaseHeldError
        from daecore.workspace.registry import load_registry

        try:
            if self._withheld_for_index_fault('*'):
                return True
            registry = load_registry()
            config = watch_routing.automatic_corpus_config(self._serving.config(), registry)
            if config is None:
                return False
            with self._serving.index_updates():
                result = rebuild_index(
                    config,
                    registry,
                    yield_to_manual_priority=True,
                )
        except BuildCancelled as exc:
            watch_events.append_reindex_event({
                'kind': 'watcher_rebuild_preempted',
                'scope': '*',
                'detail': str(exc),
                'pid': os.getpid(),
            })
            stderr_note(
                'daecore config-observer: global policy rebuild yielded to a '
                'manual refresh; it retries after the manual run completes'
            )
            return None
        except GenerationLeaseHeldError:
            return None
        except Exception as exc:  # noqa: BLE001 - dispatch stays alive; receipt carries the cause
            stderr_note(
                'daecore config-observer: global policy rebuild failed '
                f'({exception_text.reason(exc)})'
            )
            watch_events.append_reindex_event({
                'kind': 'watcher_policy_rebuild_failed',
                'scope': '*',
                'detail': exception_text.reason(exc),
                'pid': os.getpid(),
            })
            return False

        withheld = result.get('publication_incomplete')
        if withheld:
            watch_events.append_reindex_event({
                'kind': 'watcher_rebuild_withheld',
                'scope': '*',
                'detail': str(withheld),
                'recovery': 'global-policy-rebuild',
            })
            return False

        self._watcher._invalidate_workspace_routing()
        watch_events.append_reindex_event({
            'kind': 'watcher_recovered',
            'scope': '*',
            'recovery': 'global-policy-rebuild',
            'path_count': int(result.get('chunk_count', 0) or 0),
        })
        self._watcher.workspaces_republished(None)
        self._watcher._ensure_corpus_watch_coverage()
        return True
