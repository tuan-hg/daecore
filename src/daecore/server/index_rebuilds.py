"""Automatic index builds owned by one serving lifetime: the first generation and opt-in rebuilds."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from daecore import exception_text
from daecore.config import Config
from daecore.relay_support.diagnostics import stderr_note
from daecore.server import boot_profile
from daecore.server.work import ServingClosed, ServingWork

_FIRST_BUILD = 'daecore-first-build'
# The configuration observer's one-second cadence.
_SETTINGS_RECHECK_SEC = 1.0


def _record_build_error(error: str, chunk_count: int = 0) -> None:
    """Durable evidence of a daemon-driven build, which has no exit code an operator reads.

    The append is best-effort and reports its own write failures.
    """
    from daecore.server.watch_events import append_reindex_event

    append_reindex_event({
        "kind": "error",
        "source_path": "<automatic-index-build>",
        "error": error,
        "inserted": 0,
        "deleted": 0,
        "unchanged": 0,
        "chunk_count": chunk_count,
    })


def _wait_for_valid_settings(stopping: threading.Event) -> bool:
    """Wait until the settings file is valid; False if the daemon stops first.

    The daemon may be running on the last accepted copy, but the first
    generation is built from the file itself, so it waits for a fix instead
    of giving up until the next start.
    """
    from daecore.config import AuthorityConfigError, load_authority

    noted = False
    while True:
        try:
            load_authority('exact')
            return True
        except AuthorityConfigError as exc:
            if not noted:
                stderr_note(
                    'daecore: the first index build waits for a valid settings file '
                    f'({exception_text.reason(exc)})',
                )
                noted = True
        if stopping.wait(_SETTINGS_RECHECK_SEC):
            return False


class IndexRebuilds:
    """Schedule, admit and run the daemon's automatic builds under the generation lease.

    The serving context owns the rebuild lock and the served searcher. A
    published build retires that searcher through ``retire_searcher`` while the
    rebuild lock is still held.
    """

    def __init__(
        self, *, config: Callable[[], Config], work: ServingWork,
        rebuild_lock: threading.Lock, retire_searcher: Callable[[], None], build_embedder: Callable,
    ) -> None:
        self.config = config
        self._work = work
        self._rebuild_lock = rebuild_lock
        self._retire_searcher = retire_searcher
        self.build_embedder = build_embedder

    def start_first_build(self) -> None:
        """Build the first valid generation on an owned background worker."""
        self._work.run_background(_FIRST_BUILD, self._background_first_build)

    def first_build_in_progress(self) -> bool:
        """Observe the owned first build without opening an index or model."""
        return self._work.running(_FIRST_BUILD)

    def wait_for_first_build(self) -> None:
        """Wait for the owned first build to end; a stopping daemon raises instead."""
        if not self._work.wait_for(_FIRST_BUILD):
            raise ServingClosed('the daemon stopped during the first index build')

    def start_background_rebuild(self, reason: str) -> bool:
        started = self._work.run_background('daecore-rebuild', self._run_automatic_index_build)
        if started:
            boot_profile.state(background_rebuild_started=reason)
        return started

    def _background_first_build(self) -> None:
        from daecore.storage.index import generations as gens

        if not _wait_for_valid_settings(self._work.stopping):
            return
        # An operator may have published while this worker was starting.
        if gens.index_exists(self.config().index_path):
            return
        try:
            swapped = self._run_automatic_index_build()
        except Exception as exc:  # noqa: BLE001 - a failed first build is reported; refresh can retry it
            stderr_note(f'daecore: first index build failed ({exc})')
            return
        stderr_note(
            'daecore: first index build complete' if swapped else
            'daecore: first index build deferred or failed; run `daecore refresh`',
        )

    def _run_automatic_index_build(self) -> bool:
        """Run one daemon-owned build only while background mutation is admitted.

        The daemon may be running on the last accepted settings, but corpus
        work waits for a valid file; the observer's first valid save queues
        the catch-up.
        """
        from daecore.config import AuthorityConfigError, load_authority
        from daecore.daemon.quiescence import background_mutation_unit

        try:
            load_authority('exact')
        except AuthorityConfigError as exc:
            stderr_note(
                'daecore: automatic index build waits for a valid settings file '
                f'({exception_text.reason(exc)})',
            )
            return False
        with background_mutation_unit("automatic-index-build") as admitted:
            if not admitted:
                return False
            return bool(self.rebuild())

    def rebuild(self, config_override=None) -> bool:
        """Gate every automatic build on the cross-process generation lease.

        A daemon never self-fences. Before taking the lease, resolve the build
        residency: a rebuild the residency decision rules `offline-required` is
        DEFERRED to an operator `daecore refresh` (which enters the exclusive
        maintenance fence) rather than forced from inside the live daemon. The
        deferral is recorded durably and cleared on the next successful automatic
        build. The residency decision never raises; the kernel-raised escalation is
        a mid-build backstop caught below.
        """
        from daecore.inference.residency import (
            ResidencyEscalationRequired,
            ResidencyMode,
        )
        from daecore.retrieval.build.vectors import BuildCancelled
        from daecore.retrieval.resource_posture import (
            clear_daemon_residency_skip,
            decide_daemon_build_residency,
            record_daemon_residency_skip,
        )
        from daecore.storage.index import generations as gens

        config = config_override if config_override is not None else self.config()
        decision = decide_daemon_build_residency(config)
        if decision.mode is ResidencyMode.OFFLINE_REQUIRED:
            # A daemon never self-fences: record the deferral and wait for an
            # operator refresh. This is not a build failure — no error reindex
            # event is appended for it.
            skip_recorded = record_daemon_residency_skip(config, decision)
            if not skip_recorded:
                stderr_note(
                    'daecore: residency skip marker could not be recorded; '
                    'status and doctor may not show this deferred rebuild',
                )
            stderr_note(f'daecore: automatic index build deferred ({decision.reason})')
            return False
        try:
            with gens.generation_lease(config.index_path):
                swapped = (
                    self._background_rebuild_and_swap_leased()
                    if config_override is None
                    else self._background_rebuild_and_swap_leased(config)
                )
        except gens.GenerationLeaseHeldError as exc:
            stderr_note(f'daecore: background rebuild skipped ({exc})')
            return False
        except BuildCancelled:
            # The build yielded to a manual refresh's priority fence at a durable
            # batch boundary. Not a failure (no error reindex event), and caught
            # HERE because BuildCancelled subclasses KeyboardInterrupt — the
            # leased helper's `except Exception` classification deliberately
            # lets it through, and uncaught it would kill the rebuild thread
            # with a traceback. No retry storm follows: while the fence is up,
            # new automatic builds are refused at quiescence admission, so the
            # next attempt runs after the manual refresh completes.
            stderr_note('daecore: automatic index build yielded to a manual refresh')
            return False
        except ResidencyEscalationRequired as exc:
            # Backstop: the build kernel resolved `offline-required` mid-build (a
            # residency change since the pre-lease check). A daemon never
            # self-fences, so record the deferral and leave the index unchanged.
            skip_recorded = record_daemon_residency_skip(config, exc.decision)
            if not skip_recorded:
                stderr_note(
                    'daecore: residency skip marker could not be recorded; '
                    'status and doctor may not show this deferred rebuild',
                )
            stderr_note(f'daecore: automatic index build deferred ({exc.decision.reason})')
            return False
        if swapped:
            clear_daemon_residency_skip(config)
        return swapped

    def _background_rebuild_and_swap_leased(self, config_override=None) -> bool:
        """Run the same resumable generation kernel used by operator refreshes."""
        from daecore.retrieval.rebuild import rebuild_while_leased
        from daecore.workspace.registry import load_registry

        config = config_override if config_override is not None else self.config()
        try:
            from daecore.inference.model.registry import register_embed_model

            register_embed_model(config.embedder_model)
        except Exception:  # noqa: BLE001 - build initialization reports the failure
            pass

        t0 = time.perf_counter()
        with self._rebuild_lock:
            try:
                result = rebuild_while_leased(
                    config,
                    load_registry(),
                    embedder_factory=self.build_embedder,
                    # This is the one build the manual-priority fence exists to
                    # displace: automatic, daemon-owned, holding the generation
                    # lease an operator refresh is waiting for.
                )
            except Exception as exc:  # noqa: BLE001 - classified below for durable evidence
                from daecore.inference.passage_geometry import PassageGeometryError
                from daecore.inference.residency import ResidencyEscalationRequired
                from daecore.retrieval.build.identity import BuildIdentityError
                from daecore.retrieval.build.state import BuildStateIntegrityError
                from daecore.storage.index.key import IndexKeyUnavailable

                if isinstance(exc, ResidencyEscalationRequired):
                    # Not a build failure: the caller records a residency skip and a
                    # daemon never self-fences. Re-raise so it is NOT logged as an
                    # error reindex event.
                    raise
                if isinstance(exc, IndexKeyUnavailable):
                    category = "index key unavailable"
                elif isinstance(exc, BuildIdentityError | PassageGeometryError | BuildStateIntegrityError):
                    category = "build identity invalid"
                else:
                    category = "build failed"
                _record_build_error(f"{category}: {exception_text.type_name(exc)}")
                stderr_note(f"daecore: background {category} ({exc}); existing index unchanged")
                return False
            if result.get("memory_projection_degraded"):
                error_type = str(
                    result.get("memory_projection_error_type") or "unknown error"
                )
                _record_build_error(
                    f"memory projection degraded: {error_type}", int(result.get("chunk_count", 0)),
                )
                stderr_note(
                    f"daecore: background rebuild published with memory projection "
                    f"degraded ({error_type})",
                )
            publication_incomplete = result.get("publication_incomplete")
            if publication_incomplete:
                # NOT a build failure: the generation is served. Post-flip
                # reconciliation did not finish, so the served index is knowably
                # behind disk until a later build settles it — durable evidence,
                # because a daemon-driven build has no exit code an operator reads.
                # Checked independently of the projection above: one result can
                # carry both.
                _record_build_error(
                    f"publication incomplete: {publication_incomplete}", int(result.get("chunk_count", 0)),
                )
                stderr_note(
                    f"daecore: background rebuild published with its publication "
                    f"incomplete ({publication_incomplete})",
                )
            self._retire_searcher()
        stderr_note(
            f"daecore: background rebuild + install complete in "
            f"{time.perf_counter() - t0:.1f}s",
        )
        return True
