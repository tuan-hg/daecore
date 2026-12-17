"""Daemon recall readiness — one owner, one shared state, one completion event.

Session startup opens already-installed, verified model bundles and constructs
their in-memory sessions; it never downloads, stages, selects, or repairs
model artifacts (the daemon process enforces read-only model opens, so any
staging attempt fails instead of reaching the network). Setup and update own
preparation; ``daecore update --models`` repairs a missing or damaged model.

The required model posture comes from the installed execution-profile record:

- a stamped record — and a staged candidate runtime running through
  ``daecore update`` — means models were prepared for this installation, so
  the critical recall path (embedder + searcher, with the reranker primed or
  in its qualified fusion-only fallback) must open before readiness
  completes, and missing or corrupt required bundles are an integrity
  failure naming ``daecore update --models`` — never a cold-start mode;
- a corrupt profile record fails closed the same way rather than silently
  serving a prepared installation cold;
- only an installation with no profile record has never prepared models; it
  serves the model-free posture (memory and lexical evidence) and reaches
  readiness without touching model assets.

A required model refused for memory at start is temporary, not a failure:
warm-up stays in the warming phase, says so in its detail with what the model
needs against what is free, and tries again as memory frees, so a recall gets
the retryable warming refusal instead of a terminal one.

Clients observe this one state: conversation attachment is deliberately
independent so a connected host keeps even a warming or diagnostic daemon
alive, while a recall-class request waits on the completion event for a
bounded slice of its tool deadline instead of being refused for a blind retry.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from daecore import exception_text
from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND, READINESS_MODELS_MISSING
from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError

PHASE_PENDING = 'pending'
PHASE_WARMING = 'warming'
PHASE_READY = 'ready'
PHASE_FAILED = 'failed'

POSTURE_FULL = 'full'
POSTURE_RERANKER_FALLBACK = 'reranker-fallback'
POSTURE_MODEL_FREE = 'model-free'

FAILURE_MODELS_MISSING = READINESS_MODELS_MISSING
FAILURE_LOCKED = 'locked'
FAILURE_PROFILE_INVALID = 'profile-invalid'
FAILURE_STARTUP = 'startup-failed'
FAILURE_INDEX_UNAVAILABLE = 'index-unavailable'
# The published index cannot serve both search lanes under the installed
# models. Every content call refuses until a valid generation replaces it.
FAILURE_INDEX_FAULT = 'index-fault'
INDEX_FAULT_REPAIR = 'daecore refresh --all'
_INDEX_FAILURES = frozenset({FAILURE_INDEX_UNAVAILABLE, FAILURE_INDEX_FAULT})


class IndexUnavailable(RuntimeError):
    """No valid index was published by the initial build."""

    def __init__(self, generation_token):
        super().__init__('the first index build did not publish an index; run `daecore refresh`')
        self.generation_token = generation_token


@dataclass(frozen=True)
class ReadinessSnapshot:
    phase: str
    posture: str | None
    failure_class: str | None
    detail: str | None
    repair: str | None
    warm_ms: int | None

    @property
    def ready(self) -> bool:
        return self.phase == PHASE_READY

    @property
    def terminal(self) -> bool:
        return self.phase in (PHASE_READY, PHASE_FAILED)

    @property
    def index_faulted(self) -> bool:
        """Whether an unusable published index makes Daecore refuse every content call."""
        return self.phase == PHASE_FAILED and self.failure_class == FAILURE_INDEX_FAULT

    def payload(self) -> dict:
        return {
            'phase': self.phase,
            'posture': self.posture,
            'failure_class': self.failure_class,
            'detail': self.detail,
            'repair': self.repair,
            'warm_ms': self.warm_ms,
        }


class ReadinessCoordinator:
    """Shared readiness state with one completion event."""

    def __init__(self, serving) -> None:
        self._serving = serving
        self._stopped = False
        self._lock = threading.Lock()
        self._complete = threading.Event()
        self._phase = PHASE_PENDING
        self._posture: str | None = None
        self._failure_class: str | None = None
        self._detail: str | None = None
        self._repair: str | None = None
        self._started_at: float | None = None
        self._warm_ms: int | None = None
        self._begun = False
        self._index_failure_token = None
        # (generation token, detail) of a published generation found unusable.
        # It stands only while that generation is the one published.
        self._index_fault: tuple[object, str] | None = None

    # ------------------------------------------------------------- results

    def _finish(
        self,
        phase: str,
        *,
        posture: str | None = None,
        failure_class: str | None = None,
        detail: str | None = None,
        repair: str | None = None,
    ) -> None:
        with self._lock:
            if self._complete.is_set():
                return
            self._phase = phase
            self._posture = posture
            self._failure_class = failure_class
            self._detail = detail
            self._repair = repair
            if self._started_at is not None:
                self._warm_ms = int((time.monotonic() - self._started_at) * 1000)
            # First writer wins under the same lock that guards the settled
            # fields. A second finisher can neither overwrite the snapshot nor
            # observe an unset event after terminal state is published.
            self._complete.set()

    @property
    def begun(self) -> bool:
        """Whether the boot path has started driving this coordinator.

        A coordinator nobody began will never complete; waiters must not
        spend their budget on it (armed-gate test contexts, mis-wired arms).
        """
        with self._lock:
            return self._begun

    def snapshot(self) -> ReadinessSnapshot:
        fault = self.index_fault()
        with self._lock:
            # A standing index fault is what readiness reports, unless an
            # earlier failure of another kind holds: its repair comes first.
            if fault is not None and (self._phase != PHASE_FAILED or self._failure_class in _INDEX_FAILURES):
                return ReadinessSnapshot(
                    phase=PHASE_FAILED, posture=None, failure_class=FAILURE_INDEX_FAULT,
                    detail=fault, repair=INDEX_FAULT_REPAIR, warm_ms=self._warm_ms,
                )
            return ReadinessSnapshot(
                phase=self._phase,
                posture=self._posture,
                failure_class=self._failure_class,
                detail=self._detail,
                repair=self._repair,
                warm_ms=self._warm_ms,
            )

    def note_waiting(self, detail: str | None) -> None:
        """Say why warm-up has not finished, such as a model waiting for free
        memory, or clear it with ``None``. A settled outcome keeps its own detail."""
        with self._lock:
            if not self._complete.is_set():
                self._detail = detail

    def wait(self, timeout_sec: float | None) -> ReadinessSnapshot:
        """Block until readiness is terminal or the budget expires."""
        self._complete.wait(timeout=timeout_sec)
        return self.snapshot()

    def record_index_fault(self, generation_token, detail: str) -> None:
        """Record that the generation ``generation_token`` names cannot serve.

        Daecore stays unavailable while that generation is the one published.
        A fault found in a generation already replaced changes nothing, and
        recording never settles warm-up: its driver settles from what it opened.
        """
        if generation_token == self._published_token():
            with self._lock:
                self._index_fault = (generation_token, detail)

    def index_fault(self) -> str | None:
        """Why the published index cannot serve, or None once another generation replaced it."""
        with self._lock:
            fault = self._index_fault
        if fault is None:
            return None
        if fault[0] != self._published_token():
            with self._lock:
                if self._index_fault is fault:
                    self._index_fault = None
            return None
        return fault[1]

    def _published_token(self):
        from daecore.storage.index import generations as gens

        return gens.generation_token(self._serving.config().index_path)

    def stop(self) -> None:
        """Wake pending callers without claiming a successful warm-up."""
        with self._lock:
            self._stopped = True
        self._finish(
            PHASE_FAILED, failure_class=FAILURE_STARTUP,
            detail='the daemon is stopping',
        )

    def retry_pending(self) -> bool:
        """Whether the next content call starts warm-up again, because an
        index newer than the one that failed has been published."""
        with self._lock:
            return self._begun and not self._stopped and self._failed_index_replaced()

    def _failed_index_replaced(self) -> bool:
        """Called with the lock held."""
        if self._failure_class not in _INDEX_FAILURES:
            return False
        from daecore.storage.index import generations as gens

        index_path = self._serving.config().index_path
        return gens.index_exists(index_path) and gens.generation_token(index_path) != self._index_failure_token

    # -------------------------------------------------------------- driver

    def begin(self, *, locked_reason: str | None = None) -> None:
        """Resolve posture and drive the critical warm-up off the request path.

        Called by boot after the store plane resolved. A content request can
        retry a failed first build or a faulty index after an operator
        publishes a new generation. ``locked_reason`` marks the content-blind
        locked mode: the boundary must fail with the keychain repair rather
        than admit recall clients.
        """
        with self._lock:
            if self._stopped:
                return
            if self._begun:
                if not self._failed_index_replaced():
                    return
                self._complete.clear()
                self._phase = PHASE_PENDING
                self._posture = self._failure_class = self._detail = self._repair = None
                self._warm_ms = None
            self._begun = True
            self._started_at = time.monotonic()

        if locked_reason is not None:
            self._finish(
                PHASE_FAILED,
                failure_class=FAILURE_LOCKED,
                detail=locked_reason,
                repair='daecore doctor',
            )
            return

        try:
            required, blocking_detail = _required_model_posture()
        except Exception as exc:  # noqa: BLE001 — posture resolution must not kill boot
            # Failure to read the authority cannot prove this is a never-
            # prepared installation. Fail toward required exactly like an
            # unknown/corrupt provenance, or a transient I/O fault could make
            # a prepared installation advertise a false model-free posture.
            required, blocking_detail = True, exception_text.reason(exc)

        if required and blocking_detail is not None:
            # A corrupt profile record fails closed: serving a prepared
            # installation cold would be the crash-respawn loop this
            # boundary exists to end.
            self._finish(
                PHASE_FAILED,
                failure_class=FAILURE_PROFILE_INVALID,
                detail=blocking_detail,
                repair=_profile_state_repair(),
            )
            return

        if not required:
            # No prepared model contract: observation cannot begin model loads
            # or index builds. The existing lexical/store paths remain usable.
            self._finish(PHASE_READY, posture=POSTURE_MODEL_FREE, detail=blocking_detail)
            return
        else:
            with self._lock:
                self._phase = PHASE_WARMING

        def _warm() -> None:
            try:
                if required:
                    # Bundle verification runs HERE, not on the boot thread:
                    # a stamp-miss re-hash of a large bundle may take long,
                    # and that time belongs to the WARMING phase — the port
                    # bind and pidfile publication must not wait on it.
                    try:
                        missing = _missing_required_bundles(self._serving.config().embedder_model)
                    except Exception as exc:  # noqa: BLE001 - integrity is undecidable
                        self._finish(
                            PHASE_FAILED,
                            failure_class=FAILURE_MODELS_MISSING,
                            detail=(
                                'required model verification failed: '
                                f'{exception_text.reason(exc)}'
                            ),
                            repair=MODEL_REPAIR_COMMAND,
                        )
                        return
                    if missing is not None:
                        self._finish(
                            PHASE_FAILED,
                            failure_class=FAILURE_MODELS_MISSING,
                            detail=missing,
                            repair=MODEL_REPAIR_COMMAND,
                        )
                        return

                self._serving.warm()
                if required:
                    cold = self._serving.cold_component()
                    if cold == 'recall-path':
                        # Verified bundles are installed but a critical session
                        # did not open; this is an integrity condition, not a
                        # cold-start mode.
                        self._finish(
                            PHASE_FAILED,
                            failure_class=FAILURE_MODELS_MISSING,
                            detail='recall path failed to open after warm-up',
                            repair=MODEL_REPAIR_COMMAND,
                        )
                    elif cold == 'reranker':
                        self._finish(
                            PHASE_READY,
                            posture=POSTURE_RERANKER_FALLBACK,
                            detail='reranker unprimed after warm-up; serving fusion-only',
                        )
                    else:
                        self._finish(PHASE_READY, posture=self._serving.warmed_posture())
            except IndexUnavailable as exc:
                with self._lock:
                    self._index_failure_token = exc.generation_token
                self._finish(
                    PHASE_FAILED, failure_class=FAILURE_INDEX_UNAVAILABLE,
                    detail=str(exc), repair='daecore refresh',
                )
                return
            except (SchemaMismatchError, EmbedderMismatchError) as exc:
                # Opening the generation recorded the fault; settling with its
                # token lets a different generation re-arm readiness.
                with self._lock:
                    self._index_failure_token = self._index_fault[0] if self._index_fault else None
                self._finish(
                    PHASE_FAILED, failure_class=FAILURE_INDEX_FAULT,
                    detail=str(exc), repair=INDEX_FAULT_REPAIR,
                )
                return
            except Exception as exc:  # noqa: BLE001 — classify, never crash the daemon
                # Error classification is diagnostic and may itself cross a
                # damaged import boundary in a partially replaced runtime.
                # Never let that secondary failure strand the one readiness
                # event permanently in WARMING.
                try:
                    staging_refusal = required and _is_staging_refusal(exc)
                except Exception as classification_exc:  # noqa: BLE001 - an unclassifiable failure still settles
                    if required:
                        # A partially replaced runtime that cannot even load
                        # the typed model-error vocabulary cannot justify a
                        # usable/degraded recall claim. Settle fail-closed with
                        # the preparation repair instead of stranding WARMING
                        # or advertising readiness from an unclassifiable boot.
                        self._finish(
                            PHASE_FAILED,
                            failure_class=FAILURE_MODELS_MISSING,
                            detail=(
                                f'warm-up failed: {exception_text.reason(exc)}; '
                                'failure classification also failed: '
                                f'{exception_text.reason(classification_exc)}'
                            ),
                            repair=MODEL_REPAIR_COMMAND,
                        )
                        return
                    staging_refusal = False
                if staging_refusal:
                    self._finish(
                        PHASE_FAILED,
                        failure_class=FAILURE_MODELS_MISSING,
                        detail=exception_text.reason(exc),
                        repair=MODEL_REPAIR_COMMAND,
                    )
                elif required:
                    # A required path that raised has not proved it can serve
                    # the first recall. Calling that posture ready merely
                    # moves the boot failure onto the request and recreates
                    # the retry loop this boundary exists to close. The
                    # reranker is the one qualified exception: lifecycle
                    # contains it and reports its fusion-only state without
                    # raising before this branch.
                    self._finish(
                        PHASE_FAILED,
                        failure_class=FAILURE_STARTUP,
                        detail=f'warm-up failed: {exception_text.reason(exc)}',
                        repair='daecore doctor',
                    )

        try:
            started = self._serving.run_background('daecore-readiness-warm', _warm)
            if not started:
                # A repaired generation can arrive while the previous failed
                # driver is returning. Keep retry authority until it has left.
                self._finish(
                    PHASE_FAILED, failure_class=FAILURE_INDEX_UNAVAILABLE,
                    detail='previous index warm-up is still finishing',
                    repair='daecore refresh',
                )
        except Exception as exc:  # noqa: BLE001 - a worker that cannot start still settles readiness
            # Required-model readiness must always settle. If the worker
            # cannot even start, leaving WARMING published forever would make
            # every recall spend its deadline on an event no thread can set.
            if required:
                self._finish(
                    PHASE_FAILED,
                    failure_class=FAILURE_STARTUP,
                    detail=f'warm-up worker could not start: {exception_text.reason(exc)}',
                    repair='daecore doctor',
                )


def _required_model_posture() -> tuple[bool, str | None]:
    """(models_required, blocking_detail) from profile provenance alone.

    Deliberately cheap — one record read, no bundle hashing — because the
    boot thread calls it before the port binds. ``'record'`` and
    ``'pending-candidate'`` (the staged runtime an explicit update runs
    through) both mean models were prepared and must open. A ``'corrupt'``
    record fails closed with a blocking detail. Only ``'unconfigured'`` is
    the never-prepared model-free posture; any unknown future provenance
    also fails toward required, because treating it as never-prepared would
    silently serve a prepared installation cold.
    """
    from daecore.inference.profile import active_profile

    provenance = active_profile().provenance
    if provenance == 'unconfigured':
        return False, None
    if provenance == 'corrupt':
        return True, (
            'execution-profile record is unreadable; the model posture '
            'cannot be established'
        )
    return True, None


def _profile_state_repair() -> str:
    """The execution-profile authority's own repair command."""
    try:
        from daecore.inference.profile import PROFILE_STATE_REPAIR
    except Exception:  # noqa: BLE001 — damaged runtime still must settle readiness
        return 'daecore doctor'

    return PROFILE_STATE_REPAIR


def _missing_required_bundles(model_id: str) -> str | None:
    """Name the missing or unverified required bundle, or None when ready.

    Runs on the readiness warm thread: a stamp-miss forces a full re-hash of
    the bundle (``bundle_ready``), which may take long on large models —
    that cost belongs to the WARMING phase, never to the pre-bind boot path.
    The reranker degrades to the qualified fusion-only fallback and the
    classifier is noncritical, so only the embedder role blocks.
    """
    from daecore.inference.model.assets import bundle_ready
    from daecore.inference.model.registry import embed_bundle
    bundle = embed_bundle(model_id)
    if bundle is None:
        # A native/unmanaged embedder has no staged bundle to verify; the
        # open itself is the proof and runs under read-only enforcement.
        return None
    if not bundle_ready(bundle):
        return (
            f'required embedder bundle is not installed or failed '
            f'verification: {model_id}'
        )
    return None


def _is_staging_refusal(exc: Exception) -> bool:
    """True when a warm-up failure means model bytes are absent or unstageable.

    The daemon enforces read-only model opens, so a missing bundle surfaces as
    the typed read-only refusal (or a concurrent stager's busy signal) rather
    than a download.
    """
    from daecore.inference.model.assets import ModelAssetsReadOnly
    from daecore.inference.model.registry import ModelStagingInProgress

    return isinstance(exc, ModelAssetsReadOnly | ModelStagingInProgress)
