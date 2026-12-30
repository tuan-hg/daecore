"""Resolve recall readiness for all callers in one serving lifetime."""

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
            # Under the same lock as the fields, so a second finisher changes nothing and never sees the event unset.
            self._complete.set()

    @property
    def begun(self) -> bool:
        """Only a coordinator started by boot can wake its waiters."""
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
        """Refuse content while this generation is the published one. A generation already replaced changes nothing.

        This never settles warm-up: its driver settles from what it opened.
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
        published = self._published_token()
        if published is not None and fault[0] != published:
            with self._lock:
                if self._index_fault is fault:
                    self._index_fault = None
            return None
        return fault[1]

    def _published_token(self):
        """Which index is published, or None while its pointer leads nowhere, as during the repair of a damaged one."""
        from daecore.storage.index import pointer

        try:
            return pointer.generation_token(self._serving.config().index_path)
        except pointer.GenerationActivationError:
            return None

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
        from daecore.storage.index import pointer

        published = self._published_token()
        return (published not in (None, self._index_failure_token)
                and pointer.index_exists(self._serving.config().index_path))

    # -------------------------------------------------------------- driver

    def begin(self, *, locked_reason: str | None = None) -> None:
        """Start warm-up once, and again after a repaired index."""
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

        if not self._needs_warmup():
            return
        with self._lock:
            if self._stopped:
                return
            self._phase = PHASE_WARMING

        try:
            started = self._serving.run_background('daecore-readiness-warm', self._warm)
        except Exception as exc:  # noqa: BLE001 - settle readiness even if the worker cannot start
            self._finish(
                PHASE_FAILED, failure_class=FAILURE_STARTUP,
                detail=f'warm-up worker could not start: {exception_text.reason(exc)}',
                repair='daecore doctor',
            )
            return
        if not started:
            # A repaired generation can arrive before the previous failed driver returns.
            self._finish(
                PHASE_FAILED, failure_class=FAILURE_INDEX_UNAVAILABLE,
                detail='previous index warm-up is still finishing', repair='daecore refresh',
            )

    def _needs_warmup(self) -> bool:
        try:
            required, detail = _required_model_posture()
        except Exception as exc:  # noqa: BLE001 - an unreadable profile cannot establish a model-free installation
            required, detail = True, exception_text.reason(exc)
        if not required:
            self._finish(PHASE_READY, posture=POSTURE_MODEL_FREE, detail=detail)
            return False
        if detail is not None:
            self._finish(
                PHASE_FAILED, failure_class=FAILURE_PROFILE_INVALID, detail=detail, repair=_profile_state_repair(),
            )
            return False
        return True

    def _warm(self) -> None:
        try:
            # Hashing a bundle on a cache miss must stay off the listener thread.
            if not self._bundles_ready():
                return
            self._serving.warm()
            self._settle_warmup()
        except IndexUnavailable as exc:
            with self._lock:
                self._index_failure_token = exc.generation_token
            self._finish(
                PHASE_FAILED, failure_class=FAILURE_INDEX_UNAVAILABLE,
                detail=str(exc), repair='daecore refresh',
            )
        except (SchemaMismatchError, EmbedderMismatchError) as exc:
            with self._lock:
                self._index_failure_token = self._index_fault[0] if self._index_fault else None
            self._finish(
                PHASE_FAILED, failure_class=FAILURE_INDEX_FAULT, detail=str(exc), repair=INDEX_FAULT_REPAIR,
            )
        except Exception as exc:  # noqa: BLE001 - classify every failure for waiting callers
            if not self._settled_as_damaged_index():
                self._warmup_failed(exc)

    def _settled_as_damaged_index(self) -> bool:
        """Whether the published index cannot be read, which is then this warm-up's outcome."""
        from daecore.retrieval.damaged_index import is_damaged

        try:
            if not is_damaged(self._serving.config(), every_page=False):
                return False
        except Exception:  # noqa: BLE001 - the failure that ended warm-up is reported instead
            return False
        detail = 'the search index is damaged; your files and memories are not affected'
        token = self._published_token()
        self.record_index_fault(token, detail)
        with self._lock:
            self._index_failure_token = token
        self._finish(PHASE_FAILED, failure_class=FAILURE_INDEX_FAULT, detail=detail, repair=INDEX_FAULT_REPAIR)
        return True

    def _bundles_ready(self) -> bool:
        try:
            missing = _missing_required_bundles(self._serving.config().embedder_model)
        except Exception as exc:  # noqa: BLE001 - integrity is unknown
            missing = f'required model verification failed: {exception_text.reason(exc)}'
        if missing is None:
            return True
        self._models_missing(missing)
        return False

    def _models_missing(self, detail: str) -> None:
        self._finish(PHASE_FAILED, failure_class=FAILURE_MODELS_MISSING, detail=detail, repair=MODEL_REPAIR_COMMAND)

    def _warmup_failed(self, exc: Exception) -> None:
        try:
            refused = _is_staging_refusal(exc)
        except Exception as classification_exc:  # noqa: BLE001 - even the failure types may be unavailable
            self._models_missing(
                f'warm-up failed: {exception_text.reason(exc)}; '
                f'failure classification also failed: {exception_text.reason(classification_exc)}'
            )
            return
        if refused:
            self._models_missing(exception_text.reason(exc))
            return
        self._finish(
            PHASE_FAILED, failure_class=FAILURE_STARTUP,
            detail=f'warm-up failed: {exception_text.reason(exc)}', repair='daecore doctor',
        )

    def _settle_warmup(self) -> None:
        cold = self._serving.cold_component()
        if cold == 'recall-path':
            self._models_missing('recall path failed to open after warm-up')
        elif cold == 'reranker':
            self._finish(
                PHASE_READY, posture=POSTURE_RERANKER_FALLBACK,
                detail='reranker unprimed after warm-up; serving fusion-only',
            )
        else:
            self._finish(PHASE_READY, posture=self._serving.warmed_posture())


def _required_model_posture() -> tuple[bool, str | None]:
    """Only a never-prepared installation may start without models."""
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
    """Only the required embedder can block readiness on missing bytes."""
    from daecore.inference.model.bundle_state import bundle_ready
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
    """Recognize unprepared bytes and a concurrent staging operation."""
    from daecore.inference.model.assets import ModelAssetsReadOnly
    from daecore.inference.model.registry import ModelStagingInProgress

    return isinstance(exc, ModelAssetsReadOnly | ModelStagingInProgress)
