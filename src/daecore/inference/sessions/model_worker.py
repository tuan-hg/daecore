"""Model sessions that run in processes of their own, so a native crash cannot take the service down."""
from __future__ import annotations

import atexit
import math
import threading
import time
import uuid
import weakref
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from daecore import read_posture
from daecore.inference import execution
from daecore.inference.execution import (
    GPU_PROVIDERS,
    NATIVE_OPERATION_SECONDS,
    final_inference_batch,
    request_budget,
    request_lock,
)
from daecore.inference.failures import AcceleratorError, FailureEvidence, is_capacity_refusal
from daecore.inference.hardware import CPU_PROVIDER, WEBGPU_PROVIDER

from . import worker_process
from ._recovery import WorkerRecovery, adequate_minimum, recoverable
from ._session_interface import SessionInterface, _NodeArg
from ._worker_client import _WorkerClient
from ._worker_protocol import ModelWorkerCrashed, ModelWorkerError, _valid_seconds

# One process serves every GPU session and another every CPU session, so CPU work outlives a failed device. Each
# client owns its process, its recovery and its queued releases. Both take turns in the user's one model queue.
_GPU_WORKER = _WorkerClient(worker_main=worker_process.serve, provider='GPU')
_CPU_WORKER = _WorkerClient(worker_main=worker_process.serve, provider=CPU_PROVIDER)
_SESSIONS: weakref.WeakSet = weakref.WeakSet()


def _worker_for(providers) -> _WorkerClient:
    """The worker for this provider chain. The CPU worker never loads accelerator libraries."""
    if providers and providers[0] in GPU_PROVIDERS:
        return _GPU_WORKER
    if providers and all(provider == CPU_PROVIDER for provider in providers):
        return _CPU_WORKER
    raise ValueError(f'no model worker runs a session on {list(providers)}')


def _model_key(model_path) -> str:
    """The model a worker session runs, as recovery tells one model from another."""
    return str(Path(model_path).resolve())


def recovery_snapshot(provider: str, model_path=None):
    """The recovery of ``provider``'s worker and, given a model file, that model's own; starts nothing."""
    return _worker_for([provider]).recovery.snapshot(None if model_path is None else _model_key(model_path))


def restart_model_workers() -> None:
    """Stop both workers and forget their recovery, as a new process would.

    For a caller that changed the files a worker loads: what failed before shows nothing about the next one.
    """
    for client in (_GPU_WORKER, _CPU_WORKER):
        client.shutdown()
        client.recovery = WorkerRecovery(client, time.monotonic)


def cpu_models_unused_for() -> float | None:
    """How many seconds the CPU worker has built and run no model, or None while it does not run."""
    return _CPU_WORKER.unused_seconds()


def unload_unused_cpu_models(idle_seconds: float) -> bool:
    """Stop the CPU worker if it has run no model for ``idle_seconds``. The next use of a model loads it again."""
    return _CPU_WORKER.unload_unused(idle_seconds)


def load_unloaded_models() -> None:
    """Load every open model again that was unloaded for lack of use."""
    for session in list(_SESSIONS):
        session.load_unloaded()


def needs_session_rebuild(exc: BaseException, provider: str) -> bool:
    """Whether a failure costs the session: its process is gone, or Vulkan ran out of memory while it ran."""
    if isinstance(exc, AcceleratorError):
        if isinstance(exc, ModelWorkerCrashed) or exc.worker_invalid:
            return True
        if exc.preflight_refusal:
            return False
    return provider == WEBGPU_PROVIDER and is_capacity_refusal(exc)


def _release_remote_session(worker: _WorkerClient, owned: dict[str, Any]) -> None:
    with owned['lock']:
        session_id, generation = owned.pop('session_id', None), owned.pop('generation', None)
    if session_id is not None:
        worker.release('release_session', {'session_id': session_id}, generation=generation)


def _checked_run(result) -> tuple[list, float]:
    """The outputs and native seconds of a finished run."""
    if not isinstance(result, dict) or set(result) != {'outputs', 'native_seconds'}:
        raise ModelWorkerError('Model worker returned invalid session output')
    outputs, seconds = result['outputs'], result['native_seconds']
    if not isinstance(outputs, list) or not _valid_seconds(seconds):
        raise ModelWorkerError('Model worker returned invalid session output')
    return outputs, seconds


def _capacity(reading):
    """None for a reading that is missing or malformed."""
    from daecore.inference.memory_budget import Capacity

    try:
        return None if reading is None else Capacity(**reading)
    except (TypeError, ValueError):
        return None


class _SessionRetired(Exception):
    """A borrower retired this proxy's session after the caller checked it."""


class WorkerSession:
    """InferenceSession-shaped proxy backed by the worker that runs its provider chain."""

    worker_served = True

    def __init__(
        self,
        model_path: str | Path,
        *,
        providers: list[str],
        intra_op_threads: int | None = None,
        disable_cpu_fallback: bool = False,
        operation_timeout_sec: float = NATIVE_OPERATION_SECONDS,
        geometry=None,
    ) -> None:
        self._model_path = _model_key(model_path)
        self._requested_providers = list(providers)
        self._worker = _worker_for(self._requested_providers)
        self._recipe = {
            'model_path': self._model_path,
            'providers': self._requested_providers,
            'geometry': asdict(geometry) if geometry is not None else None,
            'options': {'disable_cpu_fallback': bool(disable_cpu_fallback), 'intra_op_threads': intra_op_threads},
        }
        self._operation_timeout_sec = float(operation_timeout_sec)
        if not math.isfinite(self._operation_timeout_sec) or self._operation_timeout_sec <= 0:
            raise ValueError('Model worker operation timeout must be finite and positive')
        self._rebuild_required = True
        self._session_id = self._generation = None
        self._interface: SessionInterface | None = None
        self._timing = threading.local()
        self._state_lock = threading.RLock()
        self._owned: dict[str, Any] = {'lock': threading.Lock()}
        self._finalizer = weakref.finalize(self, _release_remote_session, self._worker, self._owned)
        # At interpreter exit the client ends the whole process. A finalizer must not start cleanup threads then.
        self._finalizer.atexit = False
        _SESSIONS.add(self)
        self._create_remote()

    @property
    def unloaded(self) -> bool:
        """Whether this session ended because nothing used its worker. It is no fault: the next run builds it again."""
        return self._generation is not None and self._generation <= self._worker.unloaded_generation

    @property
    def _must_build(self) -> bool:
        return self._rebuild_required or self.unloaded

    def load_unloaded(self) -> None:
        if self._finalizer.alive and self.unloaded:
            self._create_remote()

    def _require_open(self) -> None:
        if not self._finalizer.alive:
            raise ValueError('model session is closed')

    def _create_remote(self):
        return self._worker.recovery.construct(self._build, model=self._model_path)

    def _build(self):
        """Create this proxy's session, unless a concurrent borrower already did.

        Queued releases finish first, because their cleanup needs a turn in the model queue of its own.
        """
        if not self._must_build:
            return self._session_id
        provider = self._requested_providers[0]
        self._worker.prepare_construction(provider, self._model_path)
        with self._admission('create_session') as ticket, request_lock(
            self._state_lock, provider=provider, availability_wait=False,
        ):
            if not self._must_build:
                return self._session_id
            return self._create_once(ticket)

    def _create_once(self, ticket):
        self._require_open()
        session_id = uuid.uuid4().hex
        result, generation = self._worker.request(
            'create_session', {'session_id': session_id, **self._recipe}, timeout_sec=self._operation_timeout_sec,
            start=True, provider=self._requested_providers[0], ticket=ticket, model=self._model_path,
        )
        self._own(session_id, generation)
        interface = self._read_interface(result)
        with self._owned['lock']:
            if not self._finalizer.alive:
                raise ValueError('model session was closed during construction')
            self._session_id, self._generation = session_id, generation
            self._interface = interface
            self._rebuild_required = False
        return session_id

    def _own(self, session_id, generation) -> None:
        """Own the new session before its description is read, so that a refusal or a close releases it.

        Closing takes only this short lock and never waits for a native call.
        """
        with self._owned['lock']:
            if not self._finalizer.alive:
                self._worker.release('release_session', {'session_id': session_id}, generation=generation)
                raise ValueError('model session was closed during construction')
            self._owned.update({'session_id': session_id, 'generation': generation})

    def _read_interface(self, result) -> SessionInterface:
        try:
            interface = SessionInterface.read(result)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self._refuse_session('Model worker returned invalid session metadata', exc)
        if self._interface is not None and not interface.used_like(self._interface):
            # The role checked the interface of its first session only.
            self._refuse_session('The model interface changed when its session was replaced')
        return interface

    def _refuse_session(self, detail, cause=None):
        self.close()
        raise ModelWorkerError(detail, code='gpu_provider_failed', fault_kind='non_retryable',
            provider=self._requested_providers[0], operation='session construction',
            evidence=FailureEvidence(stage='construction')) from cause

    @property
    def scorer(self) -> str | None:
        return self._interface.scorer

    def get_providers(self) -> list[str]:
        return list(self._interface.providers)

    def get_provider_options(self) -> dict[str, dict[str, str]]:
        return {name: dict(options) for name, options in self._interface.provider_options.items()}

    def get_inputs(self) -> list[_NodeArg]:
        return list(self._interface.inputs)

    def get_outputs(self) -> list[_NodeArg]:
        return list(self._interface.outputs)

    @property
    def execution_identity(self):
        if not self._finalizer.alive or not self._worker.generation_is_live(self._generation):
            return None
        if self._rebuild_required:
            return None
        return self._session_id, self._generation

    def _admission(self, operation):
        """A turn in the model queue. Take it before this proxy's lock: then index work that waits for a turn never
        holds up a search, and whoever holds the lock never waits for the running call."""
        return execution.MODEL_SCHEDULER.dispatch(provider=self._requested_providers[0], operation=operation)

    @contextmanager
    def _turn(self, operation):
        with self._admission(operation) as ticket, request_lock(
            self._state_lock, provider=self._requested_providers[0],
        ):
            self._require_open()
            yield ticket

    def _call(self, operation, payload, *, ticket, model=None):
        """One request to the session this proxy holds now."""
        result, _generation = self._worker.request(
            operation, {'session_id': self._session_id, **payload}, timeout_sec=self._operation_timeout_sec,
            start=False, generation=self._generation, provider=self._requested_providers[0], ticket=ticket, model=model,
        )
        return result

    def device_memory(self):
        """The serving worker's memory budget, or None when it cannot be read now. run() reports a lost worker."""
        self._require_open()
        budget = request_budget()
        if budget is not None and budget.wait_remaining <= 0:
            return None  # no time to measure; the owner plans one conservative row
        try:
            with self._turn('session_memory') as ticket:
                if self._must_build:
                    return None  # nothing to measure until the next use builds a session
                reading = self._call('session_memory', {}, ticket=ticket)
        except AcceleratorError:
            return None
        return _capacity(reading)

    def run(self, output_names, feeds):
        try:
            return self._run_current(output_names, feeds, build=self._create_remote)
        except AcceleratorError as fault:
            failure = fault
        if adequate_minimum(failure):
            # One more attempt with fresh admission tells a passing refusal from a lasting one.
            self._retire_unusable(failure)
            try:
                return self._run_current(output_names, feeds, build=self._create_remote)
            except AcceleratorError as fault:
                failure = fault
        if not recoverable(failure):
            self._retire_unusable(failure)
            raise failure
        # The retry already runs inside recovery, so it builds directly.
        return self._worker.recovery.attempt(
            failure, self._replace_remote,
            lambda: self._run_current(output_names, feeds, build=self._build),
            model=self._model_path, superseded=self._superseded)

    def _retire_unusable(self, failure):
        # A frozen read keeps the session it holds, because it cannot build another.
        if needs_session_rebuild(failure, self._requested_providers[0]) and not read_posture.active():
            self._retire(failure)

    def _run_current(self, output_names, feeds, *, build):
        """Run on the current session, building or joining its replacement first."""
        while True:
            if self._must_build:
                build()
            try:
                return self._run_checked(output_names, feeds)
            except _SessionRetired:
                continue

    def _run_checked(self, output_names, feeds):
        with self._turn('run_session') as ticket:
            if self._must_build:
                raise _SessionRetired
            result = self._call(
                'run_session', {'output_names': output_names, 'feeds': feeds, 'final_batch': final_inference_batch()},
                ticket=ticket, model=self._model_path)
        outputs, self._timing.seconds = _checked_run(result)
        return outputs

    @property
    def last_run_seconds(self) -> float | None:
        return getattr(self._timing, 'seconds', None)

    def _produced(self, fault):
        """Whether ``fault`` came from this proxy's current session; unknown origin counts."""
        origin = (fault.evidence.session_id, fault.evidence.worker_generation)
        return origin in {(None, None), (self._session_id, self._generation)}

    def _superseded(self, fault):
        """Whether a borrower already replaced the session that produced ``fault``."""
        with request_lock(self._state_lock, provider=self._requested_providers[0], availability_wait=False):
            return self.execution_identity is not None and not self._produced(fault)

    def _retire(self, fault):
        """Release the session that produced ``fault``; the next use builds another."""
        with request_lock(self._state_lock, provider=self._requested_providers[0], availability_wait=False):
            if self._rebuild_required or not self._produced(fault):
                return  # already retired, or a borrower replaced it
            self._rebuild_required = True
            _release_remote_session(self._worker, self._owned)

    def _replace_remote(self, fault):
        self._retire(fault)
        return self._build()

    def close(self) -> None:
        """Release the session without waiting for a running call, which keeps its turn until it ends."""
        self._finalizer()


def create_resident_session(
    model_path: str | Path,
    *,
    providers: list[str],
    intra_op_threads: int | None = None,
    disable_cpu_fallback: bool = False,
    operation_timeout_sec: float = NATIVE_OPERATION_SECONDS,
    geometry=None,
):
    """A serving session in the worker for its provider chain, which admits its memory by ``geometry``."""
    if intra_op_threads is not None and not worker_process.is_count(intra_op_threads):
        raise ValueError('thread count must be a positive integer or null')
    return WorkerSession(
        model_path,
        providers=providers,
        intra_op_threads=intra_op_threads,
        disable_cpu_fallback=disable_cpu_fallback,
        operation_timeout_sec=operation_timeout_sec,
        geometry=geometry,
    )


atexit.register(_GPU_WORKER.shutdown)
atexit.register(_CPU_WORKER.shutdown)

__all__ = [
    "WorkerSession",
    "ModelWorkerCrashed",
    "ModelWorkerError",
    "cpu_models_unused_for",
    "create_resident_session",
    "load_unloaded_models",
    "recovery_snapshot",
    "restart_model_workers",
    "unload_unused_cpu_models",
]
