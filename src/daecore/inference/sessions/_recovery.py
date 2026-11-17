"""Demand-driven recovery state belonging to one native worker owner.

A fault's subject is the whole worker or one model. A fenced or suspected
worker generation needs a new worker; a model's own fault needs a fresh
session of that model. Each subject keeps its own episode: the first cause,
the replacement attempt in progress and that subject's failed-attempt wait.
One model's fault therefore never blocks, spends recovery for or retires
another model's session.

A model's fault implicates the worker only on evidence: a second refusal of
an adequately admitted minimum allocation, two models failing with no success
between them, a replacement worker failing before it serves, or a model's
fresh session failing too. That last is the model's own problem when it has
never served in this worker but another model has: a worker shown healthy is
not retired for one model.
"""
from __future__ import annotations

import threading
from collections import OrderedDict, deque
from copy import deepcopy
from dataclasses import replace

from daecore import read_posture
from daecore.inference.execution import (
    operation_seconds,
    request_budget,
    request_failure,
    request_lock,
)
from daecore.inference.failures import AcceleratorError

_RETRY_SECONDS = (2., 5., 15., 60.)
_MODEL_EPISODES = 32
_WORKER = object()  # the worker's episode key; a model's is its path


def recoverable(fault):
    return isinstance(fault, AcceleratorError) and fault.recoverable


def adequate_minimum(fault):
    """An allocation refused although fresh admission measured room for its smallest unit."""
    if not isinstance(fault, AcceleratorError) or not fault.capacity_refused or fault.preflight_refusal:
        return False
    evidence = fault.evidence
    return ((evidence.rows == 1 or evidence.stage == 'construction') and evidence.observed_at_ns is not None
            and evidence.required_bytes is not None and evidence.required_bytes > 0
            and evidence.available_bytes is not None and evidence.available_bytes >= evidence.required_bytes)


class _Episode:
    """One subject's open fault: its first cause, current attempt and wait."""

    def __init__(self, cause, served):
        # A copy, never the raised object, whose traceback keeps caller frames.
        self.cause = cause.copy()
        self.served = served  # real successes in its generation when it opened
        self.attempt = self.counted = 0
        self.building = False
        self.proof = set()  # sessions the current attempt built
        self.failed = 0
        self.retry_at = 0.

    @property
    def generation(self):
        return self.cause.evidence.worker_generation


class WorkerRecovery:
    """One shared replacement owner; health observes it without native work.

    The transport reports native outcomes. Callers provide only replacement
    and unpublished-work callbacks; they do not own retry timers. The gate is
    taken before any model admission or session lock; the state lock is a leaf.
    """

    def __init__(self, owner, clock):
        self.owner, self.clock = owner, clock
        self._gate = threading.Lock()
        self._lock = threading.Lock()
        self._episodes = OrderedDict()
        # Facts about one generation's sessions, which end with it.
        self._generation = None
        self._served = 0
        self._served_models = set()
        self._minimum = {}
        self._attempts = 0
        self._last_success = None
        self._history = deque(maxlen=32)

    def _event(self, action, fault=None):
        entry = {'action': action, 'generation': self.owner.generation, 'at': self.clock()}
        if fault is not None:
            entry.update(code=fault.code, provider=fault.provider, kind=fault.fault_kind,
                         evidence=fault.evidence.payload())
        self._history.append(entry)

    def _enter_locked(self, generation):
        if generation == self._generation:
            return
        self._generation, self._served = generation, 0
        self._served_models, self._minimum = set(), {}
        for key in [key for key, episode in self._episodes.items()
                    if key is not _WORKER and episode.generation != generation]:
            del self._episodes[key]

    def _open_locked(self, subject, fault):
        episode = self._episodes[subject] = _Episode(fault, self._served)
        models = [key for key in self._episodes if key is not _WORKER]
        if len(models) > _MODEL_EPISODES:
            del self._episodes[models[0]]
        self._event('failed', fault)
        return episode

    def _close_locked(self, subject):
        del self._episodes[subject]
        self._event('recovered')

    @staticmethod
    def _copy(episode, recovery):
        return episode.cause.copy(evidence=replace(episode.cause.evidence, recovery=recovery))

    def observe_failure(self, fault, *, model=None, frozen=False):
        """Record a native failure; return the fault the transport raises.

        A worker-wide fault returned here fences its generation. A frozen read
        and a call made for no model (a probe or a release) never escalate:
        suspicion is not containment, and a replacement must wait for an
        ordinary permitted read.
        """
        with self._lock:
            generation = fault.evidence.worker_generation
            self._enter_locked(generation)
            worker = self._episodes.get(_WORKER)
            if fault.worker_invalid:
                if worker is None:
                    self._open_locked(_WORKER, fault)
                elif self._replacing(worker, generation):
                    self._failed_attempt_locked(worker)
                return fault  # a fenced generation keeps its first cause
            if frozen or model is None:
                return fault
            if adequate_minimum(fault):
                return self._suspected_locked(fault, model) if self._repeated_minimum_locked(fault, model) else fault
            if not recoverable(fault):
                return fault
            if worker is not None and self._replacing(worker, generation):
                return self._suspected_locked(fault, model)  # the replacement failed before serving
            episode = self._episodes.get(model)
            if episode is not None and self._replacement_failed(episode, fault):
                if model in self._served_models or not self._served_models:
                    return self._suspected_locked(fault, model)  # nothing shows this worker healthy
                self._failed_attempt_locked(episode)
                return self._copy(episode, 'unresolved')
            if any(key is not _WORKER and key != model and other.generation == generation
                   and other.served == self._served for key, other in self._episodes.items()):
                return self._suspected_locked(fault, model)  # another model failed, with no success since
            if episode is None:
                self._open_locked(model, fault)
            return fault

    @staticmethod
    def _replacing(worker, generation):
        """Whether ``generation`` replaced the worker's failed one and has not served yet."""
        return worker.generation is not None and generation is not None and generation > worker.generation

    @staticmethod
    def _replacement_failed(episode, fault):
        return episode.attempt > episode.counted and (
            fault.evidence.session_id in episode.proof
            or episode.building and fault.evidence.stage == 'construction')

    def _repeated_minimum_locked(self, fault, model):
        evidence = fault.evidence
        previous = self._minimum.get(model)
        self._minimum[model] = evidence
        return (previous is not None and previous.attempt_id != evidence.attempt_id
                and previous.observed_at_ns < evidence.observed_at_ns)

    def _suspected_locked(self, fault, model):
        """Escalate a model's fault to its worker; the model's sessions end with it."""
        suspect = AcceleratorError('gpu_worker_suspect', provider=fault.provider, operation=fault.operation,
                                   detail=fault.detail, evidence=replace(fault.evidence, scope='worker'))
        episode = self._episodes.pop(model, None)
        worker = self._episodes.get(_WORKER)
        if worker is None:
            worker = self._open_locked(_WORKER, suspect)
            if episode is not None and episode.attempt > episode.counted:
                worker.attempt = 1  # the model's failed replacement was this recovery's attempt
        if episode is not None and episode.attempt > episode.counted or self._replacing(
                worker, fault.evidence.worker_generation):
            self._failed_attempt_locked(worker)
        return self._copy(worker, 'unresolved') if worker.failed else suspect

    def _failed_attempt_locked(self, episode):
        """Count the attempt in progress once, however many callers saw it fail."""
        if episode.counted == episode.attempt:
            return
        episode.counted = episode.attempt
        episode.failed += 1
        episode.retry_at = self.clock() + _RETRY_SECONDS[min(episode.failed, len(_RETRY_SECONDS)) - 1]
        self._event('unresolved', episode.cause)

    def observe_success(self, generation, session_id, *, model=None):
        """Real inference completed: it clears its model's fault, and a new worker's."""
        with self._lock:
            if generation != self.owner.generation or not self.owner.generation_is_live(generation):
                return
            self._enter_locked(generation)
            self._served += 1
            self._last_success = self.clock()
            worker = self._episodes.get(_WORKER)
            if worker is not None and (worker.generation is None or generation > worker.generation):
                self._close_locked(_WORKER)
            if model is not None:
                self._served_models.add(model)
                self._minimum.pop(model, None)
                if model in self._episodes:
                    self._close_locked(model)

    def _waiting_locked(self, model):
        now = self.clock()
        return next((episode for episode in (self._episodes.get(_WORKER), self._episodes.get(model))
                     if episode is not None and not episode.building and now < episode.retry_at), None)

    def construction_due(self, model=None):
        """Whether a new session of ``model`` would be admitted now; observes without waiting."""
        with self._lock:
            return self._waiting_locked(model) is None

    def admit_construction(self, model):
        with self._lock:
            if (waiting := self._waiting_locked(model)) is not None:
                raise self._copy(waiting, 'waiting')

    def construct(self, build, *, model):
        """Build a model's session; while it or its worker has a fault, building is that fault's recovery."""
        if read_posture.active():
            raise RuntimeError('a frozen model view cannot construct a session')
        with self._lock:
            episode = self._episodes.get(_WORKER) or self._episodes.get(model)
            cause = None if episode is None else self._copy(episode, episode.cause.evidence.recovery)
        if cause is not None:
            subject = _WORKER if cause.worker_invalid else model
            return self.attempt(cause, lambda _failure: build(), model=model,
                                superseded=lambda _failure: self._closed(subject, episode))
        try:
            return build()
        except AcceleratorError as fault:
            return self.attempt(fault, lambda _failure: build(), model=model)

    def _closed(self, subject, episode):
        with self._lock:
            return self._episodes.get(subject) is not episode

    def attempt(self, fault, rebuild, retry=None, *, model, superseded=None):
        """Replace at most one owner per request, then retry the unpublished unit once.

        A worker-wide fault replaces the worker; a model's own fault, that
        model's session. A caller whose failed owner a concurrent recovery
        already replaced joins it even when its request's replacement is
        spent. Joining still spends it: a later failure in that request
        starts no second chain.
        """
        if not recoverable(fault) or read_posture.active():
            raise fault
        if operation_seconds() <= 0:
            raise request_failure(AcceleratorError('gpu_request_deadline', provider=fault.provider, operation=fault.operation))
        with request_lock(self._gate, provider=fault.provider, availability_wait=False):
            replaced = superseded is not None and superseded(fault)
            failed_generation = fault.evidence.worker_generation
            joined = replaced or (failed_generation is not None and failed_generation < self.owner.generation
                                  and self.owner.generation_is_live(self.owner.generation))
            with self._lock:
                # While its worker is being replaced, any recovery replaces that worker.
                subject = _WORKER if fault.worker_invalid or _WORKER in self._episodes else model
                episode = self._episodes.get(subject)
                if episode is None and not joined:
                    episode = self._open_locked(subject, fault)
                if episode is not None and not replaced and self.clock() < episode.retry_at:
                    raise self._copy(episode, 'waiting')
                budget = request_budget()
                claimed = budget is None or budget.recovery.claim()
                if not joined:
                    if not claimed:
                        raise fault
                    episode.attempt += 1
                    episode.proof = set()
                    self._attempts += 1
                if episode is not None:
                    episode.building = True
                self._event('joined' if joined else 'recovering', fault)
            try:
                session_id = rebuild(fault)
                with self._lock:
                    if episode is not None and self._episodes.get(subject) is episode:
                        episode.proof.add(session_id)
                return retry() if retry is not None else session_id
            except AcceleratorError as failed:
                # Caller expiry, queue pressure, capacity and input refusals do
                # not show that the replacement failed. Native faults do.
                if not recoverable(failed):
                    raise
                with self._lock:
                    unresolved = self._unresolved_locked(subject, episode)
                if unresolved is None:
                    raise
                raise unresolved from failed
            finally:
                if episode is not None:
                    with self._lock:
                        episode.building = False

    def _unresolved_locked(self, subject, episode):
        """Count a failed attempt once; the caller raises its episode's first cause."""
        if episode is not None and self._episodes.get(subject) is episode:
            self._failed_attempt_locked(episode)
            return self._copy(episode, 'unresolved')
        worker = self._episodes.get(_WORKER)  # the model's fault became the worker's
        return None if worker is None else self._copy(worker, 'unresolved')

    def snapshot(self, model=None):
        """The worker's recovery and, given ``model``, that model's own open fault, if any."""
        with self._lock:
            now = self.clock()
            worker = self._episodes.get(_WORKER)
            building = worker is not None and worker.building
            state = {'state': 'recovering' if building else 'degraded' if worker is not None else
                             'ready' if self._last_success is not None else 'warming',
                     'owner_active': building, 'attempts': self._attempts,
                     'failed_recoveries': 0 if worker is None else worker.failed,
                     'retry_after_seconds': 0. if worker is None else max(0., worker.retry_at - now),
                     'last_success_monotonic': self._last_success,
                     'failure': None if worker is None else {
                         'code': worker.cause.code, 'provider': worker.cause.provider,
                         'kind': worker.cause.fault_kind, 'evidence': worker.cause.evidence.payload()},
                     'history': deepcopy(list(self._history))}
            if model is not None:
                own = self._episodes.get(model)
                state['model'] = None if own is None else {
                    'owner_active': own.building, 'failed_recoveries': own.failed,
                    'retry_after_seconds': max(0., own.retry_at - now),
                    'failure': {'code': own.cause.code, 'provider': own.cause.provider,
                                'kind': own.cause.fault_kind}}
            return state
