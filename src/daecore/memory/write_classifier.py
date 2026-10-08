"""Process-wide residency for classification of owned memory writes."""
from __future__ import annotations

import threading

# Write-path classifier. Built once per process by startup warm-up or the
# deferred classification drainer. remember() persists the record and its
# classification obligation without loading this model. An unavailable or
# failed classifier leaves the record without a classifier stamp.
#
# Construction is serialized under _write_classifier_lock and the ONNX session
# is built eagerly while the lock is held (see get_write_classifier). Two
# threads on the lockless lazy path could otherwise each construct an
# InferenceSession on the same instance concurrently. The embedder avoids this
# via its own singleton lock plus a startup warmup; this mirrors that proven path.
#
# The write classifier follows the active profile's write-classification
# placement: CUDA under the CUDA profile (thread-safe sessions; about 20 ms a
# section against 331 ms on CPU), CPU under Vulkan to keep individual writes
# independent of bulk GPU work, and CPU on CPU-only hosts. Inference
# runs in the deferred drainer before its conditional canonical write, so it
# adds no model latency to remember() and holds no canonical writer lock. The
# qualified accelerators agree with the CPU reference to 5.7e-6 in posterior; a
# restamp under the same profile runs the same realization.
_write_classifier = None
_write_classifier_loaded = False
_write_classifier_lock = threading.Lock()


def get_write_classifier():
    """The process-wide write classifier with its inference session already
    built, or None when classification is unavailable or its build failed.

    Construction is serialized and happens at most once. The ONNX session is
    built eagerly here under the lock (via a throwaway classify), so the
    background drainer that calls this always receives a ready
    session and never first-constructs one itself. A late caller racing the
    startup warmup blocks on the lock until the single build finishes rather
    than starting a second concurrent construction.

    A build failure returns None for the life of the process, leaving memories
    without a classifier stamp. It never blocks a write and never
    re-attempts a doomed native build on every subsequent write. Staging
    contention and a temporary accelerator failure are raised instead and
    cache nothing, so a later caller builds once they clear.
    """
    global _write_classifier, _write_classifier_loaded
    if _write_classifier_loaded:
        return _write_classifier
    with _write_classifier_lock:
        if _write_classifier_loaded:
            return _write_classifier
        from daecore.inference.execution import AcceleratorError
        from daecore.inference.model.registry import ModelStagingInProgress
        from daecore.inference.providers import write_classifier_providers
        from daecore.inference.roles import classifier as _cc
        # The role's placement chooses the provider. This singleton is built
        # on the warmup thread and run from the deferred drainer on other
        # threads. Eager construction prevents concurrent first calls from
        # building duplicate sessions.
        clf = None
        try:
            from daecore.inference.profile import ModelRole

            clf = _cc.load_default(
                providers=write_classifier_providers(),
                role=ModelRole.WRITE_CLASSIFICATION,
                resident=True,
            )
            if clf is not None:
                clf.classify('warmup')  # force the ONNX session build here,
                                        # under the lock, on the warming thread
        except ModelStagingInProgress:
            # Another process is staging the bundle: not a failed build, so
            # nothing is cached and the next caller tries again once the
            # staging has finished. The outbox drainer treats this as a
            # store-wide wait that spends no record's attempt budget.
            raise
        except AcceleratorError as exc:
            if exc.temporary:
                # Queued or cooling GPU work: nothing is cached, and the drainer
                # waits it out without spending the record's attempt budget.
                raise
            clf = None  # a lasting device fault is cached like any failed build
        except Exception:  # noqa: BLE001 — build failure (resolve/detect/load
            # OR the warmup classify) must never block a write. Degrade to None
            # and cache it (loaded=True below) so the doomed build is not
            # re-attempted on every subsequent write.
            clf = None
        _write_classifier = clf
        _write_classifier_loaded = True
    return _write_classifier


def warm_write_classifier() -> None:
    """Pre-build the write classifier's inference session at daemon startup so
    the WAL drainer never first-constructs it on the hot path. Fail-soft —
    callers run this off the critical bind/readiness path."""
    try:
        get_write_classifier()
    except Exception:  # noqa: BLE001 — startup warmup must never abort serve
        pass


def write_classifier_resident() -> bool:
    """Observe a successfully prepared classifier without starting model work."""
    return _write_classifier_loaded and _write_classifier is not None


__all__ = ["get_write_classifier", "warm_write_classifier", "write_classifier_resident"]
