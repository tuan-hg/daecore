"""Content-free health observations and their bounded process caches."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from daecore import exception_text
from daecore.daemon.identity import (
    runtime_fingerprint,
)
from daecore.observability.rolling import search_timeouts
from daecore.relay_support.diagnostics import stderr_note
from daecore.relay_support.protocol import RELAY_PROTOCOL_VERSION
from daecore.runtime_contracts import provider_label
from daecore.server import attachments as server_attachments
from daecore.server.auth_gate import (
    refusal_snapshot,
)
from daecore.server.lifecycle import existing_context, get_context
from daecore.server.review_health import document_review

# ---------------------------------------------------------------------------
# Health snapshot — /health endpoint payload builder
# ---------------------------------------------------------------------------

_ACCEL_INFO_CACHE: dict | None = None

_ACCEL_INFO_DONE = False

# Serializes first-call detection: without it, concurrent /health GETs during
# startup each spawn the (blocking, subprocess-heavy) accelerator probe.
_ACCEL_INFO_LOCK = threading.Lock()

# The managed hosts' sandbox principals: planned once at daemon start and
# re-planned in the background when a host artifact changes on disk (see
# `host_sandboxes_cached`).
_HOST_SANDBOXES_LOCK = threading.Lock()

_HOST_SANDBOXES_STAMP: tuple | None = None

_HOST_SANDBOXES_CACHE: tuple[tuple[str, str], ...] = ()

_HOST_SANDBOXES_PLANNING = False

_LAST_INDEX_DURATION_CACHE_LOCK = threading.Lock()

_LAST_INDEX_DURATION_CACHE_KEY: tuple[str, int] | None = None

_LAST_INDEX_DURATION_CACHE_VALUE: float | None = None

def _execution_profile_health() -> dict | None:
    """The profile authority's snapshot for `/health`; never raises.

    Cheap by construction (see `status_snapshot`): one stat against a parsed
    memo plus in-memory breaker state. `None` means the snapshot itself could
    not be produced — a distinct, visible state rather than a fabricated one.
    """
    try:
        from daecore.inference.profile import status_snapshot

        return status_snapshot(include_live=True)
    except Exception:  # noqa: BLE001 — /health must always render
        return None


def _host_artifact_stamp() -> tuple:
    """Path and mtime of every host artifact the setup inventory manages.

    Which hosts Daecore manages changes only when one of these files does,
    so the stamp is the invalidation key for the sandbox set below. A path
    that cannot be resolved or read stamps as absent rather than failing
    the read.
    """
    from daecore.setup.hosts import HOST_INTEGRATIONS

    stamp: list[tuple[str, int | None]] = []
    for entry in HOST_INTEGRATIONS:
        for artifact in entry.artifacts:
            try:
                paths = entry.artifact_paths(artifact)
            except ValueError:
                stamp.append((f'{entry.key}:{artifact.relpath}', None))
                continue
            for path in paths:
                try:
                    stamp.append((str(path), path.stat().st_mtime_ns))
                except OSError:
                    stamp.append((str(path), None))
    return tuple(stamp)


def _plan_host_sandboxes(stamp: tuple) -> None:
    """Plan the managed hosts' sandboxes and publish them for ``stamp``.

    A planning fault trusts no sandbox, so its grant then reads as exposure
    rather than as silently private.
    """
    global _HOST_SANDBOXES_CACHE, _HOST_SANDBOXES_PLANNING, _HOST_SANDBOXES_STAMP
    from daecore.setup.assurance_provider import managed_sandbox_grants

    sandboxes = managed_sandbox_grants()
    with _HOST_SANDBOXES_LOCK:
        _HOST_SANDBOXES_CACHE = sandboxes
        _HOST_SANDBOXES_STAMP = stamp
        _HOST_SANDBOXES_PLANNING = False


def _home_posture():
    """The home's private-file posture, with the sandboxes this process last planned."""
    from daecore.paths import home
    from daecore.security.posture import judge_home_posture

    try:
        config = get_context().config()
    except Exception:  # noqa: BLE001 - a declared grant then reads as exposure
        config = None
    return judge_home_posture(home(), config=config, host_sandboxes=host_sandboxes_cached())


def _report_home_posture() -> None:
    """Report a Windows home that is not private, once host sandboxes are known.

    Windows access-control lists can be judged only with the managed hosts'
    sandbox principals, so the warning waits for that plan and uses the same
    judgment as an authenticated health read. serve's boot check repairs and
    reports POSIX posture itself.
    """
    if os.name != 'nt':
        return
    try:
        report = _home_posture()
    except Exception as exc:  # noqa: BLE001 - posture is observed; boot never depends on it
        stderr_note(f"daecore: home posture unverified ({exc})")
        return
    if not report.private:
        stderr_note(f"daecore: home posture not private ({report.concerns})")


def host_sandboxes_cached(
    *,
    wait: bool = False,
    platform: str = os.name,
) -> tuple[tuple[str, str], ...]:
    """Sandbox principals of the managed hosts, as ``(principal, label)``.

    Deciding which hosts are managed plans the whole host inventory, which
    parses every host file — seconds on a large Codex ``config.toml`` — far
    beyond what an authenticated ``/health`` read may cost while ``status``
    and the relay poll it. The daemon therefore plans once at start
    (``wait=True``) and a read never plans: it compares the host artifacts'
    mtimes with the planned stamp, and a moved artifact starts one
    background re-plan while the read serves the last planned set, so a
    ``daecore setup`` that connects a host is recognised on a later read
    without a restart. Only Windows has host sandboxes to recognise; an
    unreadable inventory, or a process that never planned, trusts none.
    """
    global _HOST_SANDBOXES_PLANNING
    if platform != 'nt':
        return ()
    try:
        stamp = _host_artifact_stamp()
    except Exception:  # noqa: BLE001 - an unreadable inventory trusts no sandbox
        return ()
    with _HOST_SANDBOXES_LOCK:
        if stamp == _HOST_SANDBOXES_STAMP:
            return _HOST_SANDBOXES_CACHE
        if _HOST_SANDBOXES_PLANNING and not wait:
            return _HOST_SANDBOXES_CACHE
        _HOST_SANDBOXES_PLANNING = True
        current = _HOST_SANDBOXES_CACHE
    if wait:
        _plan_host_sandboxes(stamp)
        with _HOST_SANDBOXES_LOCK:
            return _HOST_SANDBOXES_CACHE
    serving = existing_context()
    try:
        started = serving is not None and serving.run_background(
            'daecore-host-sandboxes', lambda: _plan_host_sandboxes(stamp),
        )
    except Exception as exc:  # noqa: BLE001 - a later health read retries an unavailable worker
        started = False
        stderr_note(f'daecore: host sandbox planning deferred ({exc})')
    if not started:
        with _HOST_SANDBOXES_LOCK:
            _HOST_SANDBOXES_PLANNING = False
    return current


def accelerator_info_cached() -> dict | None:
    """Accelerator providers/label, detected ONCE per process and cached.

    The accelerated-provider set + GPU hardware are static for a daemon's
    lifetime, but `detect_accelerator_status()` spawns blocking subprocesses
    (nvidia-smi, PowerShell Get-CimInstance, an onnxruntime probe). Re-running
    it on every `/health` GET would stall the asyncio event loop — and the
    `/health` route is exactly what the visibility surfaces (status, the refresh
    notice) poll on a 1s budget. Detect once, reuse.
    """
    global _ACCEL_INFO_CACHE, _ACCEL_INFO_DONE
    if _ACCEL_INFO_DONE:  # fast path: settled state needs no lock
        return _ACCEL_INFO_CACHE
    with _ACCEL_INFO_LOCK:
        if _ACCEL_INFO_DONE:  # re-check: another thread may have detected it while this thread waited
            return _ACCEL_INFO_CACHE
        try:
            from daecore.inference.accelerator import (
                detect_accelerator_status as _detect_accel,
            )
            detected = _detect_accel()
            provs = list(detected.accelerated_providers)
            label = (
                ', '.join(provider_label(p, platform=detected.platform) for p in provs) if provs else 'CPU'
            )
            _ACCEL_INFO_CACHE = {'providers': provs, 'label': label, 'device': detected.gpu_hardware_detail,
                                 'driver': detected.gpu_driver}
        except Exception as exc:  # noqa: BLE001 - health reports no accelerator rather than failing
            # Cached for the process lifetime, so say once why it is missing.
            stderr_note(f'daecore: accelerator detection failed ({exception_text.reason(exc)})')
            _ACCEL_INFO_CACHE = None
        _ACCEL_INFO_DONE = True
        return _ACCEL_INFO_CACHE


def _accelerator_info_snapshot() -> dict | None:
    """Return only a settled accelerator observation; never run detection.

    ``/health`` is the relay's process-identity boundary and is polled on a
    short timeout. It must not synchronously spawn hardware probes. The
    background boot thread owns cache population; until then the optional
    field is honestly unavailable.
    """
    return _ACCEL_INFO_CACHE if _ACCEL_INFO_DONE else None


def _read_generation_state() -> tuple[int | None, float | None]:
    """The served index generation and when its pointer was installed.

    Deliberately CHEAP: this reads the generation pointer — a few dozen bytes
    of JSON — and never opens the index. `/health` is polled on a ~1s budget by
    the status and refresh-notice surfaces, so an index open (or worse, an
    integrity check) on this path would stall the event loop.

    The index location comes from the already-published daemon config when
    there is one, read WITHOUT the construction lock. That lock is held
    across the multi-second model/store construction in server/lifecycle, so
    acquiring it here would stall a /health GET through a cold load — the same
    lock-free discipline the model_residency block follows. The read is a
    single atomic attribute lookup on already-published state. Before the
    config is published, the installation default location is used.

    Deliberately NOT memoized, unlike the accelerator block above: that is
    static for a process lifetime, whereas the generation changes on every
    flip. Caching it would make the one field whose purpose is observing flips
    report a stale generation.
    """
    from daecore.storage.index.generations import (
        observed_index_base,
        served_generation_state,
    )

    try:
        base = get_context().snapshot().index_path or observed_index_base()
    except Exception:  # noqa: BLE001 — /health must stay serializable
        return (None, None)
    return served_generation_state(base)


def build_health_snapshot(*, include_private: bool = True) -> dict:
    """Compose the /health response payload.

    Public process identity must not wait for private configuration, model,
    or index work. Only authenticated readers build those diagnostics.

    Pulls demand-lifetime and drain state from their singletons, plus the last
    update event via the update-history reader. Failure-tolerant: optional
    sub-components that raise degrade to ``None`` so /health stays
    serializable even when one subsystem is broken.
    """
    context = get_context()
    serving = context.snapshot()
    identity = _identity_block(serving)
    if not include_private:
        return identity
    uptime = max(0.0, time.monotonic() - serving.started_mono)

    # daecore_home exposes the daemon's resolved DAECORE_HOME so external
    # callers (notably the shadow-replay smoke harness) can defend against the
    # singleton-attach trap: when a launcher silently reuses a stale daemon
    # bound to the right port but the wrong DAECORE_HOME, this field makes
    # the mismatch detectable without admin-route access.
    from daecore.paths import home as _daecore_home_path
    from daecore.security.lock_state import snapshot as _lock_snapshot

    _locked = _lock_snapshot()

    # Each section degrades on its own, so /health stays JSON-serializable even
    # when one subsystem is broken.
    models_warm = _models_warm()
    model_residency = _model_residency(serving)

    # Static per process — detected once + cached so /health never re-spawns the
    # GPU-detection subprocesses on the event loop.
    accelerator_info = _accelerator_info_snapshot()

    # Served-generation observability. Pointer-only read: no index open, no
    # memoization (see _read_generation_state).
    generation, last_flip = _read_generation_state()

    live_updates = _live_updates()
    attachments_block = _attachments_block()
    in_flight = _in_flight()
    readiness_block = _readiness_block()
    refusals = _read_refusals()
    posture_block = _posture_block()
    review = None if _locked.locked else document_review.observe(context)

    return {
        **identity,
        'daecore_home': str(_daecore_home_path()),
        'uptime_sec': uptime,
        'in_flight': in_flight,
        'attachments': attachments_block,
        'readiness': readiness_block,
        # Why memory and document tools refuse now, from the gate that refuses them.
        'read_refusals': refusals,
        # Content-free refusal tallies from the authentication gate.
        'transport': refusal_snapshot(),
        'posture': posture_block,
        'document_review': review,
        'last_index_duration_ms': _read_last_index_duration_ms(
            served_generation=generation,
        ),
        'models_warm': models_warm,
        'model_residency': model_residency,
        'accelerator': accelerator_info,
        # The execution-profile authority's bounded snapshot: persisted state
        # (one stat against a parse memo) plus this process's live breaker
        # state. No hashing, no hardware probes, no model execution.
        'execution_profile': _execution_profile_health(),
        # Each model's live state, from the producer MCP health reads.
        'models': _model_states(),
        # Searches that ran out of time in a row, recall and the search command alike.
        'search_timeouts': search_timeouts(),
        **({'labeling': serving.labeling} if serving.labeling is not None else {}),
        # Which index generation is served, and when its pointer was installed
        # (the last atomic flip). None before anything is published, and in the
        # fail-closed state where the pointer no longer resolves.
        'generation': generation,
        'last_flip': last_flip,
        'live_updates': live_updates,
        'locked': {
            'active': _locked.locked,
            'reason': _locked.reason,
            'recovery': (
                'check the OS keychain, then run `daecore doctor`'
                if _locked.locked else None
            ),
        },
    }


def _identity_block(serving) -> dict:
    """The public process identity the relay and launcher recognize a daemon by."""
    drain_block: dict
    try:
        from daecore.daemon.drain import get_controller as _drain_get
        controller = _drain_get()
        drain_block = {'state': controller.state.value}
    except Exception as exc:  # noqa: BLE001 - the identity stays readable; drain state reads unknown
        drain_block = {'state': 'unknown', 'error': str(exc)}

    from daecore import __version__

    return {
        'pid': os.getpid(),
        'version': __version__,
        'runtime_fingerprint': runtime_fingerprint(),
        'protocol_version': RELAY_PROTOCOL_VERSION,
        'started_at': serving.started_wall,
        'drain': drain_block,
    }


def _model_states() -> dict | None:
    try:
        from daecore.server.model_health import model_states

        return model_states(get_context().model_serving())[0]
    except Exception:  # noqa: BLE001 - /health stays serializable when one subsystem is broken
        return None


def _models_warm() -> bool:
    try:
        return bool(get_context().is_warm())
    except Exception:  # noqa: BLE001 - health remains available; an unreadable context reads cold
        return False


def _model_residency(serving) -> dict:
    """Which model components are resident, as explanatory status only."""
    # These must NEVER feed a resource budget: the free-memory probe
    # (daecore.retrieval.resource_posture) is the sole authority on whether a
    # build fits. Read WITHOUT the construction lock: that lock is held across
    # the multi-second model/store construction in server/lifecycle, so acquiring
    # it here would stall a /health GET through a cold load. Each read is a single
    # atomic `is not None` check on already-published state, safe to observe
    # lock-free — the same lock-free shape as the models_warm read.
    try:
        _embedder_resident = serving.embedder_resident
        _searcher_resident = serving.searcher_resident
        _reranker_resident = serving.reranker_resident
        _classifier_resident = serving.classifier_resident
    except Exception:  # noqa: BLE001 — /health must stay serializable if state is broken
        _embedder_resident = _reranker_resident = _searcher_resident = _classifier_resident = False
    from daecore.classifier.installation import installed

    return {
        'embedder': _embedder_resident,
        # The reranker is owned by SemanticSearcher but initializes and primes
        # independently. A resident session alone cannot claim warmth because
        # Vulkan can defer material work until first inference.
        'reranker': _reranker_resident,
        # Compatibility/readiness component. It is not counted as an inference
        # model by the human formatter.
        'searcher': _searcher_resident,
        # Held only while the labeler has work.
        **({'classifier': _classifier_resident} if installed() else {}),
    }


def _live_updates() -> dict | None:
    try:
        return get_context().watchers.snapshot()
    except Exception:  # noqa: BLE001 - health remains available if watcher state is broken
        return None


def _attachments_block() -> dict | None:
    """Demand-lifetime facts: content-free counts and posture, never lease ids or tokens."""
    registry = server_attachments.attachment_registry()
    try:
        return registry.snapshot() if registry is not None else None
    except Exception:  # noqa: BLE001 - health leaves out a block it cannot read
        return None


def _in_flight() -> int:
    try:
        from daecore.daemon.drain import get_controller as _inflight_get
        return _inflight_get().active_request_count
    except Exception:  # noqa: BLE001 - health remains available if drain state is broken
        return 0


def _read_refusals() -> list[dict] | None:
    try:
        from daecore.server.content_access import read_refusals

        return [refusal.payload() for refusal in read_refusals()]
    except Exception:  # noqa: BLE001 - unknown, which is never an empty list
        return None


def _readiness_block() -> dict | None:
    try:
        return get_context().readiness.snapshot().payload()
    except Exception:  # noqa: BLE001 - health leaves out a block it cannot read
        return None


def _posture_block() -> dict | None:
    """Private filesystem posture of the home, relay directory, and pidfile.

    Observed on authenticated reads so Doctor and ``status`` see an exposure
    the moment it appears; never repaired from here.
    """
    try:
        return _home_posture().as_dict()
    except Exception as exc:  # noqa: BLE001 - health reports the posture failure instead of failing
        return {'error': str(exc)}


def _load_last_index_duration_ms(index_path: Path) -> tuple[bool, float | None]:
    """Return ``(stable_read, value)`` from one read-only index open."""
    try:
        from daecore.storage.index import connections
        from daecore.storage.index.generations import index_exists

        if not index_exists(index_path):
            return True, None
        from daecore.retrieval.build.global_build import LAST_INDEX_DURATION_MS_META

        # The daemon is reading the generation it serves, so a live WAL is the
        # normal state. The forensic default would refuse it and health would
        # report an unstable read on every healthy index.
        conn = connections.open_db_readonly(index_path, allow_wal=True)
        try:
            row = conn.execute(
                'SELECT value FROM daecore_meta WHERE key = ?',
                (LAST_INDEX_DURATION_MS_META,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return True, None
        try:
            return True, float(row[0])
        except (TypeError, ValueError):
            return True, None
    except Exception:  # noqa: BLE001 - health remains available on an index fault
        return False, None


def _read_last_index_duration_ms(
    *,
    served_generation: int | None = None,
) -> float | None:
    """Read one immutable generation's build duration without SQLite writes.

    Opening an encrypted index is too expensive for every ``/health`` poll.
    A published generation is immutable, so its duration can be retained until
    the generation pointer changes. Reads without a generation remain
    uncached because they lack that invalidation proof.
    """
    from daecore.security.lock_state import snapshot as _lock_snapshot

    if _lock_snapshot().locked:
        return None
    try:
        config = get_context().config()
        index_path = Path(config.index_path)
    except Exception:  # noqa: BLE001 — /health must survive broken index/config state.
        return None

    if served_generation is None:
        return _load_last_index_duration_ms(index_path)[1]

    cache_key = (
        os.path.normcase(str(index_path.absolute())),
        int(served_generation),
    )
    global _LAST_INDEX_DURATION_CACHE_KEY, _LAST_INDEX_DURATION_CACHE_VALUE
    with _LAST_INDEX_DURATION_CACHE_LOCK:
        if _LAST_INDEX_DURATION_CACHE_KEY == cache_key:
            return _LAST_INDEX_DURATION_CACHE_VALUE
        stable_read, value = _load_last_index_duration_ms(index_path)
        if stable_read:
            _LAST_INDEX_DURATION_CACHE_KEY = cache_key
            _LAST_INDEX_DURATION_CACHE_VALUE = value
        return value
