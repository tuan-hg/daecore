"""Ingest performance records, the residency gate, and progress estimates for a build."""
from __future__ import annotations

import json
import time
from pathlib import Path

from daecore import envconf
from daecore.config import Config
from daecore.inference import residency
from daecore.inference.accelerator import probe_memory_snapshot
from daecore.retrieval import embedders
from daecore.storage.index import connections, model_policy, profiles

# Per-chunk ingest throughput telemetry (`daecore_meta.ingest_perf`), read by
# the doctor's `ingest-perf` check to catch silent throughput regressions
# (Vulkan spilling to CPU, provider/driver fallback, governor throttling).
INGEST_PERF_META = 'ingest_perf'
# Segments smaller than this are dropped: ms/chunk over a handful of chunks is
# model-warmup noise, not throughput signal.
_INGEST_PERF_MIN_CHUNKS = 64


def _ingest_perf_sig(embedder_model: str, classifier=None) -> str:
    """Identity of the perf-relevant stack for `ingest_perf` telemetry:
    embedder, its sequence window, execution-provider kind, classifier
    artifact. The regression baseline resets whenever any of these change —
    slower ms/chunk under a NEW stack is a new baseline, not a regression."""
    # Filtered through the registry exclusions so the recorded stack matches
    # what embedding actually runs on — a sig that says 'cuda' while the int8
    # graph runs CPU would baseline the wrong stack.
    provs = embedders.embed_providers_for_model(embedder_model) or []
    kind = 'vulkan' if 'WebGpuExecutionProvider' in provs else (
        'cuda' if 'CUDAExecutionProvider' in provs else 'cpu')
    clf_ver = str(getattr(classifier, 'version', None) or '-')
    return f'{embedder_model}|seq{embedders._embedder_seq_len(embedder_model)}|{kind}|{clf_ver}'


def _record_ingest_perf(
    conn, sig: str, *,
    embed_ms: float | None = None, embed_n: int = 0,
    classify_ms: float | None = None, classify_n: int = 0,
) -> None:
    """Record per-chunk ingest throughput into `daecore_meta.ingest_perf` and
    fold the best-known values forward under the current stack signature. The
    doctor's `ingest-perf` check compares the last run against the best under
    the SAME signature; a changed signature resets the baseline. `*_ms` are
    per-chunk milliseconds; segments under `_INGEST_PERF_MIN_CHUNKS` chunks
    are dropped as warmup noise. Telemetry only: never raises into ingest."""
    try:
        rec_embed = embed_ms is not None and embed_n >= _INGEST_PERF_MIN_CHUNKS
        rec_cls = classify_ms is not None and classify_n >= _INGEST_PERF_MIN_CHUNKS
        if not (rec_embed or rec_cls):
            return
        try:
            prev = json.loads(profiles.get_meta(conn, INGEST_PERF_META) or '{}')
        except ValueError:
            prev = {}
        if not isinstance(prev, dict) or prev.get('sig') != sig:
            prev = {'sig': sig}
        best = dict(prev.get('best') or {})
        last: dict = {}
        if rec_embed:
            last.update(embed_ms=round(embed_ms, 2), embed_n=embed_n)
            best['embed_ms'] = round(min(best.get('embed_ms', embed_ms), embed_ms), 2)
        if rec_cls:
            last.update(classify_ms=round(classify_ms, 2), classify_n=classify_n)
            best['classify_ms'] = round(
                min(best.get('classify_ms', classify_ms), classify_ms), 2,
            )
        prev.update(last=last, best=best, ts=int(time.time()))
        profiles.set_meta(conn, INGEST_PERF_META, json.dumps(prev))
    except Exception:  # noqa: BLE001 — telemetry must never break an ingest
        pass


# A measured per-chunk ingest time is a regression when it runs this many times
# slower than the best under the same stack — the same factor the doctor's
# `ingest-perf` watchdog uses, so a coresident build only counts as "proven"
# when its throughput is within the range the operator would not be warned about.
_RESIDENCY_PERF_REGRESS_FACTOR = 3.0


def _coresident_perf_not_degraded(
    last_ms: float | None,
    best_ms: float | None,
    *,
    factor: float = _RESIDENCY_PERF_REGRESS_FACTOR,
) -> bool:
    """True when this build's measured per-chunk time is not a regression.

    A missing measurement (`last_ms is None`) cannot prove health, so it is
    never "not degraded"; a missing prior baseline (`best_ms is None`) means a
    real measurement is itself the proof. Otherwise health mirrors the doctor's
    ingest-perf watchdog: within `factor` x the recorded best."""
    if last_ms is None:
        return False
    if best_ms is None:
        return True
    return last_ms <= factor * best_ms


# Progress is cost-weighted, not item-count-weighted. The embed pass runs
# longest chunks first for bounded batching; a raw chunk counter samples the most
# expensive bucket first and badly overstates ETA. These constants are rough
# steady-state timing weights, not telemetry: they only need to preserve the
# order of magnitude between short embeds, full-window embeds, and classifier
# texts so ETA extrapolates from comparable work units.
_INGEST_EST_CHARS_PER_TOKEN = 3.0
_INGEST_PROGRESS_UNIT_SCALE = 10
_INGEST_PROGRESS_EMBED_MIN_MS = 16.0
_INGEST_PROGRESS_EMBED_MAX_MS = 120.0
_INGEST_PROGRESS_CLASSIFY_MS = 90.0


def _estimate_embed_progress_units(
    text: str, model_id: str | None = None,
) -> int:
    """Estimated progress cost for embedding one text.

    The tokenizer is intentionally not invoked here: this runs during planning,
    before models load. The char/token estimate is the same conservative one
    used for ingestion progress. Units are proportional to expected
    steady-state milliseconds, scaled to integers for :class:`term.Progress`.
    """
    return _estimate_embed_progress_units_from_len(len(text or ''), model_id)


def _estimate_embed_progress_units_from_len(
    n_chars: int, model_id: str | None = None,
) -> int:
    """`_estimate_embed_progress_units` from a character count alone — for
    callers sizing a bar from `LENGTH(content)` without hydrating the text."""
    window = max(1, embedders._embedder_seq_len(model_id))
    est_seq = int(max(0, n_chars) / _INGEST_EST_CHARS_PER_TOKEN) + 2
    est_seq = max(8, min(window, est_seq))
    # Interpolate from a short-text floor to full-window cost. This is not a
    # benchmark; it prevents the first longest-first slice from representing the
    # whole job and keeps short-chunk-heavy tails from looking cost-free.
    frac = min(1.0, max(0.0, est_seq / window))
    ms = _INGEST_PROGRESS_EMBED_MIN_MS + (
        (_INGEST_PROGRESS_EMBED_MAX_MS - _INGEST_PROGRESS_EMBED_MIN_MS) * frac
    )
    return max(1, int(round(ms * _INGEST_PROGRESS_UNIT_SCALE)))


def _estimate_classify_progress_units(n_texts: int) -> int:
    """Estimated progress cost for classifying ``n_texts`` logical sections."""
    return max(0, int(n_texts)) * int(
        round(_INGEST_PROGRESS_CLASSIFY_MS * _INGEST_PROGRESS_UNIT_SCALE)
    )


def _residency_profile_path(config: Config) -> Path:
    """Home-derived residency-profile location, shared by the build gate (reader)
    and the post-build measured writer. Sits beside the served index so the
    reader in the gate and the writer after a proven build resolve the same
    path from the same config."""
    return Path(config.index_path).parent / 'residency-profile.json'


def _residency_gate(config: Config, build_class, *, embedder_providers=None):
    """Decide model residency for a resource-heavy build BEFORE any model session
    can exist, escalating to the offline maintenance path when a live build
    cannot fit its models.

    Called ahead of workspace resolution on purpose: the admission Stage-3
    embedder is the earliest session a build constructs, so the escalation check
    has to fire before the first `resolve_workspace_config`, or a live build
    could load a model it was about to be told it has no room for. The one
    resolution that precedes the gate is the re-embed content-drift check: it
    keeps `embed_for_admission` False, so no session exists, and its verdict
    decides which build class is gated. Under an
    already-offline-postured context the daemon is fenced and this build owns the
    machine, but an offline verdict still refuses because the fence cannot
    manufacture memory. DELTA/scoped builds are never gated (an incremental
    update never escalates); see `build_workspace_index`."""
    snapshot = probe_memory_snapshot(refresh=True)
    vram_reserve, ram_reserve = residency.resolve_reserves(snapshot)
    profile = residency.load_residency_profile(_residency_profile_path(config))
    # Consult a stored coresidency proof only when it was measured under THIS
    # build's embedder. perf_sig is '{embedder_model}|seq...|kind|clf': the
    # embedder id is known here, but the classifier/provider tail is not (no
    # session exists yet at the gate), so a prefix match on the embedder id is
    # the honest gate-time consistency check. A model swap otherwise leaves a
    # stale proof that would wrongly widen a constrained host to coresident.
    profile = residency.profile_for_embedder(
        profile,
        getattr(config, 'embedder_model', None),
    )
    providers = embedder_providers or embedders.embed_providers_for_model(
        getattr(config, 'embedder_model', None) or model_policy.EMBED_MODEL,
    )
    decision = residency.decide(
        build_class,
        snapshot,
        vram_reserve_mb=vram_reserve,
        ram_reserve_mb=ram_reserve,
        profile=profile,
        override=envconf.get('DAECORE_RESIDENCY'),
        embedder_target=residency.embedder_target_for_providers(providers),
    )
    if decision.mode is not residency.ResidencyMode.OFFLINE_REQUIRED:
        return decision

    # A live build hands this verdict to the automatic offline route. A build
    # already inside that route must still refuse: stopping the daemon removes
    # competition but cannot manufacture host RAM or accelerator capacity.
    raise residency.ResidencyEscalationRequired(decision)


def _read_ingest_perf_record(index_path) -> dict | None:
    """The stored `ingest_perf` telemetry record from a served index, or None.

    Read-only and best-effort: an absent index, an unreadable meta, or malformed
    JSON all collapse to None so the residency-profile decision degrades to 'no
    baseline' rather than crashing a build."""
    try:
        path = Path(index_path)
        if not path.exists():
            return None
        conn = connections.open_db(str(path))
        try:
            raw = profiles.get_meta(conn, INGEST_PERF_META)
        finally:
            conn.close()
        if not raw:
            return None
        rec = json.loads(raw)
        return rec if isinstance(rec, dict) else None
    except Exception:  # noqa: BLE001 — baseline read must never break a build
        return None


def _maybe_write_residency_profile(
    config: Config, classifier, *, measured: dict, prior_perf: dict | None,
) -> None:
    """Persist a measured coresidency proof after a healthy coresident build.

    Health mirrors the doctor's ingest-perf convention: a measured per-chunk
    time (with at least `_INGEST_PERF_MIN_CHUNKS` chunks, so warmup noise is
    excluded) that has not regressed against the pre-build best recorded under
    the SAME stack signature. No measured embed throughput ⇒ nothing is proven ⇒
    no profile is written (so tiny stub builds never write one)."""
    sig = _ingest_perf_sig(config.embedder_model, classifier)
    prior_best: dict = {}
    if isinstance(prior_perf, dict) and prior_perf.get('sig') == sig:
        prior_best = dict(prior_perf.get('best') or {})

    embed_n = int(measured.get('embed_n') or 0)
    embed_last = measured.get('embed_ms') if embed_n >= _INGEST_PERF_MIN_CHUNKS else None
    if not _coresident_perf_not_degraded(embed_last, prior_best.get('embed_ms')):
        return  # unmeasured or regressed embed throughput ⇒ not proven
    classify_n = int(measured.get('classify_n') or 0)
    classify_last = (
        measured.get('classify_ms') if classify_n >= _INGEST_PERF_MIN_CHUNKS else None
    )
    if classify_last is not None and not _coresident_perf_not_degraded(
        classify_last, prior_best.get('classify_ms')
    ):
        return  # classify regressed ⇒ not proven

    residency.save_residency_profile(
        _residency_profile_path(config),
        residency.ResidencyProfile(
            version=residency.RESIDENCY_PROFILE_VERSION,
            perf_sig=sig,
            coresident_proven=True,
            measured_at=time.time(),
        ),
    )
