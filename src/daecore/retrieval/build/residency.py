"""Ingest performance records, the residency gate, and progress estimates for a build."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import replace
from pathlib import Path

from daecore import envconf
from daecore.config import Config
from daecore.inference import residency
from daecore.inference.hardware import CPU_PROVIDER
from daecore.inference.memory_budget import MEMORY_BUDGET
from daecore.retrieval import embedders
from daecore.storage.index import metadata, model_policy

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
            prev = json.loads(metadata.get_meta(conn, INGEST_PERF_META) or '{}')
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
        metadata.set_meta(conn, INGEST_PERF_META, json.dumps(prev))
    except Exception:  # noqa: BLE001 — telemetry must never break an ingest
        pass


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


def capture_build_memory(model_id: str, *, embedder_providers=None, classifier_cpu=False):
    """Resolve model bytes and capacities without staging or loading a model."""
    from daecore.inference.execution import MODEL_SCHEDULER
    from daecore.inference.model.registry import embed_bundle, get_embed_spec
    from daecore.inference.providers import bulk_classifier_providers
    from daecore.inference.roles.classifier_artifacts import (
        CLASSIFIER_BUNDLE,
        filter_classifier_providers,
    )

    providers = embedder_providers or embedders.embed_providers_for_model(model_id)
    lead = providers[0] if providers else CPU_PROVIDER
    clf_lead = CPU_PROVIDER if classifier_cpu else filter_classifier_providers(bulk_classifier_providers())[0]
    spec, bundle = get_embed_spec(model_id), embed_bundle(model_id)
    clf = CLASSIFIER_BUNDLE
    device_provider = lead if lead != CPU_PROVIDER else clf_lead

    def need(provider, capacity, bundle, graph, geometry):
        if bundle is None:
            return residency.ModelNeed(None)
        # Immutable manifests supply artifact bytes even before staging. They
        # include external tensor payloads, but not tokenizer/metadata files.
        fallback = sum(item.local_bytes for item in bundle.artifacts
                       if item.local_path == graph or Path(item.local_path).suffix.lower()
                       not in {'.onnx', '.json', '.txt', '.md', '.lock'})
        size = MEMORY_BUDGET.estimate(provider, bundle.dir() / graph,
                                      adapter=capacity.adapter, fallback=fallback)
        workspace = geometry.batch_bytes(1, geometry.max_tokens) if geometry else 0
        return residency.ModelNeed(size, workspace)

    with MODEL_SCHEDULER.hold(operation='build capacity'):
        host = MEMORY_BUDGET.observe(CPU_PROVIDER)
        device = MEMORY_BUDGET.observe(device_provider) if device_provider != CPU_PROVIDER else None
        classifier_capacity = device
        if device is not None and clf_lead not in (CPU_PROVIDER, device_provider):
            classifier_capacity = MEMORY_BUDGET.observe(clf_lead)
            if (not classifier_capacity.known or not device.known
                    or classifier_capacity.adapter != device.adapter):
                device = replace(device, available_bytes=None, attribution='unconfirmed-build-adapter')
            else:
                device = replace(device, available_bytes=min(device.available_bytes, classifier_capacity.available_bytes))
        geometry = dict(spec.batch_geometry).get(lead) if spec else None
        clf_geometry = clf.realization_for(clf_lead).geometry
        host_embedder = need(CPU_PROVIDER, host, bundle, spec.onnx_file if spec else '',
                             geometry if lead == CPU_PROVIDER else None)
        host_classifier = need(CPU_PROVIDER, host, clf.managed_bundle(), 'model.onnx',
                               clf_geometry if clf_lead == CPU_PROVIDER else None)
        device_embedder = need(lead, device, bundle, spec.onnx_file if spec else '', geometry) if device and lead != CPU_PROVIDER else residency.ModelNeed(0)
        device_classifier = (need(clf_lead, classifier_capacity, clf.managed_bundle(), 'model.onnx', clf_geometry)
                             if device and clf_lead != CPU_PROVIDER else residency.ModelNeed(0))
        return residency.BuildMemory(host, device, host_embedder, host_classifier,
                                     device_embedder, device_classifier,
                                     embedder_target='cpu' if lead == CPU_PROVIDER else 'accelerator')


def retire_legacy_profile(config) -> None:
    """Retire the obsolete throughput proof at its former read boundary.

    The build residency owner also serves CLI/daemon preflight. Remove only
    this one retired artifact; an unreadable or locked file never decides fit.
    """
    path = Path(config.index_path).parent / 'residency-profile.json'
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logging.getLogger(__name__).warning('Legacy residency profile cleanup failed: %s', exc)


def _residency_gate(config: Config, build_class, *, embedder_providers=None):
    """Decide model residency for a resource-heavy build BEFORE any model session
    can exist, escalating to the offline maintenance path when a live build
    cannot fit its models.

    Called ahead of workspace resolution on purpose: the admission Stage-3
    embedder is the earliest session a build constructs, so the escalation check
    has to fire before the first `resolve_workspace_config`, or a live build
    could load a model it was about to be told it has no room for. Under an
    already-offline-postured context the daemon is fenced and this build owns the
    machine, but an offline verdict still refuses because the fence cannot
    manufacture memory. DELTA/scoped builds are never gated (an incremental
    update never escalates); see `build_workspace_index`."""
    retire_legacy_profile(config)
    memory = capture_build_memory(
        getattr(config, 'embedder_model', None) or model_policy.EMBED_MODEL,
        embedder_providers=embedder_providers,
        classifier_cpu=envconf.get('DAECORE_RESIDENCY') == 'cpu',
    )
    decision = residency.decide(build_class, memory, override=envconf.get('DAECORE_RESIDENCY'))
    if decision.mode is not residency.ResidencyMode.OFFLINE_REQUIRED:
        return decision

    # A live build hands this verdict to the automatic offline route. A build
    # already inside that route must still refuse: stopping the daemon removes
    # competition but cannot manufacture host RAM or accelerator capacity.
    raise residency.ResidencyEscalationRequired(decision)
