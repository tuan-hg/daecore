"""Shared model preparation: download, verify, and functionally probe.

One operation prepares the three configured model roles, and every surface
that needs prepared models — the ``daecore models prepare`` command, install,
update, and Doctor repair — calls these functions rather than owning a
private staging path. (The daemon is not among them: it recovers the
embedder and reranker on first use through the staging layer directly, and
the classifier is acquired only through these preparation surfaces.)

Preparation is an on-disk concern: bytes are delivered through the shared
managed-artifact layer, verified against exact registered manifests, and
probed with one minimal inference per role. Nothing here loads a model into
the daemon or claims the daemon is warm — in-memory residency belongs to the
daemon's own background loading.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from pathlib import Path

from daecore.inference.model.assets import quiet_hub_download

PREPARE_READY = "ready"
PREPARE_DEGRADED = "degraded"
PREPARE_FAILED = "failed"

_STATE_SEVERITY = {PREPARE_READY: 0, PREPARE_DEGRADED: 1, PREPARE_FAILED: 2}


@dataclass(frozen=True, slots=True)
class RolePrepareOutcome:
    """What actually happened to one role: ready, degraded, or failed."""

    role: str
    state: str
    detail: str


@dataclass(frozen=True, slots=True)
class PrepareResult:
    """Honest aggregate of one preparation run.

    ``state`` is the worst per-role outcome: a run in which any requested
    component failed is ``failed``, one serving a documented degraded posture
    (reranker without a supported accelerator, classifier unavailable) is
    ``degraded``, and only a run with every role verified and probed is
    ``ready``.
    """

    roles: tuple[RolePrepareOutcome, ...]

    @property
    def state(self) -> str:
        return max(
            (outcome.state for outcome in self.roles),
            key=lambda state: _STATE_SEVERITY[state],
            default=PREPARE_READY,
        )


def _probe_embedder(instance, *, expected_dim: int | None = None) -> None:
    """Execute one real embedding and reject incomplete or non-finite output."""
    vectors = list(instance.embed(['Daecore model readiness probe.']))
    if len(vectors) != 1:
        raise RuntimeError('embedder functional probe returned the wrong vector count')
    vector = list(vectors[0])
    if not vector or not all(math.isfinite(float(value)) for value in vector):
        raise RuntimeError('embedder functional probe returned an invalid vector')
    if expected_dim is not None and len(vector) != expected_dim:
        raise RuntimeError(
            'embedder functional probe returned dimension '
            f'{len(vector)}, expected {expected_dim}'
        )


def _probe_reranker(instance, *, batch_size: int | None = None) -> None:
    """Execute one complete rerank and require one finite score per passage."""
    size = batch_size or int(getattr(instance, 'batch_size', 16))
    warmup_inputs = getattr(instance, 'warmup_inputs', None)
    if callable(warmup_inputs):
        query, passages = warmup_inputs(batch_size=size)
    else:
        query = 'probe retrieval query'
        passages = [
            'Probe context passage for local retrieval inference.'
            for _ in range(size)
        ]
    scores = list(instance.rerank(query, passages, batch_size=size))
    if len(scores) != len(passages) or not all(
        math.isfinite(float(score)) for score in scores
    ):
        raise RuntimeError('reranker functional probe returned invalid scores')


def prepare_embedder(model_id: str) -> None:
    """Deliver the configured embedder's bytes and prove they load and serve.

    ``daecore/``-prefixed ids construct the LoRA embedder from its
    bring-your-own directory; registered ids stage through the managed layer
    and then construct the exact fastembed serving shape. Raises on any
    failure — the embedder is required."""
    quiet_hub_download()
    if model_id.startswith('daecore/'):
        from daecore.inference.lora_embedder import LORA_EMBED_DIM, LoraOnnxEmbedder
        _probe_embedder(LoraOnnxEmbedder(), expected_dim=LORA_EMBED_DIM)
        return

    from fastembed import TextEmbedding

    from daecore.inference.model.registry import get_embed_spec, register_embed_model
    specific_path = register_embed_model(model_id)
    kwargs = {'specific_model_path': specific_path} if specific_path else {}
    spec = get_embed_spec(model_id)
    _probe_embedder(
        TextEmbedding(model_id, **kwargs),
        expected_dim=spec.dim if spec is not None else None,
    )


def prepare_reranker(model_id: str) -> None:
    """Deliver the configured reranker's realization and execute one probe.

    Stages the release-fixed realization selected for this host's providers,
    constructs the exact serving session, and runs a real full-envelope rerank
    whose scores must be complete and finite. Raises
    :class:`~daecore.inference.lora_reranker.RerankerProviderUnavailable` when
    no supported provider exists — the caller treats that as the documented
    fusion-only degradation, not a failure."""
    quiet_hub_download()
    if model_id.startswith('daecore/'):
        from daecore.inference.lora_reranker import make_reranker
        from daecore.inference.providers import rerank_providers
        # Probe the session shape the searcher actually serves from. Omitting
        # providers builds a CPU session (LoraOnnxReranker defaults to CPU),
        # so the GPU-first session the searcher constructs would still pay its
        # full cold-start cost on the first live query.
        instance = make_reranker(
            model_id=model_id,
            providers=rerank_providers(),
        )
        _probe_reranker(instance)
        return

    from fastembed.rerank.cross_encoder import TextCrossEncoder
    _probe_reranker(TextCrossEncoder(model_id))


def prepare_classifier() -> None:
    """Deliver the classifier bundle and execute one CPU functional probe.

    Raises on staging or probe failure; the CALLER decides whether that is a
    failure or the documented deterministic-stamping degradation — this
    function never swallows the evidence."""
    from daecore import envconf
    from daecore.inference.assurance_provider import _probe_onnx_graph
    from daecore.inference.classifier import (
        _ensure_classifier_staged,
        available,
    )

    quiet_hub_download()
    override = envconf.get('DAECORE_CLASSIFIER_DIR')
    if override:
        # Bring-your-own bundle: nothing to download; prove it resolves, and
        # when it is ONNX-shaped run the same functional probe the managed
        # bundle gets. A torch-checkpoint bundle has no graph to probe, so
        # resolution (architecture + dependencies) is the honest maximum.
        if not available():
            raise RuntimeError(
                'configured DAECORE_CLASSIFIER_DIR does not resolve to a '
                'servable classifier bundle'
            )
        onnx_graph = Path(str(override)) / 'model.onnx'
        if onnx_graph.is_file() and not _probe_onnx_graph(onnx_graph):
            raise RuntimeError(
                'classifier functional probe failed for the configured '
                'DAECORE_CLASSIFIER_DIR bundle'
            )
        return
    staged = _ensure_classifier_staged()
    if not _probe_onnx_graph(staged / 'model.onnx'):
        raise RuntimeError('classifier functional probe failed')


@contextlib.contextmanager
def _null_observe(role: str, detail: str):
    yield lambda outcome: None


def prepare_models(config, *, observe=None) -> PrepareResult:
    """Prepare every configured role; report what actually happened.

    THE preparation orchestration: ``daecore models prepare``, install,
    update, and Doctor repair all run their roles through this function, so
    the same fault yields the same on-disk state everywhere. The allow-list
    refusal raises ``ValueError`` before any network use — callers surface it
    as a failure with the offending id. Per-role outcomes never collapse into
    a blanket success: a failed embedder fails the run and stops it (nothing
    downstream can serve without one); a hard reranker failure fails the run
    but the classifier still executes; a provider-gated reranker or an
    unstageable classifier degrades the run.

    ``observe`` customizes progress presentation only: ``observe(role,
    detail)`` must return a context manager entered around that role's work,
    whose value is called with the final :class:`RolePrepareOutcome` before
    exit. No exception escapes into the observer — classification into
    outcomes happens here, once."""
    from daecore import storage
    from daecore.inference.lora_reranker import RerankerProviderUnavailable

    observe = observe or _null_observe
    embedder = str(config.embedder_model)
    reranker = str(config.reranker_model)
    storage._check_model_allowed(
        embedder, storage.ALLOWED_EMBEDDER_MODELS, 'embedder',
    )
    storage._check_model_allowed(
        reranker, storage.ALLOWED_RERANKER_MODELS, 'reranker',
    )
    outcomes: list[RolePrepareOutcome] = []

    def _run(role: str, detail: str, work, classify_failure) -> RolePrepareOutcome:
        with observe(role, detail) as report:
            try:
                work()
                outcome = RolePrepareOutcome(role, PREPARE_READY, detail)
            except Exception as exc:  # noqa: BLE001 — the outcome record carries the evidence
                try:
                    outcome = classify_failure(exc)
                except Exception:  # noqa: BLE001 — a broken classifier must not
                    # mask the original failure or leave `outcome` unbound
                    outcome = RolePrepareOutcome(
                        role, PREPARE_FAILED, f'{detail}: {exc}'
                    )
            report(outcome)
        outcomes.append(outcome)
        return outcome

    result = _run(
        'embedder',
        embedder,
        lambda: prepare_embedder(embedder),
        lambda exc: RolePrepareOutcome(
            'embedder', PREPARE_FAILED, f'{embedder}: {exc}'
        ),
    )
    if result.state == PREPARE_FAILED:
        return PrepareResult(tuple(outcomes))

    def _classify_reranker(exc: Exception) -> RolePrepareOutcome:
        if isinstance(exc, RerankerProviderUnavailable):
            return RolePrepareOutcome(
                'reranker',
                PREPARE_DEGRADED,
                f'skipped: {exc}; search will serve fusion-only',
            )
        return RolePrepareOutcome('reranker', PREPARE_FAILED, f'{reranker}: {exc}')

    _run('reranker', reranker, lambda: prepare_reranker(reranker), _classify_reranker)
    _run(
        'classifier',
        'classifier',
        prepare_classifier,
        lambda exc: RolePrepareOutcome(
            'classifier',
            PREPARE_DEGRADED,
            f'staging failed ({exc}); facet stamping degraded',
        ),
    )
    return PrepareResult(tuple(outcomes))


__all__ = [
    "PREPARE_DEGRADED",
    "PREPARE_FAILED",
    "PREPARE_READY",
    "PrepareResult",
    "RolePrepareOutcome",
    "prepare_classifier",
    "prepare_embedder",
    "prepare_models",
    "prepare_reranker",
]
