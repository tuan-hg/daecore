"""Serving interface for the comprehension classifier.

The classifier reads a span of prose and emits the content-type facet SET it
asserts — {trap, decision, rule, design} — plus the full per-facet posterior
map. It is the meaning-level replacement for path-based routing: stamps come
from what the text SAYS, never from where it lives. Provenance (authority,
epistemic class) stays deterministic-bridge-only; the classifier writes WHAT,
never WHERE-FROM.

Serving contract (matches the promoted evaluation instrument exactly):
  - pairwise NLI cross-encoder (DebertaV2ForSequenceClassification, 2-label);
  - premise = first PREMISE_CHARS characters of the text, hypothesis = the
    per-facet sentence in FACET_HYPOTHESES, truncation='only_first',
    max_length=MAX_LEN;
  - posterior = softmax(logits)[entailment].

Every stamp stores ALL facet posteriors plus the classifier/τ versions, so
re-thresholding is a metadata operation — never a re-classify. The write path
uses the recall-leaning τ table; sub-threshold facets stay on the shelf
(present in posteriors, absent from the stamped set) and are admitted only by
expansion or explicit ask.

The model is OPT-IN: `DAECORE_COMPREHENSION_CLASSIFIER_DIR` must point at a
trained model directory, and the inference dependencies (torch, transformers)
must be installed. When either is missing, `load_default()` returns None and
callers degrade to deterministic stamping — fail-soft, never fail-broken.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from daecore import envconf
from daecore.memory.coordinates import CLASSIFIER_FACETS

# The asserted facets (single taxonomy source: memory/coordinates.py), in
# instrument order. `observation` is the residual stamp when nothing clears
# its threshold — general pool, never routed.
FACETS: tuple[str, ...] = CLASSIFIER_FACETS

# Per-facet NLI hypotheses — load-bearing instrument constants. The pinned τ
# tables below were calibrated against EXACTLY these strings; changing a word
# invalidates every threshold.
FACET_HYPOTHESES: dict[str, str] = {
    'trap': 'This text warns about a specific bug, mistake, or pitfall.',
    'decision': 'This text records a decision that chooses one option over alternatives, with a reason.',
    'rule': 'This text states a rule, convention, or invariant that must be followed.',
    'design': 'This text describes how an artifact, system, mechanism, schema, or procedure is structured or works.',
}

PREMISE_CHARS = 1100
MAX_LEN = 320
BATCH_SIZE = 48

# Pinned thresholds, frozen with the promoted artifact. Two operating points:
# the recall-leaning table (write path — stamps lean toward recall; precision
# is recovered read-side by ranking) and the contract table (the per-facet
# precision-contract tiers).
TAU_RECALL_LEANING: dict[str, float] = {
    'trap': 0.8161, 'decision': 0.4082, 'rule': 0.9730, 'design': 0.9868,
}
TAU_CONTRACT: dict[str, float] = {
    'trap': 0.8655, 'decision': 0.8986, 'rule': 0.9730, 'design': 0.9868,
}
TAU_VERSION_RECALL_LEANING = 'ship_v2.1-recall'
TAU_VERSION_CONTRACT = 'ship_v2.1-contract'


@dataclass(frozen=True)
class FacetStamps:
    """One classification: the thresholded facet set + the full evidence.

    `content_types` holds the facets whose posterior cleared τ (sorted), or
    `('observation',)` when none did — there is no abstain/empty stamp from
    the classifier; low-margin content is an observation by definition.
    `posteriors` always carries every facet, thresholded or not.
    """
    content_types: tuple[str, ...]
    posteriors: dict[str, float]
    classifier_version: str
    tau_version: str


def _resolve_entailment_index(label2id: dict) -> int:
    """The entailment class index, resolved case-insensitively. Fails CLOSED:
    a model whose labels don't identify an entailment class must never serve
    stamps — for NLI heads, index 0 is commonly the contradiction class, so a
    silent default would INVERT every posterior and mis-route recall."""
    for label, idx in (label2id or {}).items():
        if str(label).strip().lower() == 'entailment':
            return int(idx)
    raise ValueError(
        f'model config has no entailment label (label2id={label2id!r}); '
        f'refusing to serve facet stamps from an unidentifiable head'
    )


def stamps_from_posteriors(
    posteriors: dict[str, float],
    *,
    tau: dict[str, float],
    classifier_version: str,
    tau_version: str,
) -> FacetStamps:
    """Threshold a posterior map into a FacetStamps. Pure — re-thresholding a
    stored posterior map goes through here, identical to a fresh classify."""
    core = tuple(sorted(f for f in FACETS if posteriors.get(f, 0.0) >= tau[f]))
    if not core:
        core = ('observation',)
    return FacetStamps(
        content_types=core,
        posteriors={f: round(float(posteriors.get(f, 0.0)), 6) for f in FACETS},
        classifier_version=classifier_version,
        tau_version=tau_version,
    )


class ComprehensionClassifier:
    """Cross-encoder classifier over a local model directory.

    Lazy: torch/transformers import and model load happen on first classify,
    never at construction, so config/doctor paths can hold an instance without
    paying the multi-second import. Thread-safety follows the underlying
    model's eval-mode inference (no gradient state); callers serialize writes
    anyway (single drainer / single indexer pass).
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        tau: dict[str, float] | None = None,
        tau_version: str = TAU_VERSION_RECALL_LEANING,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.tau = dict(tau) if tau is not None else dict(TAU_RECALL_LEANING)
        self.tau_version = tau_version
        self._model = None
        self._tokenizer = None
        self._entail_idx: int | None = None
        self._version: str | None = None

    @property
    def version(self) -> str:
        """Artifact identity: directory name + weights-hash prefix. Computed
        from the weights file so a silently swapped model cannot keep stamping
        under the old version string."""
        if self._version is None:
            tag = self.model_dir.name
            weights = self.model_dir / 'model.safetensors'
            if weights.exists():
                h = hashlib.sha256()
                with open(weights, 'rb') as f:
                    for block in iter(lambda: f.read(1 << 20), b''):
                        h.update(block)
                tag = f'{tag}@{h.hexdigest()[:8]}'
            self._version = tag
        return self._version

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self._model = (
            AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
            .to(device)
            .eval()
        )
        self._device = device
        self._entail_idx = _resolve_entailment_index(self._model.config.label2id)

    def classify(self, text: str) -> FacetStamps:
        return self.classify_batch([text])[0]

    def classify_batch(self, texts: list[str]) -> list[FacetStamps]:
        """Classify a batch of texts. One batched forward pass per facet."""
        self._load()
        import torch

        premises = [(t or '')[:PREMISE_CHARS] for t in texts]
        posteriors: list[dict[str, float]] = [{} for _ in texts]
        with torch.no_grad():
            for facet in FACETS:
                hypothesis = FACET_HYPOTHESES[facet]
                for start in range(0, len(premises), BATCH_SIZE):
                    batch = premises[start:start + BATCH_SIZE]
                    enc = self._tokenizer(
                        batch,
                        [hypothesis] * len(batch),
                        truncation='only_first',
                        max_length=MAX_LEN,
                        padding=True,
                        return_tensors='pt',
                    ).to(self._device)
                    probs = torch.softmax(
                        self._model(**enc).logits.float(), -1
                    )[:, self._entail_idx].cpu().numpy()
                    for offset, p in enumerate(probs):
                        posteriors[start + offset][facet] = float(p)
        version = self.version
        return [
            stamps_from_posteriors(
                p, tau=self.tau,
                classifier_version=version, tau_version=self.tau_version,
            )
            for p in posteriors
        ]


def available() -> bool:
    """True when a model directory is configured, exists, and the inference
    dependencies import. Cheap enough for doctor/status paths."""
    model_dir = envconf.get('DAECORE_COMPREHENSION_CLASSIFIER_DIR')
    if not model_dir or not Path(str(model_dir)).is_dir():
        return False
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def load_default() -> ComprehensionClassifier | None:
    """The configured classifier, or None when unavailable (unset directory,
    missing path, or missing inference dependencies). Callers treat None as
    'stamp deterministically only' — the degraded mode is the pre-classifier
    behavior, never an error."""
    if not available():
        return None
    return ComprehensionClassifier(str(envconf.get('DAECORE_COMPREHENSION_CLASSIFIER_DIR')))


__all__ = [
    'BATCH_SIZE', 'ComprehensionClassifier', 'FACETS', 'FACET_HYPOTHESES',
    'FacetStamps', 'MAX_LEN', 'PREMISE_CHARS',
    'TAU_CONTRACT', 'TAU_RECALL_LEANING',
    'TAU_VERSION_CONTRACT', 'TAU_VERSION_RECALL_LEANING',
    'available', 'load_default', 'stamps_from_posteriors',
]
