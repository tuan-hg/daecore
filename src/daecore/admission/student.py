"""Fast selective classifier for Stage-2 document admission.

The packaged model is a small word n-gram TF-IDF logistic readout. It has no
runtime ML dependency: training and model selection live in the evaluation
tooling, while this module performs the frozen transform and score directly.
Only high-confidence predictions decide a file. Out-of-distribution or
borderline samples abstain for the semantic Stage-3 gate.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from typing import Literal

StudentBand = Literal["admit", "reject", "abstain"]

_SCHEMA = "daecore.admission-student.v1"
_RESOURCE = "data/admission_student.json"
_PROVENANCE_RESOURCE = "data/admission_student.provenance.json"
_PROVENANCE_SCHEMA = "daecore.admission-student-provenance.v1"
_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


@dataclass(frozen=True)
class StudentScore:
    """One selective prediction from the admission student."""

    knowledge_probability: float
    known_feature_fraction: float
    band: StudentBand


@dataclass(frozen=True)
class StudentModel:
    """Validated, dependency-free representation of the packaged readout."""

    features: tuple[str, ...]
    idf: tuple[float, ...]
    coefficient: tuple[float, ...]
    intercept: float
    reject_probability_max: float | None
    admit_probability_min: float
    known_feature_fraction_min: float
    fingerprint: str
    training_receipt: Mapping[str, object]
    _feature_index: Mapping[str, int] = field(repr=False, compare=False)

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> StudentModel:
        """Validate and load one frozen model payload."""

        if payload.get("schema") != _SCHEMA:
            raise ValueError("unsupported admission student schema")
        analyzer = payload.get("analyzer")
        expected_analyzer = {
            "kind": "word-ngram",
            "lowercase": True,
            "ngram_range": [1, 2],
            "binary_term_frequency": True,
            "l2_normalize": True,
        }
        if analyzer != expected_analyzer:
            raise ValueError("unsupported admission student analyzer")

        features_raw = payload.get("features")
        idf_raw = payload.get("idf")
        coefficient_raw = payload.get("coefficient")
        if not all(isinstance(value, list) for value in (
            features_raw, idf_raw, coefficient_raw,
        )):
            raise ValueError("admission student vectors must be JSON arrays")
        features = tuple(str(value) for value in features_raw)
        if not features or any(not value for value in features):
            raise ValueError("admission student features must be non-empty")
        if len(set(features)) != len(features):
            raise ValueError("admission student features must be unique")
        try:
            idf = tuple(float(value) for value in idf_raw)
            coefficient = tuple(float(value) for value in coefficient_raw)
            intercept = float(payload["intercept"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("admission student weights are malformed") from exc
        if len(features) != len(idf) or len(features) != len(coefficient):
            raise ValueError("admission student vector lengths differ")
        if not all(math.isfinite(value) and value > 0.0 for value in idf):
            raise ValueError("admission student IDF values must be finite and positive")
        if not all(math.isfinite(value) for value in (*coefficient, intercept)):
            raise ValueError("admission student weights must be finite")

        thresholds = payload.get("thresholds")
        if not isinstance(thresholds, Mapping):
            raise ValueError("admission student thresholds are missing")
        try:
            admit_min = float(thresholds["admit_probability_min"])
            known_min = float(thresholds["known_feature_fraction_min"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("admission student thresholds are malformed") from exc
        reject_raw = thresholds.get("reject_probability_max")
        try:
            reject_max = None if reject_raw is None else float(reject_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("admission student reject threshold is malformed") from exc
        if not (
            0.0 <= admit_min <= 1.0
            and 0.0 <= known_min <= 1.0
            and all(math.isfinite(value) for value in (admit_min, known_min))
            and (
                reject_max is None
                or (math.isfinite(reject_max) and 0.0 <= reject_max < admit_min)
            )
        ):
            raise ValueError("admission student thresholds are incoherent")

        receipt = payload.get("training_receipt")
        if not isinstance(receipt, Mapping):
            raise ValueError("admission student training receipt is missing")
        canonical = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return cls(
            features=features,
            idf=idf,
            coefficient=coefficient,
            intercept=intercept,
            reject_probability_max=reject_max,
            admit_probability_min=admit_min,
            known_feature_fraction_min=known_min,
            fingerprint=hashlib.sha256(canonical).hexdigest(),
            training_receipt=dict(receipt),
            _feature_index={feature: index for index, feature in enumerate(features)},
        )

    def score(self, text: str) -> StudentScore:
        """Score one admission sample and abstain outside the qualified region."""

        # Match scikit-learn's ``lowercase=True`` analyzer exactly. ``casefold``
        # is more aggressive for some Unicode text and would make the shipped
        # dependency-free scorer diverge from the model that was fitted.
        tokens = _TOKEN_RE.findall(text.lower())
        feature_candidates = set(tokens)
        feature_candidates.update(
            f"{left} {right}" for left, right in zip(tokens, tokens[1:], strict=False)
        )
        known = [
            self._feature_index[feature]
            for feature in feature_candidates
            if feature in self._feature_index
        ]
        known_fraction = (
            len(known) / len(feature_candidates) if feature_candidates else 0.0
        )
        norm = math.sqrt(sum(self.idf[index] ** 2 for index in known))
        linear = self.intercept
        if norm > 0.0:
            linear += sum(
                self.coefficient[index] * self.idf[index] / norm
                for index in known
            )
        probability = _sigmoid(linear)
        if not known or known_fraction < self.known_feature_fraction_min:
            band: StudentBand = "abstain"
        elif (
            self.reject_probability_max is not None
            and probability <= self.reject_probability_max
        ):
            band = "reject"
        elif probability >= self.admit_probability_min:
            band = "admit"
        else:
            band = "abstain"
        return StudentScore(
            knowledge_probability=probability,
            known_feature_fraction=known_fraction,
            band=band,
        )


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        inverse = math.exp(-value)
        return 1.0 / (1.0 + inverse)
    forward = math.exp(value)
    return forward / (1.0 + forward)


def _canonical_sha256(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _verify_student_provenance(
    artifact_bytes: bytes,
    model: StudentModel,
    provenance: Mapping[str, object],
) -> bool:
    if provenance.get("schema") != _PROVENANCE_SCHEMA:
        return False
    claimed = provenance.get("payload_sha256")
    if not _is_sha256(claimed):
        return False
    material = dict(provenance)
    material.pop("payload_sha256", None)
    if _canonical_sha256(material) != claimed:
        return False
    artifact = provenance.get("artifact")
    qualification = provenance.get("qualification")
    if not isinstance(artifact, Mapping) or not isinstance(qualification, Mapping):
        return False
    packet_sha256 = model.training_receipt.get("packet_sha256")
    gates = qualification.get("gates")
    return bool(
        artifact.get("payload_sha256") == model.fingerprint
        and artifact.get("packaged_bytes_sha256")
        == hashlib.sha256(artifact_bytes).hexdigest()
        and _is_sha256(packet_sha256)
        and artifact.get("packet_sha256") == packet_sha256
        and qualification.get("passed") is True
        and _is_sha256(qualification.get("report_sha256"))
        and _is_sha256(qualification.get("scores_sha256"))
        and isinstance(qualification.get("holdout_role"), str)
        and bool(qualification.get("holdout_role"))
        and isinstance(qualification.get("holdout"), Mapping)
        and isinstance(qualification.get("thresholds"), Mapping)
        and isinstance(gates, Mapping)
        and bool(gates)
        and all(value is True for value in gates.values())
    )


@cache
def load_student_model() -> StudentModel:
    """Load and validate the packaged admission student once per process."""

    package = resources.files("daecore")
    artifact_bytes = package.joinpath(_RESOURCE).read_bytes()
    payload = json.loads(artifact_bytes.decode("utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("admission student artifact must be a JSON object")
    model = StudentModel.from_payload(payload)
    provenance = json.loads(
        package.joinpath(_PROVENANCE_RESOURCE).read_text(encoding="utf-8")
    )
    if not isinstance(provenance, Mapping) or not _verify_student_provenance(
        artifact_bytes,
        model,
        provenance,
    ):
        raise ValueError("admission student qualification provenance is invalid")
    return model


def student_fingerprint() -> str:
    """Return the exact effective student-model fingerprint."""

    return load_student_model().fingerprint


__all__ = [
    "StudentBand",
    "StudentModel",
    "StudentScore",
    "load_student_model",
    "student_fingerprint",
]
