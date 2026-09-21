"""Fast one-sided structural classifier for Stage-2 document admission.

The packaged model is a small standardized logistic readout over deterministic,
language-independent document-shape features. It has no training-framework
dependency at runtime. Only qualified high-confidence knowledge predictions
skip the semantic Stage-3 gate, and every other outcome abstains to Stage 3.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Literal

StudentBand = Literal["admit", "abstain"]
# Historical wording is bound into the packaged student's eligible-reason
# vocabulary. It names ordinary prose routing; directory shortcuts are retired.
STAGE2_ELIGIBLE_PROSE_REASON = "prose, no knowledge-root signal"

_SCHEMA = "daecore.admission-student.v4"
_RESOURCE = "data/admission_student.json"
_PROVENANCE_RESOURCE = "data/admission_student.provenance.json"
_PROVENANCE_SCHEMA = "daecore.admission-student-provenance.v5"
_REQUIRED_STAGE2_GATES = frozenset({
    "artifact_contains_no_text_vocabulary",
    "bypassed_stage3_exclusions_zero",
    "false_public_exclusions_zero",
    "file_latency_p95_ms_max",
    "files_per_second_min",
    "runtime_decision_parity",
    "runtime_logit_parity",
    "runtime_veto_parity",
    "semantic_call_increase_max",
    "useful_retention_nonregression",
    "noise_exclusion_nonregression",
    "noise_shortcuts_nonregression",
    "quality_improvement",
})
_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")
_KEY_VALUE_RE = re.compile(r"^\s*[\w.-]+\s*[:=]\s*\S+")
_TIMESTAMP_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]")
_ASSIGNMENT_RE = re.compile(r"(?<!\w)[A-Za-z_][\w.-]*=")
_NUMBER_RE = re.compile(
    r"(?<!\w)[+-]?(?:\d+(?:\.\d+)?|0x[0-9a-fA-F]+)(?!\w)"
)

_FEATURE_NAMES = (
    "log_chars",
    "log_lines",
    "nonempty_line_fraction",
    "mean_line_length",
    "median_line_length",
    "line_length_stddev",
    "max_line_length",
    "alphabetic_fraction",
    "digit_fraction",
    "whitespace_fraction",
    "punctuation_fraction",
    "sentence_terminator_fraction",
    "word_density",
    "unique_word_fraction",
    "heading_line_fraction",
    "list_line_fraction",
    "fence_line_fraction",
    "pipe_line_fraction",
    "key_value_line_fraction",
    "record_line_fraction",
    "csv_line_fraction",
    "timestamp_line_fraction",
    "long_line_fraction",
    "repeated_line_fraction",
)


@dataclass(frozen=True)
class StudentScore:
    """One selective prediction from the admission student."""

    shortcut_logit: float | None
    band: StudentBand
    abstain_reason: str | None = None


@dataclass(frozen=True)
class StudentModel:
    """Validated, dependency-free representation of the packaged readout."""

    feature_names: tuple[str, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coefficient: tuple[float, ...]
    intercept: float
    shortcut_logit_min: float
    eligible_stage1_reasons: frozenset[str]
    multi_assignment_line_fraction_min: float
    numeric_table_line_fraction_min: float
    fingerprint: str
    training_receipt: Mapping[str, object]

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> StudentModel:
        """Validate and load one frozen structural model payload."""

        if payload.get("schema") != _SCHEMA:
            raise ValueError("unsupported admission student schema")
        expected_analyzer = {
            "kind": "structural-document-v1",
            "feature_names": list(_FEATURE_NAMES),
            "standardize": True,
        }
        if payload.get("analyzer") != expected_analyzer:
            raise ValueError("unsupported admission student analyzer")

        mean = _finite_vector(payload.get("mean"), "mean")
        scale = _finite_vector(payload.get("scale"), "scale")
        coefficient = _finite_vector(payload.get("coefficient"), "coefficient")
        if not (
            len(mean) == len(scale) == len(coefficient) == len(_FEATURE_NAMES)
        ):
            raise ValueError("admission student vector lengths differ")
        if any(value <= 0.0 for value in scale):
            raise ValueError("admission student scales must be positive")
        try:
            intercept = float(payload["intercept"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("admission student intercept is malformed") from exc
        if not math.isfinite(intercept):
            raise ValueError("admission student intercept must be finite")

        thresholds = payload.get("thresholds")
        if not isinstance(thresholds, Mapping):
            raise ValueError("admission student thresholds are missing")
        try:
            shortcut_logit_min = float(thresholds["shortcut_logit_min"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("admission student threshold is malformed") from exc
        if not math.isfinite(shortcut_logit_min):
            raise ValueError("admission student threshold must be finite")

        semantics = payload.get("semantics")
        if semantics != {
            "calibrated_probability": False,
            "negative": "abstain-to-stage3",
            "positive": "admit-and-flag",
            "target": "human-knowledge-versus-machine-output",
        }:
            raise ValueError("unsupported admission student semantics")

        routing = payload.get("routing")
        if not isinstance(routing, Mapping):
            raise ValueError("admission student routing policy is missing")
        reasons_raw = routing.get("eligible_stage1_reasons")
        if (
            set(routing) != {
                "eligible_stage1_reasons",
                "ineligible_action",
                "machine_structure_vetoes",
            }
            or not isinstance(reasons_raw, list)
            or not reasons_raw
            or any(not isinstance(value, str) or not value for value in reasons_raw)
            or len(set(reasons_raw)) != len(reasons_raw)
            or routing.get("ineligible_action") != "abstain-to-stage3"
            or set(reasons_raw) != {STAGE2_ELIGIBLE_PROSE_REASON}
        ):
            raise ValueError("admission student Stage-1 routing is malformed")
        vetoes = routing.get("machine_structure_vetoes")
        if not isinstance(vetoes, Mapping):
            raise ValueError("admission student machine-structure vetoes are missing")
        try:
            multi_assignment_min = float(
                vetoes["multi_assignment_line_fraction_min"]
            )
            numeric_table_min = float(vetoes["numeric_table_line_fraction_min"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("admission student veto thresholds are malformed") from exc
        if not all(
            math.isfinite(value) and 0.0 < value <= 1.0
            for value in (multi_assignment_min, numeric_table_min)
        ):
            raise ValueError("admission student veto thresholds are incoherent")

        receipt = payload.get("training_receipt")
        if not isinstance(receipt, Mapping):
            raise ValueError("admission student training receipt is missing")
        for key in ("train_identity_sha256", "calibration_identity_sha256"):
            if not _is_sha256(receipt.get(key)):
                raise ValueError(f"admission student {key} is malformed")

        return cls(
            feature_names=_FEATURE_NAMES,
            mean=mean,
            scale=scale,
            coefficient=coefficient,
            intercept=intercept,
            shortcut_logit_min=shortcut_logit_min,
            eligible_stage1_reasons=frozenset(reasons_raw),
            multi_assignment_line_fraction_min=multi_assignment_min,
            numeric_table_line_fraction_min=numeric_table_min,
            fingerprint=_canonical_sha256(payload),
            training_receipt=dict(receipt),
        )

    def may_shortcut_stage1_reason(self, reason: str) -> bool:
        """Return whether the frozen policy permits Stage 2 on this route."""

        return reason in self.eligible_stage1_reasons

    def score(self, text: str) -> StudentScore:
        """Score one eligible sample and abstain outside the qualified region."""

        if not isinstance(text, str):
            raise TypeError("admission student input must be text")
        features, multi_assignment, numeric_table = _structural_signal(text)
        if multi_assignment >= self.multi_assignment_line_fraction_min:
            return StudentScore(None, "abstain", "multi-assignment-lines")
        if numeric_table >= self.numeric_table_line_fraction_min:
            return StudentScore(None, "abstain", "numeric-table-lines")

        logit = self.intercept + math.fsum(
            coefficient * ((value - mean) / scale)
            for coefficient, value, mean, scale in zip(
                self.coefficient,
                features,
                self.mean,
                self.scale,
                strict=True,
            )
        )
        if not math.isfinite(logit):
            raise ValueError("admission student produced a non-finite logit")
        if logit >= self.shortcut_logit_min:
            return StudentScore(logit, "admit")
        return StudentScore(logit, "abstain", "below-shortcut-threshold")


def _finite_vector(value: object, label: str) -> tuple[float, ...]:
    if not isinstance(value, list):
        raise ValueError(f"admission student {label} must be a JSON array")
    try:
        vector = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"admission student {label} is malformed") from exc
    if not vector or not all(math.isfinite(item) for item in vector):
        raise ValueError(f"admission student {label} must be finite and non-empty")
    return vector


def _structural_signal(text: str) -> tuple[tuple[float, ...], float, float]:
    """Extract the frozen 24-feature vector and two deterministic vetoes."""

    lines = text.splitlines()
    nonempty: list[str] = []
    lengths: list[int] = []
    repeated: Counter[str] = Counter()
    heading_lines = list_lines = fence_lines = pipe_lines = 0
    key_value_lines = record_lines = csv_lines = timestamp_lines = 0
    long_lines = multi_assignment_lines = numeric_table_lines = 0
    for line in lines:
        if not line.strip():
            continue
        nonempty.append(line)
        lengths.append(len(line))
        stripped = line.strip()
        repeated[stripped.lower()] += 1
        left = line.lstrip()
        heading_lines += left.startswith(("#", "=", "*"))
        list_lines += left.startswith(("- ", "* ", "+ "))
        fence_lines += left.startswith(("```", "~~~"))
        pipe_lines += "|" in line
        key_value_lines += bool(_KEY_VALUE_RE.match(line))
        record_lines += left.startswith(("{", "[")) and line.rstrip().endswith(
            ("}", "]")
        )
        csv_lines += line.count(",") >= 2
        timestamp_lines += bool(_TIMESTAMP_RE.search(line))
        long_lines += len(line) > 160
        multi_assignment_lines += len(_ASSIGNMENT_RE.findall(line)) >= 3
        numeric_table_lines += "|" in line and len(_NUMBER_RE.findall(line)) >= 3

    chars = max(1, len(text))
    line_count = len(lines)
    nonempty_count = len(nonempty)
    denominator = max(1, nonempty_count)
    numeric_lengths = lengths or [0]
    mean_length = math.fsum(numeric_lengths) / len(numeric_lengths)
    ordered_lengths = sorted(numeric_lengths)
    midpoint = len(ordered_lengths) // 2
    if len(ordered_lengths) % 2:
        median_length = float(ordered_lengths[midpoint])
    else:
        median_length = (
            ordered_lengths[midpoint - 1] + ordered_lengths[midpoint]
        ) / 2.0
    stddev = math.sqrt(
        math.fsum((length - mean_length) ** 2 for length in numeric_lengths)
        / len(numeric_lengths)
    )

    words = _TOKEN_RE.findall(text)
    alphabetic = digits = whitespace = 0
    sentence_terminators = 0
    for character in text:
        alphabetic += character.isalpha()
        digits += character.isdigit()
        whitespace += character.isspace()
        sentence_terminators += character in ".!?。！？"
    punctuation = chars - alphabetic - digits - whitespace

    def fraction(count: int) -> float:
        return count / denominator

    features = (
        math.log1p(chars),
        math.log1p(line_count),
        nonempty_count / max(1, line_count),
        mean_length,
        median_length,
        stddev,
        float(max(numeric_lengths)),
        alphabetic / chars,
        digits / chars,
        whitespace / chars,
        punctuation / chars,
        sentence_terminators / chars,
        len(words) / chars,
        len({word.lower() for word in words}) / max(1, len(words)),
        fraction(heading_lines),
        fraction(list_lines),
        fraction(fence_lines),
        fraction(pipe_lines),
        fraction(key_value_lines),
        fraction(record_lines),
        fraction(csv_lines),
        fraction(timestamp_lines),
        fraction(long_lines),
        max(repeated.values(), default=0) / denominator,
    )
    return (
        features,
        multi_assignment_lines / denominator,
        numeric_table_lines / denominator,
    )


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
    """Verify the packaged artifact and its Stage-2-specific qualification."""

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
    receipt = model.training_receipt
    stage2 = qualification.get("stage2")
    stage3 = qualification.get("stage3_support_guard")
    reports = qualification.get("reports")
    if not all(isinstance(value, Mapping) for value in (stage2, stage3, reports)):
        return False
    gates = stage2.get("gates")
    metrics = stage2.get("metrics")
    if not isinstance(gates, Mapping) or not isinstance(metrics, Mapping):
        return False
    count_fields = (
        "checking_rows", "new_useful_losses", "lost_noise_exclusions",
        "new_noise_shortcuts", "additional_noise_exclusions",
        "bypassed_stage3_exclusions", "false_public_exclusions",
    )
    if any(type(metrics.get(name)) is not int for name in count_fields):
        return False
    if any(type(stage3.get(name)) is not int for name in (
        "knowledge_rows", "false_knowledge_exclusions", "junk_rows", "junk_exclusions",
    )):
        return False
    from daecore.admission.prototypes import admission_bands
    from daecore.model_ids import EMBEDDER_MODEL_ID

    bands = admission_bands(EMBEDDER_MODEL_ID)
    prototype_sha256 = hashlib.sha256(
        resources.files("daecore").joinpath("data/admission_prototypes.jsonl").read_bytes()
    ).hexdigest()

    try:
        coverage = float(metrics["shortcut_coverage"])
        speed = float(metrics["files_per_second"])
        p95_ms = float(metrics["file_latency_p95_ms"])
        decision_parity = float(metrics["runtime_decision_parity"])
        logit_error = float(metrics["runtime_max_abs_logit_error"])
        veto_parity = float(metrics["runtime_veto_parity"])
        checking_rows = int(metrics["checking_rows"])
        call_increase = float(metrics["semantic_call_increase_fraction"])
        new_useful_losses = int(metrics["new_useful_losses"])
        lost_noise_exclusions = int(metrics["lost_noise_exclusions"])
        new_noise_shortcuts = int(metrics["new_noise_shortcuts"])
        additional_noise_exclusions = int(metrics["additional_noise_exclusions"])
        bypassed = int(metrics["bypassed_stage3_exclusions"])
        false_exclusions = int(metrics["false_public_exclusions"])
        support_min = float(stage3["junk_support_min"])
        admit_hi = float(stage3["admit_hi"])
        excl_lo = float(stage3["excl_lo"])
        known_rows = int(stage3["knowledge_rows"])
        stage3_false_exclusions = int(stage3["false_knowledge_exclusions"])
        junk_rows = int(stage3["junk_rows"])
        junk_exclusions = int(stage3["junk_exclusions"])
    except (KeyError, TypeError, ValueError):
        return False
    return bool(
        artifact.get("payload_sha256") == model.fingerprint
        and artifact.get("packaged_bytes_sha256")
        == hashlib.sha256(artifact_bytes).hexdigest()
        and artifact.get("train_identity_sha256")
        == receipt.get("train_identity_sha256")
        and artifact.get("calibration_identity_sha256")
        == receipt.get("calibration_identity_sha256")
        and qualification.get("qualified") is True
        and stage2.get("qualified") is True
        and set(gates) == _REQUIRED_STAGE2_GATES
        and all(value is True for value in gates.values())
        and all(
            math.isfinite(value)
            for value in (
                coverage,
                speed,
                p95_ms,
                decision_parity,
                logit_error,
                veto_parity,
                support_min,
                admit_hi,
                excl_lo,
                call_increase,
            )
        )
        and checking_rows > 0
        and 0.0 <= coverage <= 1.0
        # Coverage depends on the input mixture. Qualification instead bounds
        # the paired cost of the measured quality improvement on each group.
        and -1.0 <= call_increase <= 0.02
        and new_useful_losses == 0
        and lost_noise_exclusions == 0
        and new_noise_shortcuts == 0
        and additional_noise_exclusions > 0
        and speed >= 2_000.0
        and 0.0 <= p95_ms <= 1.0
        and decision_parity == 1.0
        and 0.0 <= logit_error <= 1e-12
        and veto_parity == 1.0
        and bypassed == 0
        and false_exclusions == 0
        and stage3.get("adopted") is True
        and stage3.get("model_id") == EMBEDDER_MODEL_ID
        and stage3.get("prototype_sha256") == prototype_sha256
        and support_min == bands.junk_support_min
        and admit_hi == bands.admit_hi
        and excl_lo == bands.excl_lo
        and known_rows > 0
        and stage3_false_exclusions == 0
        and junk_rows > 0
        and 0 < junk_exclusions <= junk_rows
        and set(reports) == {
            "stage2_qualification",
            "stage2_runtime_qualification",
            "stage3_support_qualification",
        }
        and all(_is_sha256(value) for value in reports.values())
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
    "STAGE2_ELIGIBLE_PROSE_REASON",
    "StudentBand",
    "StudentModel",
    "StudentScore",
    "load_student_model",
    "student_fingerprint",
]
