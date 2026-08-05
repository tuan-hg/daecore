"""Numerical conformance gates for registered reranker serving profiles.

The packaged panel is deliberately independent of private retrieval judgments.
It proves that a serving realization preserves one ranking contract; it does
not promote a model's relevance quality.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from importlib import resources
from typing import Protocol

_PANEL_RESOURCE = "data/reranker_golden_panel.json"
_OVERRIDABLE_THRESHOLDS = frozenset({"rerank_at_50_p95_ms_max"})
_HOST_EVIDENCE_SCHEMAS = {
    kind: f"daecore.rerank-{kind}-evidence.v1"
    for kind in ("hardware", "driver", "runtime")
}


class RerankConformanceProbe(Protocol):
    """Minimal backend adapter used by the provider qualification harness."""

    ranking_contract_sha256: str
    serving_realization_sha256: str

    def encoded_input_sha256(self, query: str, passage: str) -> str: ...

    def score(
        self,
        query: str,
        passages: list[str],
        *,
        pad_to: int | None = None,
    ) -> list[float]: ...


class OnnxRerankerProbe:
    """Adapter over the shipped ONNX wrapper, including forced padding."""

    def __init__(self, reranker) -> None:
        self.reranker = reranker
        self.ranking_contract_sha256 = _required_sha256(
            getattr(reranker, "ranking_contract_sha256", None),
            "reranker ranking contract",
        )
        self.serving_realization_sha256 = _required_sha256(
            getattr(reranker, "serving_realization_sha256", None),
            "reranker serving realization",
        )

    def score(
        self,
        query: str,
        passages: list[str],
        *,
        pad_to: int | None = None,
    ) -> list[float]:
        passages = list(passages)
        if pad_to is None:
            return [
                float(value)
                for value in self.reranker.rerank(
                    query,
                    passages,
                    batch_size=self.reranker.batch_size,
                )
            ]
        if self.reranker.sequence_profile is None:
            raise ValueError("padding qualification requires a registered profile")
        if isinstance(pad_to, bool) or not isinstance(pad_to, int) or pad_to < 1:
            raise ValueError("padding qualification requires a positive length")
        query_encoding = self.reranker._encode_query(query)
        encodings = [
            self.reranker._encode_pair(query_encoding, passage)
            for passage in passages
        ]
        if any(len(encoding.ids) > pad_to for encoding in encodings):
            raise ValueError("padding target is shorter than an encoded pair")
        for encoding in encodings:
            encoding.pad(
                pad_to,
                pad_id=self.reranker._pad_id,
                pad_type_id=self.reranker._pad_type_id,
                pad_token=self.reranker._pad_token,
            )
        return [
            float(value)
            for value in self.reranker._score_encodings(encodings)
        ]

    def encoded_input_sha256(self, query: str, passage: str) -> str:
        """Hash the exact unpadded model input used for one semantic pair."""

        if self.reranker.sequence_profile is None:
            raise ValueError("input qualification requires a registered profile")
        encoding = self.reranker._encode_pair(
            self.reranker._encode_query(query),
            passage,
        )
        return _canonical_sha256({
            "attention_mask": list(encoding.attention_mask),
            "input_ids": list(encoding.ids),
        })


def _canonical_sha256(payload: dict[str, object]) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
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


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _required_sha256(value: object, name: str) -> str:
    if not _is_sha256(value):
        raise ValueError(f"{name} must be a lowercase SHA-256")
    assert isinstance(value, str)
    return value


def _valid_host_fact(value: object) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, bool):
        return True
    if isinstance(value, int | float):
        return math.isfinite(float(value))
    if isinstance(value, list):
        return bool(value) and all(_valid_host_fact(item) for item in value)
    if isinstance(value, dict):
        return bool(value) and all(
            isinstance(key, str)
            and bool(key.strip())
            and _valid_host_fact(item)
            for key, item in value.items()
        )
    return False


def build_host_evidence(kind: str, facts: dict[str, object]) -> dict[str, object]:
    """Build nonempty, hash-bound local host evidence for a qualification receipt."""

    schema = _HOST_EVIDENCE_SCHEMAS.get(kind)
    if schema is None:
        raise ValueError("host evidence kind must be hardware, driver, or runtime")
    if not isinstance(facts, dict) or not _valid_host_fact(facts):
        raise ValueError(f"{kind} host evidence must contain finite, nonempty facts")
    material: dict[str, object] = {
        "schema": schema,
        "facts": dict(facts),
    }
    return {**material, "sha256": _canonical_sha256(material)}


def _verify_host_evidence(payload: object, *, kind: str) -> bool:
    schema = _HOST_EVIDENCE_SCHEMAS[kind]
    return bool(
        isinstance(payload, dict)
        and _valid_host_fact(payload.get("facts"))
        and _verify_identity(payload, schema=schema)
    )


def _effective_thresholds(
    panel: dict[str, object],
    serving_realization_sha256: str,
) -> dict[str, int | float]:
    thresholds = dict(panel["thresholds"])
    overrides = panel.get("serving_threshold_overrides", {})
    if isinstance(overrides, dict):
        selected = overrides.get(serving_realization_sha256)
        if isinstance(selected, dict):
            thresholds.update(selected)
    return thresholds


def _probe_identities(
    panel: dict[str, object],
    probe: RerankConformanceProbe,
) -> tuple[str, str]:
    ranking_contract = _required_sha256(
        getattr(probe, "ranking_contract_sha256", None),
        "probe ranking contract",
    )
    serving_realization = _required_sha256(
        getattr(probe, "serving_realization_sha256", None),
        "probe serving realization",
    )
    if ranking_contract != panel.get("ranking_contract_sha256"):
        raise ValueError("probe ranking contract does not match the golden panel")
    return ranking_contract, serving_realization


def load_golden_panel() -> dict[str, object]:
    """Load and verify the packaged conformance panel."""

    resource = resources.files("daecore").joinpath(_PANEL_RESOURCE)
    try:
        panel = json.loads(resource.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("reranker golden panel is missing or malformed") from exc
    if not isinstance(panel, dict) or not verify_golden_panel(panel):
        raise RuntimeError("reranker golden panel failed its payload check")
    return panel


def verify_golden_panel(panel: dict[str, object]) -> bool:
    """Return whether the panel is complete and matches its frozen hash."""

    try:
        if panel.get("schema") != "daecore.reranker-golden-panel.v1":
            return False
        claimed = panel.get("payload_sha256")
        if not _is_sha256(claimed):
            return False
        material = dict(panel)
        material.pop("payload_sha256", None)
        if _canonical_sha256(material) != claimed:
            return False
        if not _is_sha256(panel.get("ranking_contract_sha256")):
            return False
        if not isinstance(panel.get("panel_id"), str) or not panel["panel_id"]:
            return False
        cases = panel.get("ranking_cases")
        if not isinstance(cases, list) or not cases:
            return False
        pair_ids: set[str] = set()
        case_ids: set[str] = set()
        shapes: set[str] = set()
        for case in cases:
            if not isinstance(case, dict):
                return False
            case_id = case.get("case_id")
            query = case.get("query")
            passages = case.get("passages")
            reference = case.get("reference_scores")
            input_hashes = case.get("encoded_input_sha256s")
            if (
                not isinstance(case_id, str)
                or not case_id
                or ":" in case_id
                or case_id in case_ids
                or not isinstance(query, str)
            ):
                return False
            case_ids.add(case_id)
            if not isinstance(passages, list) or len(passages) < 11:
                return False
            if (
                not all(isinstance(value, str) for value in passages)
                or len(set(passages)) != len(passages)
            ):
                return False
            if not isinstance(reference, list) or len(reference) != len(passages):
                return False
            if not all(_is_finite_number(value) for value in reference):
                return False
            if not isinstance(input_hashes, list) or len(input_hashes) != len(passages):
                return False
            if not all(_is_sha256(value) for value in input_hashes):
                return False
            shape = case.get("shape")
            if not isinstance(shape, str) or not shape:
                return False
            shapes.add(shape)
            pair_ids.update(f"{case_id}:{index}" for index in range(len(passages)))
        if not {"short", "median", "maximum"}.issubset(shapes):
            return False
        invariance = panel.get("invariance_cases")
        if not isinstance(invariance, list) or not invariance:
            return False
        probe_ids: set[str] = set()
        for probe in invariance:
            if not isinstance(probe, dict):
                return False
            probe_id = probe.get("probe_id")
            if (
                not isinstance(probe_id, str)
                or not probe_id
                or probe_id in probe_ids
            ):
                return False
            probe_ids.add(probe_id)
            if not isinstance(probe.get("query"), str) or not isinstance(probe.get("passage"), str):
                return False
            pads = probe.get("pad_lengths")
            neighbors = probe.get("neighbors")
            if (
                not isinstance(pads, list)
                or len(pads) < 2
                or len(set(pads)) != len(pads)
                or not all(
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and value > 0
                    for value in pads
                )
            ):
                return False
            if (
                not isinstance(neighbors, list)
                or not neighbors
                or not all(isinstance(value, str) and value for value in neighbors)
            ):
                return False
            if not _is_finite_number(probe.get("reference_score")):
                return False
            if not _is_sha256(probe.get("encoded_input_sha256")):
                return False
        latency = panel.get("latency_case")
        if not isinstance(latency, dict):
            return False
        if (
            not isinstance(latency.get("case_id"), str)
            or not latency["case_id"]
            or not isinstance(latency.get("query"), str)
        ):
            return False
        if not isinstance(latency.get("passages"), list) or len(latency["passages"]) != 50:
            return False
        if not all(isinstance(value, str) for value in latency["passages"]):
            return False
        spot_ids = panel.get("spot_check_pair_ids")
        if not isinstance(spot_ids, list) or len(spot_ids) != 3:
            return False
        if len(set(spot_ids)) != len(spot_ids):
            return False
        if not all(value in pair_ids for value in spot_ids):
            return False
        thresholds = panel.get("thresholds")
        required_thresholds = {
            "top1_match_rate_min",
            "mean_top10_overlap_min",
            "mean_spearman_min",
            "max_abs_score_error",
            "max_abs_mean_score_error",
            "max_padding_delta",
            "max_batch_neighbor_delta",
            "rerank_at_50_p95_ms_max",
            "latency_warmup_runs",
            "latency_measurement_runs",
        }
        if not isinstance(thresholds, dict) or not required_thresholds.issubset(thresholds):
            return False
        if not all(_is_finite_number(thresholds[name]) for name in required_thresholds):
            return False
        thresholds_valid = bool(
            0.0 <= float(thresholds["top1_match_rate_min"]) <= 1.0
            and 0.0 <= float(thresholds["mean_top10_overlap_min"]) <= 10.0
            and -1.0 <= float(thresholds["mean_spearman_min"]) <= 1.0
            and float(thresholds["max_abs_score_error"]) >= 0.0
            and float(thresholds["max_abs_mean_score_error"]) >= 0.0
            and float(thresholds["max_padding_delta"]) >= 0.0
            and float(thresholds["max_batch_neighbor_delta"]) >= 0.0
            and float(thresholds["rerank_at_50_p95_ms_max"]) > 0.0
            and isinstance(thresholds["latency_warmup_runs"], int)
            and not isinstance(thresholds["latency_warmup_runs"], bool)
            and int(thresholds["latency_warmup_runs"]) >= 1
            and isinstance(thresholds["latency_measurement_runs"], int)
            and not isinstance(thresholds["latency_measurement_runs"], bool)
            and int(thresholds["latency_measurement_runs"]) >= 20
        )
        if not thresholds_valid:
            return False
        overrides = panel.get("serving_threshold_overrides")
        if not isinstance(overrides, dict):
            return False
        for serving_sha, override in overrides.items():
            if (
                not _is_sha256(serving_sha)
                or not isinstance(override, dict)
                or not override
                or not set(override).issubset(_OVERRIDABLE_THRESHOLDS)
                or not all(_is_finite_number(value) for value in override.values())
                or float(override.get("rerank_at_50_p95_ms_max", 1.0)) <= 0.0
            ):
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def _rank_indices(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))


def _average_ranks(scores: list[float]) -> list[float]:
    order = _rank_indices(scores)
    ranks = [0.0] * len(scores)
    start = 0
    while start < len(order):
        end = start + 1
        value = scores[order[start]]
        while end < len(order) and scores[order[end]] == value:
            end += 1
        rank = (start + end - 1) / 2.0
        for index in order[start:end]:
            ranks[index] = rank
        start = end
    return ranks


def _spearman(reference: list[float], candidate: list[float]) -> float:
    count = len(reference)
    if count != len(candidate):
        raise ValueError("Spearman inputs must have the same length")
    if count < 2:
        return 1.0
    reference_ranks = _average_ranks(reference)
    candidate_ranks = _average_ranks(candidate)
    reference_mean = statistics.fmean(reference_ranks)
    candidate_mean = statistics.fmean(candidate_ranks)
    reference_centered = [value - reference_mean for value in reference_ranks]
    candidate_centered = [value - candidate_mean for value in candidate_ranks]
    numerator = sum(
        left * right
        for left, right in zip(reference_centered, candidate_centered, strict=True)
    )
    denominator = math.sqrt(
        sum(value * value for value in reference_centered)
        * sum(value * value for value in candidate_centered)
    )
    if denominator == 0.0:
        return 1.0 if reference_ranks == candidate_ranks else 0.0
    return numerator / denominator


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


def _encoded_input_cases(
    panel: dict[str, object],
) -> list[tuple[str, str, str]]:
    cases: list[tuple[str, str, str]] = []
    for case in panel["ranking_cases"]:
        query = str(case["query"])
        cases.extend(
            (query, str(passage), str(expected))
            for passage, expected in zip(
                case["passages"],
                case["encoded_input_sha256s"],
                strict=True,
            )
        )
    cases.extend(
        (
            str(case["query"]),
            str(case["passage"]),
            str(case["encoded_input_sha256"]),
        )
        for case in panel["invariance_cases"]
    )
    return cases


def run_conformance_gate(
    panel: dict[str, object],
    probe: RerankConformanceProbe,
    *,
    measure_latency: bool = True,
) -> dict[str, object]:
    """Compare one serving realization with the frozen FP32 reference."""

    if not verify_golden_panel(panel):
        raise ValueError("reranker golden panel is invalid")
    ranking_contract_sha256, serving_realization_sha256 = _probe_identities(
        panel,
        probe,
    )
    top1_matches: list[float] = []
    top10_overlaps: list[float] = []
    correlations: list[float] = []
    score_errors: list[float] = []
    signed_score_errors: list[float] = []
    padding_deltas: list[float] = []
    neighbor_deltas: list[float] = []
    failures: list[str] = []
    completed_encoded_inputs = 0
    completed_ranking_cases = 0
    completed_invariance_cases = 0

    encoded_input_cases = _encoded_input_cases(panel)
    try:
        for query, passage, expected in encoded_input_cases:
            observed = _required_sha256(
                probe.encoded_input_sha256(query, passage),
                "probe encoded input",
            )
            if observed != expected:
                failures.append("tokenizer-input")
                break
            completed_encoded_inputs += 1
    except Exception as exc:  # noqa: BLE001 - backend failures are gate evidence
        failures.append(f"execution-error:{type(exc).__name__}")

    try:
        for case in panel["ranking_cases"]:
            passages = list(case["passages"])
            reference = [float(value) for value in case["reference_scores"]]
            scores = [
                float(value)
                for value in probe.score(str(case["query"]), passages)
            ]
            if len(scores) != len(reference) or not all(map(math.isfinite, scores)):
                raise ValueError("ranking probe returned an invalid score vector")
            reference_order = _rank_indices(reference)
            candidate_order = _rank_indices(scores)
            top1_matches.append(float(reference_order[0] == candidate_order[0]))
            top10_overlaps.append(
                float(len(set(reference_order[:10]) & set(candidate_order[:10])))
            )
            correlations.append(_spearman(reference, scores))
            signed_deltas = [
                observed - expected
                for expected, observed in zip(reference, scores, strict=True)
            ]
            signed_score_errors.extend(signed_deltas)
            score_errors.extend(abs(delta) for delta in signed_deltas)
            completed_ranking_cases += 1

        for case in panel["invariance_cases"]:
            query = str(case["query"])
            passage = str(case["passage"])
            reference_score = float(case["reference_score"])
            padded_scores: list[float] = []
            for pad_to in case["pad_lengths"]:
                values = probe.score(query, [passage], pad_to=int(pad_to))
                if len(values) != 1 or not math.isfinite(float(values[0])):
                    raise ValueError("padding probe returned an invalid score")
                observed = float(values[0])
                padded_scores.append(observed)
                signed_delta = observed - reference_score
                signed_score_errors.append(signed_delta)
                score_errors.append(abs(signed_delta))
            padding_deltas.append(max(padded_scores) - min(padded_scores))

            baseline_values = probe.score(query, [passage])
            if (
                len(baseline_values) != 1
                or not math.isfinite(float(baseline_values[0]))
            ):
                raise ValueError("unpadded invariance probe returned an invalid score")
            baseline = float(baseline_values[0])
            companion_scores: list[float] = []
            for neighbor in case["neighbors"]:
                values = probe.score(query, [passage, str(neighbor)])
                if len(values) != 2 or not all(math.isfinite(float(v)) for v in values):
                    raise ValueError("batch-neighbor probe returned invalid scores")
                companion_scores.append(float(values[0]))
            neighbor_deltas.append(
                max(abs(value - baseline) for value in companion_scores)
            )
            completed_invariance_cases += 1
    except Exception as exc:  # noqa: BLE001 - backend failures are gate evidence
        failures.append(f"execution-error:{type(exc).__name__}")

    execution_complete = (
        completed_encoded_inputs == len(encoded_input_cases)
        and completed_ranking_cases == len(panel["ranking_cases"])
        and completed_invariance_cases == len(panel["invariance_cases"])
    )
    metrics = {
        "top1_match_rate": statistics.fmean(top1_matches) if execution_complete else None,
        "mean_top10_overlap": statistics.fmean(top10_overlaps) if execution_complete else None,
        "mean_spearman": statistics.fmean(correlations) if execution_complete else None,
        "max_abs_score_error": max(score_errors) if execution_complete else None,
        "abs_mean_score_error": (
            abs(statistics.fmean(signed_score_errors))
            if execution_complete
            else None
        ),
        "max_padding_delta": max(padding_deltas) if execution_complete else None,
        "max_batch_neighbor_delta": max(neighbor_deltas) if execution_complete else None,
        "rerank_at_50_p95_ms": None,
    }
    thresholds = _effective_thresholds(panel, serving_realization_sha256)
    if execution_complete:
        checks = (
            (metrics["top1_match_rate"] >= thresholds["top1_match_rate_min"], "top1-parity"),
            (metrics["mean_top10_overlap"] >= thresholds["mean_top10_overlap_min"], "top10-overlap"),
            (metrics["mean_spearman"] >= thresholds["mean_spearman_min"], "rank-correlation"),
            (metrics["max_abs_score_error"] <= thresholds["max_abs_score_error"], "score-parity"),
            (metrics["abs_mean_score_error"] <= thresholds["max_abs_mean_score_error"], "score-transform"),
            (metrics["max_padding_delta"] <= thresholds["max_padding_delta"], "padding-invariance"),
            (metrics["max_batch_neighbor_delta"] <= thresholds["max_batch_neighbor_delta"], "batch-neighbor-invariance"),
        )
        for passed, name in checks:
            if not passed and name not in failures:
                failures.append(name)

    conformant = execution_complete and not failures
    latency_p95: float | None = None
    if measure_latency and conformant:
        latency = panel["latency_case"]
        query = str(latency["query"])
        passages = list(latency["passages"])
        try:
            for _ in range(int(thresholds["latency_warmup_runs"])):
                probe.score(query, passages)
            timings: list[float] = []
            for _ in range(int(thresholds["latency_measurement_runs"])):
                started = time.perf_counter()
                scores = probe.score(query, passages)
                timings.append((time.perf_counter() - started) * 1000.0)
                if len(scores) != 50 or not all(
                    math.isfinite(float(value)) for value in scores
                ):
                    raise ValueError("latency probe returned invalid scores")
            latency_p95 = _p95(timings)
        except Exception as exc:  # noqa: BLE001 - backend failures are gate evidence
            failures.append(f"execution-error:{type(exc).__name__}")
    metrics["rerank_at_50_p95_ms"] = latency_p95
    if (
        latency_p95 is not None
        and latency_p95 > thresholds["rerank_at_50_p95_ms_max"]
    ):
        failures.append("latency")
    qualified = bool(
        conformant
        and measure_latency
        and latency_p95 is not None
        and not failures
    )
    return {
        "schema": "daecore.reranker-conformance-report.v1",
        "panel_id": panel["panel_id"],
        "panel_sha256": panel["payload_sha256"],
        "ranking_contract_sha256": ranking_contract_sha256,
        "serving_realization_sha256": serving_realization_sha256,
        "execution_complete": execution_complete,
        "completed": {
            "encoded_inputs": completed_encoded_inputs,
            "ranking_cases": completed_ranking_cases,
            "invariance_cases": completed_invariance_cases,
        },
        "expected": {
            "encoded_inputs": len(encoded_input_cases),
            "ranking_cases": len(panel["ranking_cases"]),
            "invariance_cases": len(panel["invariance_cases"]),
        },
        "latency_requested": measure_latency,
        "latency_measured": latency_p95 is not None,
        "thresholds": dict(thresholds),
        "metrics": metrics,
        "failures": failures,
        "conformant": conformant,
        "qualified": qualified,
    }


def run_host_spot_check(
    panel: dict[str, object],
    probe: RerankConformanceProbe,
) -> dict[str, object]:
    """Run the three-pair numerical spot check intended for host activation."""

    if not verify_golden_panel(panel):
        raise ValueError("reranker golden panel is invalid")
    ranking_contract_sha256, serving_realization_sha256 = _probe_identities(
        panel,
        probe,
    )
    cases = {
        str(case["case_id"]): case for case in panel["ranking_cases"]
    }
    errors: list[float] = []
    failures: list[str] = []
    encoded_inputs = 0
    try:
        for pair_id in panel["spot_check_pair_ids"]:
            case_id, raw_index = str(pair_id).rsplit(":", 1)
            case = cases[case_id]
            index = int(raw_index)
            passage = str(case["passages"][index])
            expected = float(case["reference_scores"][index])
            expected_input = str(case["encoded_input_sha256s"][index])
            observed_input = _required_sha256(
                probe.encoded_input_sha256(str(case["query"]), passage),
                "probe encoded input",
            )
            if observed_input != expected_input:
                failures.append("tokenizer-input")
                break
            encoded_inputs += 1
            values = probe.score(str(case["query"]), [passage])
            if len(values) != 1 or not math.isfinite(float(values[0])):
                raise ValueError("host spot check returned an invalid score")
            errors.append(abs(expected - float(values[0])))
    except Exception as exc:  # noqa: BLE001 - a canary failure is typed evidence
        failures.append(f"execution-error:{type(exc).__name__}")
    max_error = max(errors) if len(errors) == 3 else None
    if (
        max_error is not None
        and max_error
        > float(
            _effective_thresholds(panel, serving_realization_sha256)[
                "max_abs_score_error"
            ]
        )
    ):
        failures.append("score-parity")
    return {
        "schema": "daecore.reranker-host-spot-check.v1",
        "panel_id": panel["panel_id"],
        "panel_sha256": panel["payload_sha256"],
        "ranking_contract_sha256": ranking_contract_sha256,
        "serving_realization_sha256": serving_realization_sha256,
        "execution_complete": len(errors) == 3 and encoded_inputs == 3,
        "encoded_input_count": encoded_inputs,
        "expected_encoded_input_count": 3,
        "pair_count": len(errors),
        "expected_pair_count": 3,
        "max_abs_score_error": max_error,
        "thresholds": {
            "max_abs_score_error": float(
                _effective_thresholds(panel, serving_realization_sha256)[
                    "max_abs_score_error"
                ]
            ),
        },
        "failures": failures,
        "qualified": not failures and len(errors) == 3 and encoded_inputs == 3,
    }


def build_qualification_receipt(
    *,
    scope: str,
    ranking_contract: dict[str, object],
    serving_realization: dict[str, object],
    panel: dict[str, object],
    report: dict[str, object],
    hardware: dict[str, object],
    driver: dict[str, object],
    runtime: dict[str, object],
    release_receipt: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build a checksummed release or host qualification receipt.

    The checksum detects accidental mutation and binds all nested evidence. It
    is not a signature and makes no authenticity claim against an actor that
    can rewrite both the payload and checksum.
    """

    if scope not in {"release", "host"}:
        raise ValueError("reranker qualification scope must be release or host")
    if not verify_golden_panel(panel):
        raise ValueError("cannot receipt an invalid reranker golden panel")
    if report.get("panel_sha256") != panel.get("payload_sha256"):
        raise ValueError("conformance report does not bind the golden panel")
    if report.get("panel_id") != panel.get("panel_id"):
        raise ValueError("conformance report does not name the golden panel")
    contract_sha = ranking_contract.get("sha256")
    serving_sha = serving_realization.get("sha256")
    if not _verify_identity(
        ranking_contract,
        schema="daecore.rerank-ranking-contract.v1",
    ) or not _verify_serving_identity(serving_realization):
        raise ValueError("qualification profiles must carry valid identity hashes")
    if contract_sha != panel.get("ranking_contract_sha256"):
        raise ValueError("qualification profile does not match the panel ranking contract")
    if report.get("ranking_contract_sha256") != contract_sha:
        raise ValueError("qualification report does not bind the measured ranking contract")
    if report.get("serving_realization_sha256") != serving_sha:
        raise ValueError("qualification report does not bind the measured serving realization")
    for kind, evidence in (
        ("hardware", hardware),
        ("driver", driver),
        ("runtime", runtime),
    ):
        if not _verify_host_evidence(evidence, kind=kind):
            raise ValueError(f"{kind} host evidence is missing or invalid")
    expected_report_schema = (
        "daecore.reranker-conformance-report.v1"
        if scope == "release"
        else "daecore.reranker-host-spot-check.v1"
    )
    if report.get("schema") != expected_report_schema:
        raise ValueError("qualification report has the wrong scope")
    expected_thresholds = (
        _effective_thresholds(panel, str(serving_sha))
        if scope == "release"
        else {
            "max_abs_score_error": float(
                _effective_thresholds(panel, str(serving_sha))[
                    "max_abs_score_error"
                ]
            )
        }
    )
    if report.get("thresholds") != expected_thresholds:
        raise ValueError("qualification report does not bind the panel thresholds")
    qualified = _report_qualification_status(report, scope=scope)
    if report.get("qualified") is not qualified:
        raise ValueError("qualification status is inconsistent with the report evidence")
    release_receipt_sha256: str | None = None
    if scope == "host":
        if not _matching_release_receipt(
            release_receipt,
            ranking_contract_sha256=str(contract_sha),
            serving_realization_sha256=str(serving_sha),
            panel_sha256=str(panel["payload_sha256"]),
            panel=panel,
        ):
            raise ValueError("host activation requires a matching release qualification receipt")
        release_receipt_sha256 = str(release_receipt["receipt_sha256"])
    material: dict[str, object] = {
        "schema": "daecore.reranker-qualification-receipt.v1",
        "scope": scope,
        "ranking_contract": dict(ranking_contract),
        "ranking_contract_sha256": contract_sha,
        "serving_realization": dict(serving_realization),
        "serving_realization_sha256": serving_sha,
        "panel_id": panel["panel_id"],
        "panel_sha256": panel["payload_sha256"],
        "panel_ranking_contract_sha256": panel["ranking_contract_sha256"],
        "hardware": dict(hardware),
        "driver": dict(driver),
        "runtime": dict(runtime),
        "conformance": dict(report),
        "qualified": qualified,
    }
    if release_receipt_sha256 is not None:
        material["release_receipt_sha256"] = release_receipt_sha256
    return {**material, "receipt_sha256": _canonical_sha256(material)}


def _report_execution_complete(
    report: dict[str, object],
    *,
    scope: str,
) -> bool:
    if report.get("execution_complete") is not True:
        return False
    if scope == "host":
        return (
            report.get("pair_count") == 3
            and report.get("expected_pair_count") == 3
            and report.get("encoded_input_count") == 3
            and report.get("expected_encoded_input_count") == 3
        )
    completed = report.get("completed")
    expected = report.get("expected")
    return bool(
        isinstance(completed, dict)
        and isinstance(expected, dict)
        and completed == expected
        and all(
            isinstance(value, int) and not isinstance(value, bool) and value > 0
            for value in expected.values()
        )
    )


def _report_qualification_status(
    report: dict[str, object],
    *,
    scope: str,
) -> bool:
    """Derive qualification from receipt-visible evidence, never a claim bit."""

    if not _report_execution_complete(report, scope=scope):
        return False
    if report.get("failures") != []:
        return False
    if scope == "host":
        thresholds = report.get("thresholds")
        error = report.get("max_abs_score_error")
        return bool(
            isinstance(thresholds, dict)
            and _is_finite_number(thresholds.get("max_abs_score_error"))
            and _is_finite_number(error)
            and float(error) <= float(thresholds["max_abs_score_error"])
        )

    metrics = report.get("metrics")
    thresholds = report.get("thresholds")
    if (
        report.get("conformant") is not True
        or report.get("latency_requested") is not True
        or report.get("latency_measured") is not True
        or not isinstance(metrics, dict)
        or not isinstance(thresholds, dict)
    ):
        return False
    metric_names = (
        "top1_match_rate",
        "mean_top10_overlap",
        "mean_spearman",
        "max_abs_score_error",
        "abs_mean_score_error",
        "max_padding_delta",
        "max_batch_neighbor_delta",
        "rerank_at_50_p95_ms",
    )
    if not all(_is_finite_number(metrics.get(name)) for name in metric_names):
        return False
    return bool(
        float(metrics["top1_match_rate"])
        >= float(thresholds.get("top1_match_rate_min", math.nan))
        and float(metrics["mean_top10_overlap"])
        >= float(thresholds.get("mean_top10_overlap_min", math.nan))
        and float(metrics["mean_spearman"])
        >= float(thresholds.get("mean_spearman_min", math.nan))
        and float(metrics["max_abs_score_error"])
        <= float(thresholds.get("max_abs_score_error", math.nan))
        and float(metrics["abs_mean_score_error"])
        <= float(thresholds.get("max_abs_mean_score_error", math.nan))
        and float(metrics["max_padding_delta"])
        <= float(thresholds.get("max_padding_delta", math.nan))
        and float(metrics["max_batch_neighbor_delta"])
        <= float(thresholds.get("max_batch_neighbor_delta", math.nan))
        and float(metrics["rerank_at_50_p95_ms"])
        <= float(thresholds.get("rerank_at_50_p95_ms_max", math.nan))
    )


def _verify_identity(payload: object, *, schema: str) -> bool:
    if not isinstance(payload, dict) or payload.get("schema") != schema:
        return False
    claimed = payload.get("sha256")
    if not _is_sha256(claimed):
        return False
    material = dict(payload)
    material.pop("sha256", None)
    return _canonical_sha256(material) == claimed


def _verify_serving_identity(payload: object) -> bool:
    if not _verify_identity(
        payload,
        schema="daecore.rerank-serving-realization.v1",
    ):
        return False
    assert isinstance(payload, dict)
    batch_size = payload.get("batch_size")
    return bool(
        _is_sha256(payload.get("artifact_sha256"))
        and isinstance(batch_size, int)
        and not isinstance(batch_size, bool)
        and batch_size > 0
        and payload.get("execution_mode") in {"in-process", "worker"}
        and isinstance(payload.get("length_sort"), bool)
        and all(
            isinstance(payload.get(name), str) and bool(payload.get(name))
            for name in (
                "onnx_file",
                "precision",
                "required_provider",
                "runtime_requirement",
            )
        )
    )


def _matching_release_receipt(
    receipt: object,
    *,
    ranking_contract_sha256: str,
    serving_realization_sha256: str,
    panel_sha256: str,
    panel: dict[str, object],
) -> bool:
    return bool(
        isinstance(receipt, dict)
        and verify_qualification_receipt(receipt, panel=panel)
        and receipt.get("scope") == "release"
        and receipt.get("qualified") is True
        and receipt.get("ranking_contract_sha256") == ranking_contract_sha256
        and receipt.get("serving_realization_sha256") == serving_realization_sha256
        and receipt.get("panel_sha256") == panel_sha256
    )


def verify_qualification_receipt(
    receipt: dict[str, object],
    *,
    panel: dict[str, object] | None = None,
) -> bool:
    """Verify a receipt against its structure and a frozen panel policy."""

    try:
        frozen_panel = load_golden_panel() if panel is None else panel
        if not verify_golden_panel(frozen_panel):
            return False
        if receipt.get("schema") != "daecore.reranker-qualification-receipt.v1":
            return False
        if receipt.get("scope") not in {"release", "host"}:
            return False
        claimed = receipt.get("receipt_sha256")
        if not _is_sha256(claimed):
            return False
        for name in (
            "ranking_contract_sha256",
            "serving_realization_sha256",
            "panel_sha256",
            "panel_ranking_contract_sha256",
        ):
            if not _is_sha256(receipt.get(name)):
                return False
        if (
            receipt.get("panel_ranking_contract_sha256")
            != receipt.get("ranking_contract_sha256")
        ):
            return False
        if (
            receipt.get("panel_id") != frozen_panel.get("panel_id")
            or receipt.get("panel_sha256") != frozen_panel.get("payload_sha256")
            or receipt.get("panel_ranking_contract_sha256")
            != frozen_panel.get("ranking_contract_sha256")
        ):
            return False
        if not all(
            isinstance(receipt.get(name), dict)
            for name in (
                "ranking_contract",
                "serving_realization",
                "hardware",
                "driver",
                "runtime",
                "conformance",
            )
        ):
            return False
        if not _verify_identity(
            receipt["ranking_contract"],
            schema="daecore.rerank-ranking-contract.v1",
        ) or not _verify_serving_identity(receipt["serving_realization"]):
            return False
        for kind in ("hardware", "driver", "runtime"):
            if not _verify_host_evidence(receipt[kind], kind=kind):
                return False
        if (
            receipt["ranking_contract"].get("sha256")
            != receipt.get("ranking_contract_sha256")
            or receipt["serving_realization"].get("sha256")
            != receipt.get("serving_realization_sha256")
        ):
            return False
        report = receipt["conformance"]
        if (
            report.get("panel_id") != receipt.get("panel_id")
            or report.get("panel_sha256") != receipt.get("panel_sha256")
            or report.get("ranking_contract_sha256")
            != receipt.get("ranking_contract_sha256")
            or report.get("serving_realization_sha256")
            != receipt.get("serving_realization_sha256")
        ):
            return False
        if receipt.get("scope") == "release":
            if report.get("schema") != "daecore.reranker-conformance-report.v1":
                return False
            if report.get("thresholds") != _effective_thresholds(
                frozen_panel,
                str(receipt.get("serving_realization_sha256")),
            ):
                return False
            expected_qualified = _report_qualification_status(
                report,
                scope="release",
            )
        else:
            if report.get("schema") != "daecore.reranker-host-spot-check.v1":
                return False
            if not _is_sha256(receipt.get("release_receipt_sha256")):
                return False
            if report.get("thresholds") != {
                "max_abs_score_error": float(
                    _effective_thresholds(
                        frozen_panel,
                        str(receipt.get("serving_realization_sha256")),
                    )["max_abs_score_error"]
                )
            }:
                return False
            expected_qualified = _report_qualification_status(
                report,
                scope="host",
            )
        if (
            report.get("qualified") is not expected_qualified
            or receipt.get("qualified") is not expected_qualified
        ):
            return False
        material = dict(receipt)
        material.pop("receipt_sha256", None)
        return _canonical_sha256(material) == claimed
    except (RuntimeError, TypeError, ValueError):
        return False


def verify_qualification_chain(
    host_receipt: dict[str, object],
    release_receipt: dict[str, object],
    *,
    panel: dict[str, object] | None = None,
) -> bool:
    """Prove that a qualified host canary descends from a release gate."""

    frozen_panel = load_golden_panel() if panel is None else panel
    if not verify_qualification_receipt(host_receipt, panel=frozen_panel):
        return False
    return bool(
        host_receipt.get("scope") == "host"
        and host_receipt.get("qualified") is True
        and _matching_release_receipt(
            release_receipt,
            ranking_contract_sha256=str(host_receipt.get("ranking_contract_sha256")),
            serving_realization_sha256=str(host_receipt.get("serving_realization_sha256")),
            panel_sha256=str(host_receipt.get("panel_sha256")),
            panel=frozen_panel,
        )
        and host_receipt.get("release_receipt_sha256")
        == release_receipt.get("receipt_sha256")
    )


__all__ = [
    "OnnxRerankerProbe",
    "RerankConformanceProbe",
    "build_host_evidence",
    "build_qualification_receipt",
    "load_golden_panel",
    "run_conformance_gate",
    "run_host_spot_check",
    "verify_golden_panel",
    "verify_qualification_chain",
    "verify_qualification_receipt",
]
