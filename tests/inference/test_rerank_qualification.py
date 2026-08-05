"""Public reranker conformance panel and qualification receipts."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from daecore import storage
from daecore.inference import lora_reranker
from daecore.inference import rerank_qualification as qualification
from daecore.inference.rerank_qualification import (
    OnnxRerankerProbe,
    build_host_evidence,
    build_qualification_receipt,
    load_golden_panel,
    run_conformance_gate,
    run_host_spot_check,
    verify_golden_panel,
    verify_qualification_chain,
    verify_qualification_receipt,
)
from daecore.inference.sequence_budget import rerank_contract_identity


class _ReferenceProbe:
    def __init__(self, panel: dict[str, object]) -> None:
        self.panel = panel
        spec = lora_reranker.RERANK_BUNDLE_SPECS[
            storage.DEFAULT_RERANKER_MODEL
        ]
        self.ranking_contract_sha256 = str(panel["ranking_contract_sha256"])
        self.serving_realization_sha256 = str(spec.serving_identity()["sha256"])

    def encoded_input_sha256(self, query: str, passage: str) -> str:
        for case in self.panel["ranking_cases"]:
            if query == case["query"] and passage in case["passages"]:
                index = case["passages"].index(passage)
                return str(case["encoded_input_sha256s"][index])
        for probe in self.panel["invariance_cases"]:
            if query == probe["query"] and passage == probe["passage"]:
                return str(probe["encoded_input_sha256"])
        raise AssertionError("probe received material outside the frozen panel")
    def score(
        self,
        query: str,
        passages: list[str],
        *,
        pad_to: int | None = None,
    ) -> list[float]:
        for case in self.panel["ranking_cases"]:
            if query == case["query"] and passages == case["passages"]:
                return list(case["reference_scores"])
            if (
                query == case["query"]
                and len(passages) == 1
                and passages[0] in case["passages"]
            ):
                index = case["passages"].index(passages[0])
                return [float(case["reference_scores"][index])]
        for probe in self.panel["invariance_cases"]:
            if query != probe["query"] or passages[0] != probe["passage"]:
                continue
            target = float(probe["reference_score"])
            return [target, *([0.0] * (len(passages) - 1))]
        latency = self.panel["latency_case"]
        if query == latency["query"] and passages == latency["passages"]:
            return [0.0] * len(passages)
        raise AssertionError("probe received material outside the frozen panel")


def _receipt_host_evidence() -> dict[str, dict[str, object]]:
    return {
        "hardware": build_host_evidence(
            "hardware",
            {"accelerator": "fixture-gpu"},
        ),
        "driver": build_host_evidence(
            "driver",
            {"version": "fixture-driver"},
        ),
        "runtime": build_host_evidence(
            "runtime",
            {"onnxruntime": "fixture-runtime"},
        ),
    }


def test_public_panel_is_hash_bound_and_covers_required_shapes() -> None:
    panel = load_golden_panel()
    spec = lora_reranker.RERANK_BUNDLE_SPECS[
        storage.DEFAULT_RERANKER_MODEL
    ]

    assert verify_golden_panel(panel)
    assert panel["ranking_contract_sha256"] == (
        spec.ranking_contract_identity()["sha256"]
    )
    assert {case["shape"] for case in panel["ranking_cases"]} >= {
        "short",
        "median",
        "maximum",
    }
    assert all(
        len(case["encoded_input_sha256s"]) == len(case["passages"])
        for case in panel["ranking_cases"]
    )
    assert len(panel["latency_case"]["passages"]) == 50
    assert len(panel["spot_check_pair_ids"]) == 3
    serving_sha = spec.serving_identity()["sha256"]
    assert panel["serving_threshold_overrides"][serving_sha] == {
        "rerank_at_50_p95_ms_max": 1000.0,
    }


def test_current_cuda_realization_uses_its_stricter_latency_ceiling() -> None:
    panel = load_golden_panel()
    report = run_conformance_gate(
        panel,
        _ReferenceProbe(panel),
        measure_latency=False,
    )

    assert report["thresholds"]["rerank_at_50_p95_ms_max"] == 1000.0

    generic_probe = _ReferenceProbe(panel)
    generic_probe.serving_realization_sha256 = "c" * 64
    generic = run_conformance_gate(panel, generic_probe, measure_latency=False)
    assert generic["thresholds"]["rerank_at_50_p95_ms_max"] == 3000.0


def test_current_cuda_realization_fails_between_one_and_three_seconds(
    monkeypatch,
) -> None:
    panel = load_golden_panel()
    monkeypatch.setattr(qualification, "_p95", lambda _timings: 1500.0)

    report = run_conformance_gate(panel, _ReferenceProbe(panel), measure_latency=True)

    assert report["qualified"] is False
    assert report["failures"] == ["latency"]


def test_public_panel_rejects_a_non_sha_encoded_input_identity() -> None:
    panel = copy.deepcopy(load_golden_panel())
    panel["ranking_cases"][0]["encoded_input_sha256s"][0] = "z" * 64
    material = dict(panel)
    material.pop("payload_sha256")
    panel["payload_sha256"] = qualification._canonical_sha256(material)

    assert verify_golden_panel(panel) is False


def test_panel_input_hashes_match_the_registered_tokenizer() -> None:
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer_path = (
        Path(__file__).resolve().parents[2]
        / "models"
        / "gte-reranker-modernbert"
        / "tokenizer.json"
    )
    if not tokenizer_path.is_file():
        pytest.skip("registered GTE reranker tokenizer is not installed")
    panel = load_golden_panel()
    spec = lora_reranker.RERANK_BUNDLE_SPECS[
        storage.DEFAULT_RERANKER_MODEL
    ]
    reranker = lora_reranker.LoraOnnxReranker.__new__(
        lora_reranker.LoraOnnxReranker
    )
    reranker.tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    reranker.tokenizer.no_padding()
    reranker.tokenizer.no_truncation()
    reranker.sequence_profile = spec.sequence_profile
    reranker.ranking_contract_sha256 = str(
        spec.ranking_contract_identity()["sha256"]
    )
    reranker.serving_realization_sha256 = str(spec.serving_identity()["sha256"])
    probe = OnnxRerankerProbe(reranker)

    assert all(
        probe.encoded_input_sha256(query, passage) == expected
        for query, passage, expected in qualification._encoded_input_cases(panel)
    )


def test_exact_reference_probe_passes_fidelity_without_claiming_latency() -> None:
    panel = load_golden_panel()

    report = run_conformance_gate(
        panel,
        _ReferenceProbe(panel),
        measure_latency=False,
    )

    assert report["conformant"] is True
    assert report["qualified"] is False
    assert report["failures"] == []
    assert report["metrics"]["top1_match_rate"] == 1.0
    assert report["metrics"]["abs_mean_score_error"] == 0.0
    assert report["metrics"]["max_padding_delta"] == 0.0
    assert report["metrics"]["max_batch_neighbor_delta"] == 0.0
    assert report["ranking_contract_sha256"] == panel["ranking_contract_sha256"]


def test_receipt_refuses_a_self_asserted_qualification() -> None:
    panel = load_golden_panel()
    spec = lora_reranker.RERANK_BUNDLE_SPECS[
        storage.DEFAULT_RERANKER_MODEL
    ]
    report = run_conformance_gate(
        panel,
        _ReferenceProbe(panel),
        measure_latency=False,
    )
    report["qualified"] = True

    with pytest.raises(ValueError, match="qualification status"):
        build_qualification_receipt(
            scope="release",
            ranking_contract=spec.ranking_contract_identity(),
            serving_realization=spec.serving_identity(),
            panel=panel,
            report=report,
            **_receipt_host_evidence(),
        )


def test_partial_execution_cannot_publish_full_panel_metrics() -> None:
    panel = load_golden_panel()

    class _PartialProbe(_ReferenceProbe):
        calls = 0

        def score(self, query, passages, *, pad_to=None):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("backend stopped")
            return super().score(query, passages, pad_to=pad_to)

    report = run_conformance_gate(
        panel,
        _PartialProbe(panel),
        measure_latency=False,
    )

    assert report["qualified"] is False
    assert report["execution_complete"] is False
    assert report["completed"]["ranking_cases"] == 1
    assert report["metrics"]["top1_match_rate"] is None
    assert report["metrics"]["max_abs_score_error"] is None
    json.dumps(report, allow_nan=False)


def test_encoded_input_mismatch_fails_before_scores_can_qualify() -> None:
    panel = load_golden_panel()

    class _WrongTokenizerProbe(_ReferenceProbe):
        def encoded_input_sha256(self, query: str, passage: str) -> str:
            return "0" * 64

    report = run_conformance_gate(
        panel,
        _WrongTokenizerProbe(panel),
        measure_latency=False,
    )

    assert report["qualified"] is False
    assert report["execution_complete"] is False
    assert report["completed"]["encoded_inputs"] == 0
    assert "tokenizer-input" in report["failures"]
    assert report["metrics"]["top1_match_rate"] is None


def test_non_finite_unpadded_invariance_score_is_failure_evidence() -> None:
    panel = load_golden_panel()

    class _NonFiniteBaselineProbe(_ReferenceProbe):
        def score(self, query, passages, *, pad_to=None):
            for case in self.panel["invariance_cases"]:
                if (
                    pad_to is None
                    and query == case["query"]
                    and passages == [case["passage"]]
                ):
                    return [float("nan")]
            return super().score(query, passages, pad_to=pad_to)

    report = run_conformance_gate(
        panel,
        _NonFiniteBaselineProbe(panel),
        measure_latency=False,
    )

    assert report["qualified"] is False
    assert report["execution_complete"] is False
    assert report["metrics"]["max_batch_neighbor_delta"] is None
    json.dumps(report, allow_nan=False)


def test_spearman_ties_do_not_depend_on_panel_row_order() -> None:
    first = qualification._spearman(
        [4.0, 2.0, 3.0, 1.0],
        [4.0, 2.5, 2.5, 1.0],
    )
    permuted = qualification._spearman(
        [4.0, 3.0, 2.0, 1.0],
        [4.0, 2.5, 2.5, 1.0],
    )

    assert first == pytest.approx(permuted)
    assert first < 1.0


def test_padding_dependent_scores_fail_the_conformance_gate() -> None:
    panel = load_golden_panel()

    class _PaddingDependentProbe(_ReferenceProbe):
        def score(self, query, passages, *, pad_to=None):
            scores = super().score(query, passages, pad_to=pad_to)
            if pad_to == 1024:
                scores[0] += 0.2
            return scores

    report = run_conformance_gate(
        panel,
        _PaddingDependentProbe(panel),
        measure_latency=False,
    )

    assert report["qualified"] is False
    assert "padding-invariance" in report["failures"]


def test_constant_score_bias_violates_the_identity_transform() -> None:
    panel = load_golden_panel()

    class _BiasedProbe(_ReferenceProbe):
        def score(self, query, passages, *, pad_to=None):
            return [
                score + 0.05
                for score in super().score(query, passages, pad_to=pad_to)
            ]

    report = run_conformance_gate(
        panel,
        _BiasedProbe(panel),
        measure_latency=False,
    )

    assert report["metrics"]["max_abs_score_error"] == pytest.approx(0.05)
    assert report["metrics"]["abs_mean_score_error"] == pytest.approx(0.05)
    assert "score-parity" not in report["failures"]
    assert "score-transform" in report["failures"]


def test_panel_tolerates_one_small_non_top_rank_inversion() -> None:
    panel = load_golden_panel()
    target = panel["ranking_cases"][0]
    reference = [float(value) for value in target["reference_scores"]]
    order = qualification._rank_indices(reference)
    eligible = [
        (abs(reference[left] - reference[right]), left, right)
        for left, right in zip(order[1:-1], order[2:], strict=True)
    ]
    gap, left, right = min(eligible)
    assert gap <= float(panel["thresholds"]["max_abs_score_error"])

    class _OneInversionProbe(_ReferenceProbe):
        def score(self, query, passages, *, pad_to=None):
            scores = super().score(query, passages, pad_to=pad_to)
            if query == target["query"] and passages == target["passages"]:
                scores[left], scores[right] = scores[right], scores[left]
            return scores

    report = run_conformance_gate(
        panel,
        _OneInversionProbe(panel),
        measure_latency=False,
    )

    assert report["conformant"] is True
    assert report["failures"] == []


def test_fidelity_failure_skips_the_expensive_latency_probe() -> None:
    panel = load_golden_panel()

    class _FailingProbe(_ReferenceProbe):
        latency_calls = 0

        def score(self, query, passages, *, pad_to=None):
            latency = self.panel["latency_case"]
            if query == latency["query"] and passages == latency["passages"]:
                self.latency_calls += 1
            scores = super().score(query, passages, pad_to=pad_to)
            if pad_to == 1024:
                scores[0] += 0.2
            return scores

    probe = _FailingProbe(panel)
    report = run_conformance_gate(panel, probe, measure_latency=True)

    assert "padding-invariance" in report["failures"]
    assert probe.latency_calls == 0
    assert report["latency_measured"] is False
    assert report["metrics"]["rerank_at_50_p95_ms"] is None


def test_latency_gate_uses_the_frozen_warmup_and_measurement_counts() -> None:
    panel = load_golden_panel()

    class _CountingProbe(_ReferenceProbe):
        latency_calls = 0

        def score(self, query, passages, *, pad_to=None):
            if (
                query == self.panel["latency_case"]["query"]
                and passages == self.panel["latency_case"]["passages"]
            ):
                self.latency_calls += 1
            return super().score(query, passages, pad_to=pad_to)

    probe = _CountingProbe(panel)
    report = run_conformance_gate(panel, probe, measure_latency=True)

    assert report["qualified"] is True
    assert probe.latency_calls == (
        panel["thresholds"]["latency_warmup_runs"]
        + panel["thresholds"]["latency_measurement_runs"]
    )


def test_host_spot_check_uses_three_frozen_scores() -> None:
    panel = load_golden_panel()

    report = run_host_spot_check(panel, _ReferenceProbe(panel))

    assert report["qualified"] is True
    assert report["pair_count"] == 3
    assert report["max_abs_score_error"] == 0.0


def test_onnx_probe_can_force_an_explicit_padding_shape() -> None:
    class _Encoding:
        def __init__(self, length: int) -> None:
            self.ids = list(range(length))
            self.attention_mask = [1] * length

        def pad(self, length, **kwargs):
            missing = length - len(self.ids)
            self.ids.extend([kwargs["pad_id"]] * missing)
            self.attention_mask.extend([0] * missing)

    class _Reranker:
        sequence_profile = object()
        batch_size = 4
        ranking_contract_sha256 = "a" * 64
        serving_realization_sha256 = "b" * 64
        _pad_id = 0
        _pad_type_id = 0
        _pad_token = "[PAD]"

        def _encode_query(self, query):
            return query

        def _encode_pair(self, query, passage):
            return _Encoding(len(passage))

        def _score_encodings(self, encodings):
            return [float(len(encoding.ids)) for encoding in encodings]

        def rerank(self, query, passages, batch_size=None):
            return iter([1.0] * len(passages))

    probe = OnnxRerankerProbe(_Reranker())

    assert probe.score("query", ["abc", "abcdef"], pad_to=8) == [8.0, 8.0]
    assert probe.score("query", ["abc"]) == [1.0]
    expected_input = {
        "attention_mask": [1, 1, 1],
        "input_ids": [0, 1, 2],
    }
    assert probe.encoded_input_sha256("query", "abc") == (
        qualification._canonical_sha256(expected_input)
    )


def test_qualification_receipt_binds_driver_and_both_profile_ids() -> None:
    panel = load_golden_panel()
    spec = lora_reranker.RERANK_BUNDLE_SPECS[
        storage.DEFAULT_RERANKER_MODEL
    ]
    report = run_conformance_gate(
        panel,
        _ReferenceProbe(panel),
        measure_latency=False,
    )
    receipt = build_qualification_receipt(
        scope="release",
        ranking_contract=spec.ranking_contract_identity(),
        serving_realization=spec.serving_identity(),
        panel=panel,
        report=report,
        **_receipt_host_evidence(),
    )

    assert verify_qualification_receipt(receipt)
    assert receipt["ranking_contract_sha256"] == (
        spec.ranking_contract_identity()["sha256"]
    )
    assert receipt["serving_realization_sha256"] == (
        spec.serving_identity()["sha256"]
    )
    assert receipt["ranking_contract"] == spec.ranking_contract_identity()
    assert receipt["serving_realization"] == spec.serving_identity()

    tampered = copy.deepcopy(receipt)
    tampered["driver"]["facts"]["version"] = "different-driver"
    assert not verify_qualification_receipt(tampered)

    tampered = copy.deepcopy(receipt)
    tampered["driver"]["facts"]["version"] = "different-driver"
    tampered["driver"].pop("sha256")
    tampered["driver"]["sha256"] = qualification._canonical_sha256(
        tampered["driver"]
    )
    material = dict(tampered)
    material.pop("receipt_sha256")
    tampered["receipt_sha256"] = qualification._canonical_sha256(material)
    assert verify_qualification_receipt(tampered)

    tampered = copy.deepcopy(receipt)
    tampered["serving_realization"]["required_provider"] = "DifferentExecutionProvider"
    material = dict(tampered)
    material.pop("receipt_sha256")
    tampered["receipt_sha256"] = qualification._canonical_sha256(material)
    assert not verify_qualification_receipt(tampered)


def test_receipt_refuses_a_contract_other_than_the_panel_contract() -> None:
    panel = load_golden_panel()
    spec = lora_reranker.RERANK_BUNDLE_SPECS[
        storage.DEFAULT_RERANKER_MODEL
    ]
    alternate_contract = rerank_contract_identity(
        profile=spec.sequence_profile,
        reranker_model=spec.hf_repo,
        reranker_revision=spec.revision,
        content_tokenizer_sha256=spec.content_tokenizer_sha256,
        pair_template_sha256=spec.pair_template_sha256,
        query_prefix="different contract",
    )
    report = run_conformance_gate(panel, _ReferenceProbe(panel), measure_latency=False)

    with pytest.raises(ValueError, match="panel ranking contract"):
        build_qualification_receipt(
            scope="release",
            ranking_contract=alternate_contract,
            serving_realization=spec.serving_identity(),
            panel=panel,
            report=report,
            **_receipt_host_evidence(),
        )


def test_receipt_refuses_a_serving_realization_other_than_the_measured_probe() -> None:
    panel = load_golden_panel()
    spec = lora_reranker.RERANK_BUNDLE_SPECS[
        storage.DEFAULT_RERANKER_MODEL
    ]
    report = run_conformance_gate(
        panel,
        _ReferenceProbe(panel),
        measure_latency=False,
    )
    different = copy.deepcopy(spec.serving_identity())
    different.pop("sha256")
    different["required_provider"] = "DifferentExecutionProvider"
    different = lora_reranker._identity_with_sha256(different)

    with pytest.raises(ValueError, match="measured serving realization"):
        build_qualification_receipt(
            scope="release",
            ranking_contract=spec.ranking_contract_identity(),
            serving_realization=different,
            panel=panel,
            report=report,
            **_receipt_host_evidence(),
        )


def test_receipt_refuses_an_incomplete_serving_realization() -> None:
    panel = load_golden_panel()
    spec = lora_reranker.RERANK_BUNDLE_SPECS[
        storage.DEFAULT_RERANKER_MODEL
    ]
    incomplete = copy.deepcopy(spec.serving_identity())
    incomplete.pop("sha256")
    incomplete["artifact_sha256"] = None
    incomplete["sha256"] = lora_reranker._identity_with_sha256(incomplete)["sha256"]
    report = run_conformance_gate(panel, _ReferenceProbe(panel), measure_latency=False)

    with pytest.raises(ValueError, match="valid identity hashes"):
        build_qualification_receipt(
            scope="release",
            ranking_contract=spec.ranking_contract_identity(),
            serving_realization=incomplete,
            panel=panel,
            report=report,
            **_receipt_host_evidence(),
        )


def test_host_receipt_requires_a_matching_qualified_release_receipt() -> None:
    panel = load_golden_panel()
    spec = lora_reranker.RERANK_BUNDLE_SPECS[
        storage.DEFAULT_RERANKER_MODEL
    ]
    contract = spec.ranking_contract_identity()
    realization = spec.serving_identity()
    release_report = run_conformance_gate(
        panel,
        _ReferenceProbe(panel),
        measure_latency=True,
    )
    release_receipt = build_qualification_receipt(
        scope="release",
        ranking_contract=contract,
        serving_realization=realization,
        panel=panel,
        report=release_report,
        **_receipt_host_evidence(),
    )
    host_report = run_host_spot_check(panel, _ReferenceProbe(panel))

    with pytest.raises(ValueError, match="release qualification receipt"):
        build_qualification_receipt(
            scope="host",
            ranking_contract=contract,
            serving_realization=realization,
            panel=panel,
            report=host_report,
            **_receipt_host_evidence(),
        )

    host_receipt = build_qualification_receipt(
        scope="host",
        ranking_contract=contract,
        serving_realization=realization,
        panel=panel,
        report=host_report,
        **_receipt_host_evidence(),
        release_receipt=release_receipt,
    )

    assert release_receipt["qualified"] is True
    assert host_receipt["qualified"] is True
    assert host_receipt["release_receipt_sha256"] == (
        release_receipt["receipt_sha256"]
    )
    assert verify_qualification_receipt(host_receipt)
    assert verify_qualification_chain(host_receipt, release_receipt)


def test_receipt_refuses_empty_host_evidence() -> None:
    panel = load_golden_panel()
    spec = lora_reranker.RERANK_BUNDLE_SPECS[storage.DEFAULT_RERANKER_MODEL]
    report = run_conformance_gate(panel, _ReferenceProbe(panel), measure_latency=False)

    with pytest.raises(ValueError, match="host evidence"):
        build_qualification_receipt(
            scope="release",
            ranking_contract=spec.ranking_contract_identity(),
            serving_realization=spec.serving_identity(),
            panel=panel,
            report=report,
            hardware={},
            driver={},
            runtime={},
        )


def test_receipt_verification_uses_the_packaged_panel_policy() -> None:
    panel = load_golden_panel()
    spec = lora_reranker.RERANK_BUNDLE_SPECS[storage.DEFAULT_RERANKER_MODEL]
    report = run_conformance_gate(panel, _ReferenceProbe(panel), measure_latency=False)
    receipt = build_qualification_receipt(
        scope="release",
        ranking_contract=spec.ranking_contract_identity(),
        serving_realization=spec.serving_identity(),
        panel=panel,
        report=report,
        **_receipt_host_evidence(),
    )

    tampered = copy.deepcopy(receipt)
    tampered["conformance"]["thresholds"]["rerank_at_50_p95_ms_max"] = 3000.0
    material = dict(tampered)
    material.pop("receipt_sha256")
    tampered["receipt_sha256"] = qualification._canonical_sha256(material)

    assert not verify_qualification_receipt(tampered)
