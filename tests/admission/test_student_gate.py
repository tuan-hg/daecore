from __future__ import annotations

import hashlib
import json
import math

import pytest

from daecore.admission import student
from daecore.admission.student import StudentModel

_FEATURES = [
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
]


def _payload(**overrides):
    payload = {
        "schema": "daecore.admission-student.v4",
        "analyzer": {
            "kind": "structural-document-v1",
            "feature_names": _FEATURES,
            "standardize": True,
        },
        "mean": [0.0] * len(_FEATURES),
        "scale": [1.0] * len(_FEATURES),
        "coefficient": [0.0] * len(_FEATURES),
        "intercept": 1.0,
        "thresholds": {"shortcut_logit_min": 0.5},
        "routing": {
            "eligible_stage1_reasons": ["prose, no knowledge-root signal"],
            "ineligible_action": "abstain-to-stage3",
            "machine_structure_vetoes": {
                "multi_assignment_line_fraction_min": 0.2,
                "numeric_table_line_fraction_min": 0.2,
            },
        },
        "semantics": {
            "calibrated_probability": False,
            "negative": "abstain-to-stage3",
            "positive": "admit-and-flag",
            "target": "human-knowledge-versus-machine-output",
        },
        "training_receipt": {
            "train_identity_sha256": "a" * 64,
            "calibration_identity_sha256": "b" * 64,
        },
    }
    payload.update(overrides)
    return payload


def test_student_gate_is_one_sided_and_route_bounded():
    model = StudentModel.from_payload(_payload())

    score = model.score("An operator records the rollback decision.")

    assert score.band == "admit"
    assert score.shortcut_logit == 1.0
    assert score.abstain_reason is None
    assert model.may_shortcut_stage1_reason("prose, no knowledge-root signal")
    assert not model.may_shortcut_stage1_reason("uniformity signal requires review")


def test_student_gate_abstains_below_threshold():
    model = StudentModel.from_payload(_payload(intercept=0.25))

    score = model.score("An otherwise ordinary note.")

    assert score.band == "abstain"
    assert score.shortcut_logit == 0.25
    assert score.abstain_reason == "below-shortcut-threshold"


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("epoch=1 step=2 loss=3\nepoch=2 step=3 loss=4", "multi-assignment-lines"),
        ("| run | 12 | 34 | 56 |\n| run | 78 | 90 | 12 |", "numeric-table-lines"),
    ],
)
def test_student_gate_vetoes_machine_shaped_rows(text, reason):
    model = StudentModel.from_payload(_payload())

    score = model.score(text)

    assert score.band == "abstain"
    assert score.shortcut_logit is None
    assert score.abstain_reason == reason


def test_structural_student_is_case_invariant():
    coefficients = [0.0] * len(_FEATURES)
    coefficients[_FEATURES.index("alphabetic_fraction")] = 3.0
    model = StudentModel.from_payload(_payload(coefficient=coefficients))

    first = model.score("RUNBOOK DECISION")
    second = model.score("runbook decision")

    assert first == second


@pytest.mark.parametrize(
    "payload",
    [
        _payload(mean=[0.0]),
        _payload(scale=[1.0] * (len(_FEATURES) - 1) + [0.0]),
        _payload(coefficient=[math.inf] * len(_FEATURES)),
        _payload(routing={}),
        _payload(routing={
            "eligible_stage1_reasons": ["prose, no knowledge-root signal"],
            "experimental_reason_prefix": "structured",
            "ineligible_action": "abstain-to-stage3",
            "machine_structure_vetoes": {
                "multi_assignment_line_fraction_min": 0.2,
                "numeric_table_line_fraction_min": 0.2,
            },
        }),
        _payload(semantics={}),
    ],
)
def test_student_gate_rejects_malformed_artifacts(payload):
    with pytest.raises(ValueError):
        StudentModel.from_payload(payload)


def _provenance(artifact_bytes: bytes, model: StudentModel):
    material = {
        "schema": "daecore.admission-student-provenance.v4",
        "artifact": {
            "payload_sha256": model.fingerprint,
            "packaged_bytes_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
            "train_identity_sha256": "a" * 64,
            "calibration_identity_sha256": "b" * 64,
        },
        "qualification": {
            "qualified": True,
            "reports": {
                "stage2_qualification": "c" * 64,
                "stage2_runtime_correction": "d" * 64,
                "stage3_support_qualification": "e" * 64,
            },
            "stage2": {
                "qualified": True,
                "gates": {
                    name: True for name in student._REQUIRED_STAGE2_GATES
                },
                "metrics": {
                    "shortcut_coverage": 0.80,
                    "files_per_second": 2_000.0,
                    "file_latency_p95_ms": 1.0,
                    "runtime_decision_parity": 1.0,
                    "runtime_max_abs_logit_error": 0.0,
                    "runtime_veto_parity": 1.0,
                    "holdout_rows": 1,
                    "bypassed_stage3_exclusions": 0,
                    "false_public_exclusions": 0,
                },
            },
            "stage3_support_guard": {
                "adopted": True,
                "junk_support_min": 0.70,
                "knowledge_rows": 1,
                "false_knowledge_exclusions": 0,
                "junk_rows": 1,
                "junk_exclusions": 1,
            },
        },
    }
    return {**material, "payload_sha256": student._canonical_sha256(material)}


def test_student_provenance_binds_artifact_and_stage_specific_ruling():
    payload = _payload()
    model = StudentModel.from_payload(payload)
    artifact_bytes = (
        json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode()
    provenance = _provenance(artifact_bytes, model)

    assert student._verify_student_provenance(artifact_bytes, model, provenance)
    assert not student._verify_student_provenance(
        artifact_bytes + b" ", model, provenance
    )
    provenance["qualification"]["stage2"]["qualified"] = False
    material = dict(provenance)
    material.pop("payload_sha256")
    provenance["payload_sha256"] = student._canonical_sha256(material)
    assert not student._verify_student_provenance(artifact_bytes, model, provenance)


def test_student_provenance_binds_the_live_stage3_support_rule():
    payload = _payload()
    model = StudentModel.from_payload(payload)
    artifact_bytes = (
        json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode()
    provenance = _provenance(artifact_bytes, model)
    provenance["qualification"]["stage3_support_guard"]["junk_support_min"] = 0.69
    material = dict(provenance)
    material.pop("payload_sha256")
    provenance["payload_sha256"] = student._canonical_sha256(material)

    assert not student._verify_student_provenance(artifact_bytes, model, provenance)


def test_packaged_student_loads_with_verified_provenance():
    model = student.load_student_model()

    assert model.fingerprint == (
        "3f2020b0827db503c4eecb8a628519826cdc0b5168fd6c8570be0edcb0d48fc0"
    )
    assert len(model.feature_names) == 24
