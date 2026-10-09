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


def _seal(material: dict) -> str:
    """The canonical-JSON digest a sealed record carries, computed independently."""
    encoded = json.dumps(
        material, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load(tmp_path, monkeypatch, artifact_bytes: bytes, provenance: dict) -> StudentModel:
    """Load a student through the public cached loader from a temporary package copy."""
    package = student.resources.files("daecore")
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    (data / "admission_prototypes.jsonl").write_bytes(
        package.joinpath("data/admission_prototypes.jsonl").read_bytes(),
    )
    (data / "admission_student.json").write_bytes(artifact_bytes)
    (data / "admission_student.provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    real_files = student.resources.files
    monkeypatch.setattr(
        student.resources, "files", lambda name: tmp_path if name == "daecore" else real_files(name),
    )
    student.load_student_model.cache_clear()
    try:
        return student.load_student_model()
    finally:
        student.load_student_model.cache_clear()


def _provenance(artifact_bytes: bytes, model: StudentModel):
    from importlib import resources

    from daecore.admission.prototypes import RELEASE_BANDS
    from daecore.model_ids import EMBEDDER_MODEL_ID

    material = {
        "schema": "daecore.admission-student-provenance.v5",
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
                "stage2_runtime_qualification": "d" * 64,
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
                    "checking_rows": 1,
                    "semantic_call_increase_fraction": 0.02,
                    "new_useful_losses": 0,
                    "lost_noise_exclusions": 0,
                    "new_noise_shortcuts": 0,
                    "additional_noise_exclusions": 1,
                    "bypassed_stage3_exclusions": 0,
                    "false_public_exclusions": 0,
                },
            },
            "stage3_support_guard": {
                "adopted": True,
                "model_id": EMBEDDER_MODEL_ID,
                "prototype_sha256": hashlib.sha256(resources.files("daecore").joinpath(
                    "data/admission_prototypes.jsonl").read_bytes()).hexdigest(),
                "junk_support_min": RELEASE_BANDS.junk_support_min,
                "admit_hi": RELEASE_BANDS.admit_hi,
                "excl_lo": RELEASE_BANDS.excl_lo,
                "knowledge_rows": 1,
                "false_knowledge_exclusions": 0,
                "junk_rows": 1,
                "junk_exclusions": 1,
            },
        },
    }
    return {**material, "payload_sha256": _seal(material)}


def test_student_provenance_binds_artifact_and_stage_specific_ruling(tmp_path, monkeypatch):
    payload = _payload()
    model = StudentModel.from_payload(payload)
    artifact_bytes = (
        json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode()
    provenance = _provenance(artifact_bytes, model)

    assert _load(tmp_path, monkeypatch, artifact_bytes, provenance).fingerprint == model.fingerprint
    with pytest.raises(ValueError, match="qualification provenance"):
        _load(tmp_path, monkeypatch, artifact_bytes + b" ", provenance)
    provenance["qualification"]["stage2"]["qualified"] = False
    material = dict(provenance)
    material.pop("payload_sha256")
    provenance["payload_sha256"] = _seal(material)
    with pytest.raises(ValueError, match="qualification provenance"):
        _load(tmp_path, monkeypatch, artifact_bytes, provenance)


@pytest.mark.parametrize(("field", "value"), [
    ("junk_support_min", 0.70),
    ("admit_hi", 0.0),
    ("excl_lo", -0.1),
    ("model_id", "different-model"),
    ("prototype_sha256", "f" * 64),
])
def test_student_provenance_binds_the_live_teacher(field, value, tmp_path, monkeypatch):
    payload = _payload()
    model = StudentModel.from_payload(payload)
    artifact_bytes = (
        json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode()
    provenance = _provenance(artifact_bytes, model)
    provenance["qualification"]["stage3_support_guard"][field] = value
    material = dict(provenance)
    material.pop("payload_sha256")
    provenance["payload_sha256"] = _seal(material)

    with pytest.raises(ValueError, match="qualification provenance"):
        _load(tmp_path, monkeypatch, artifact_bytes, provenance)


@pytest.mark.parametrize(("field", "value"), [
    ("semantic_call_increase_fraction", 0.02001),
    ("semantic_call_increase_fraction", "NaN"),
    ("new_useful_losses", 1),
    ("new_useful_losses", 0.5),
    ("new_useful_losses", False),
    ("lost_noise_exclusions", 1),
    ("new_noise_shortcuts", 1),
    ("additional_noise_exclusions", 0),
    ("checking_rows", 0),
])
def test_student_provenance_enforces_paired_quality_and_cost(field, value, tmp_path, monkeypatch):
    payload = _payload()
    model = StudentModel.from_payload(payload)
    artifact_bytes = json.dumps(payload).encode()
    provenance = _provenance(artifact_bytes, model)
    provenance["qualification"]["stage2"]["metrics"][field] = value
    material = dict(provenance)
    material.pop("payload_sha256")
    provenance["payload_sha256"] = _seal(material)
    with pytest.raises(ValueError, match="qualification provenance"):
        _load(tmp_path, monkeypatch, artifact_bytes, provenance)


def test_packaged_student_loads_with_verified_provenance():
    model = student.load_student_model()

    assert model.fingerprint == (
        "bfef44f7cca2090cfc12f3b96e0c3aca2a159e323e4129723adbd8b309339040"
    )
    assert len(model.feature_names) == 24
