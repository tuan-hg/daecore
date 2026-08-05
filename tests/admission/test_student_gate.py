from __future__ import annotations

import hashlib
import json
import math

import pytest

from daecore.admission import student
from daecore.admission.student import StudentModel


def _payload(**overrides):
    payload = {
        "schema": "daecore.admission-student.v1",
        "analyzer": {
            "kind": "word-ngram",
            "lowercase": True,
            "ngram_range": [1, 2],
            "binary_term_frequency": True,
            "l2_normalize": True,
        },
        "features": ["decision", "runbook", "trace", "stack trace"],
        "idf": [1.0, 1.0, 1.0, 1.0],
        "coefficient": [3.0, 3.0, -3.0, -3.0],
        "intercept": 0.0,
        "thresholds": {
            "reject_probability_max": 0.05,
            "admit_probability_min": 0.95,
            "known_feature_fraction_min": 0.25,
        },
        "training_receipt": {"id": "unit-test"},
    }
    payload.update(overrides)
    return payload


def test_student_gate_emits_admit_reject_and_abstain():
    model = StudentModel.from_payload(_payload())

    knowledge = model.score("Decision runbook")
    junk = model.score("Stack trace")
    unknown = model.score("unseen vocabulary only")

    assert knowledge.band == "admit"
    assert knowledge.knowledge_probability >= 0.95
    assert junk.band == "reject"
    assert junk.knowledge_probability <= 0.05
    assert unknown.band == "abstain"
    assert unknown.known_feature_fraction == 0.0


def test_student_gate_is_invariant_to_case_order_and_repetition():
    model = StudentModel.from_payload(_payload())

    first = model.score("RUNBOOK decision decision")
    second = model.score("decision runbook")

    assert first.band == second.band
    assert first.knowledge_probability == second.knowledge_probability


def test_one_sided_student_abstains_instead_of_rejecting():
    payload = _payload()
    payload["thresholds"]["reject_probability_max"] = None
    model = StudentModel.from_payload(payload)

    score = model.score("Stack trace")

    assert score.knowledge_probability <= 0.05
    assert score.band == "abstain"


def test_shipping_analyzer_matches_sklearn_lowercase_for_unicode():
    model = StudentModel.from_payload(_payload(
        features=["ßß"],
        idf=[1.0],
        coefficient=[10.0],
        thresholds={
            "reject_probability_max": None,
            "admit_probability_min": 0.95,
            "known_feature_fraction_min": 1.0,
        },
    ))

    score = model.score("ẞẞ")

    assert score.known_feature_fraction == 1.0
    assert score.band == "admit"


@pytest.mark.parametrize(
    "payload",
    [
        _payload(features=["duplicate", "duplicate"]),
        _payload(idf=[1.0]),
        _payload(coefficient=[math.inf] * 4),
        _payload(
            thresholds={
                "reject_probability_max": 0.7,
                "admit_probability_min": 0.6,
                "known_feature_fraction_min": 0.25,
            }
        ),
    ],
)
def test_student_gate_rejects_malformed_artifacts(payload):
    with pytest.raises(ValueError):
        StudentModel.from_payload(payload)


def test_student_provenance_binds_artifact_bytes_and_packet_identity():
    payload = _payload()
    payload["training_receipt"] = {"packet_sha256": "a" * 64}
    model = StudentModel.from_payload(payload)
    artifact_bytes = (
        json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode()
    material = {
        "schema": "daecore.admission-student-provenance.v1",
        "artifact": {
            "payload_sha256": model.fingerprint,
            "packaged_bytes_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
            "packet_sha256": "a" * 64,
        },
        "qualification": {
            "report_sha256": "b" * 64,
            "scores_sha256": "c" * 64,
            "holdout_role": "holdout",
            "holdout": {"rows": 8},
            "thresholds": {"minimum": 1.0},
            "gates": {"safe": True},
            "passed": True,
        },
    }
    provenance = {
        **material,
        "payload_sha256": student._canonical_sha256(material),
    }

    assert student._verify_student_provenance(
        artifact_bytes,
        model,
        provenance,
    )
    assert not student._verify_student_provenance(
        artifact_bytes + b" ",
        model,
        provenance,
    )
