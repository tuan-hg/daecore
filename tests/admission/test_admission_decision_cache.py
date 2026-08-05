from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import daecore.admission.cascade as cascade
from daecore.admission.decision_cache import (
    AdmissionCachedDecision,
    AdmissionDecisionCache,
    admission_policy_fingerprint,
)
from daecore.admission.prototypes import ProtoScore
from daecore.auto_init.walker import Candidate


def test_decision_cache_requires_exact_content_and_policy_identity(tmp_path):
    cache = AdmissionDecisionCache(tmp_path / "decisions.sqlite3")
    decision = AdmissionCachedDecision(
        verdict="admit",
        stage="stage3",
        reason="prototype margin 0.42",
        confidence=0.42,
        flagged=False,
    )
    policy_a = "1" * 64
    policy_b = "2" * 64
    cache.store("a" * 64, policy_a, decision)

    assert cache.lookup("a" * 64, policy_a) == decision
    assert cache.lookup("b" * 64, policy_a) is None
    assert cache.lookup("a" * 64, policy_b) is None


def test_decision_cache_rejects_tampered_payload(tmp_path):
    path = tmp_path / "decisions.sqlite3"
    cache = AdmissionDecisionCache(path)
    cache.store(
        "a" * 64,
        "1" * 64,
        AdmissionCachedDecision("reject", "stage3", "junk", -0.4, False),
    )
    with cache._connect() as conn:
        row = conn.execute(
            "SELECT cache_key, payload_json FROM decisions_v2"
        ).fetchone()
        payload = json.loads(row["payload_json"])
        payload["verdict"] = "admit"
        conn.execute(
            "UPDATE decisions_v2 SET payload_json = ? WHERE cache_key = ?",
            (json.dumps(payload), row["cache_key"]),
        )

    assert cache.lookup("a" * 64, "1" * 64) is None


def test_decision_cache_rejects_success_shaped_type_coercion(tmp_path):
    path = tmp_path / "decisions.sqlite3"
    cache = AdmissionDecisionCache(path)
    cache.store(
        "a" * 64,
        "1" * 64,
        AdmissionCachedDecision("admit", "stage2", "student", 0.99, False),
    )
    with cache._connect() as conn:
        row = conn.execute("SELECT cache_key, payload_json FROM decisions_v2").fetchone()
        payload = json.loads(row["payload_json"])
        payload["confidence"] = True
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        conn.execute(
            "UPDATE decisions_v2 SET payload_json = ?, payload_sha256 = ? "
            "WHERE cache_key = ?",
            (encoded, hashlib.sha256(encoded.encode()).hexdigest(), row["cache_key"]),
        )

    assert cache.lookup("a" * 64, "1" * 64) is None


def test_decision_cache_batches_reads_and_writes(tmp_path):
    cache = AdmissionDecisionCache(tmp_path / "decisions.sqlite3")
    policy = "1" * 64
    admit = AdmissionCachedDecision("admit", "stage2", "student", 0.9, False)
    reject = AdmissionCachedDecision("reject", "stage3", "teacher", -0.4, True)

    assert cache.store_many(
        (("a" * 64, policy, admit), ("b" * 64, policy, reject))
    ) == 2
    assert cache.lookup_many(("a" * 64, "b" * 64, "c" * 64), policy) == {
        "a" * 64: admit,
        "b" * 64: reject,
    }


def test_policy_identity_binds_sample_geometry_and_stage3_decision_rule():
    common = {
        "student_fingerprint": "a" * 64,
        "prototype_fingerprint": "prototype",
        "embedder_fingerprint": "embedder",
        "sample_geometry": "geometry-v1",
        "stage3_scoring_mode": "nearest",
        "admit_hi": 0.0,
        "excl_lo": -0.12,
    }
    baseline = admission_policy_fingerprint(**common)

    assert admission_policy_fingerprint(
        **(common | {"sample_geometry": "geometry-v2"})
    ) != baseline
    assert admission_policy_fingerprint(
        **(common | {"excl_lo": -0.10})
    ) != baseline


def test_decision_input_identity_binds_exact_sample_not_only_source_bytes(tmp_path):
    common = {
        "path": tmp_path / "record",
        "size_bytes": 10,
        "snapshot_sha256": "a" * 64,
    }
    raw = Candidate(
        rel_path="record.txt",
        snapshot_admission_sample='{"message":"runbook"}',
        **common,
    )
    flattened = Candidate(
        rel_path="record.jsonl",
        snapshot_admission_sample="message: runbook",
        **common,
    )

    assert cascade._decision_input_sha256(raw) != cascade._decision_input_sha256(
        flattened
    )


def test_cascade_reuses_exact_semantic_decision_and_cold_bypasses_it(
    tmp_path, monkeypatch,
):
    document = tmp_path / "outside.md"
    document.write_text(
        "Operational note\n\nThe release decision is reviewed before rollout.\n",
        encoding="utf-8",
    )
    calls = {"scores": 0}

    class Student:
        fingerprint = "student-test"

        def score(self, _text):
            return SimpleNamespace(
                band="abstain",
                knowledge_probability=0.5,
                known_feature_fraction=0.5,
            )

    class Scorer:
        def __init__(self, *args, **kwargs):
            pass

        def score_batch(self, texts):
            calls["scores"] += 1
            return [ProtoScore(0.8, 0.1, 0.7, "admit") for _ in texts]

    monkeypatch.setattr(cascade, "ProtoScorer", Scorer)
    cache = AdmissionDecisionCache(tmp_path / "decisions.sqlite3")
    arguments = {
        "student_model": Student(),
        "embed_fn": lambda texts: [[1.0, 0.0] for _ in texts],
        "embedder_fingerprint": "embedder-test",
        "decision_cache": cache,
    }

    first = cascade.classify_workspace(tmp_path, **arguments)
    second = cascade.classify_workspace(tmp_path, **arguments)
    cold = cascade.classify_workspace(
        tmp_path,
        **arguments,
        reuse_decisions=False,
    )

    assert first.admitted[0].stage == "stage3"
    assert second.admitted == first.admitted
    assert second.rejected == first.rejected
    assert second.unsure == first.unsure
    assert cold.admitted[0].stage == "stage3"
    assert calls["scores"] == 2
