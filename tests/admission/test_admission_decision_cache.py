from __future__ import annotations

import hashlib
import json

import daecore.admission.cascade as cascade
from daecore.admission import snapshot
from daecore.admission.cache import (
    AdmissionCachedDecision,
    AdmissionDecisionCache,
    admission_policy_fingerprint,
    admission_route_fingerprint,
)
from daecore.admission.prototypes import RELEASE_BANDS, ProtoScore
from daecore.admission.report import FileVerdict
from daecore.admission.student import STAGE2_ELIGIBLE_PROSE_REASON, StudentScore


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
        "junk_support_min": 0.70,
    }
    baseline = admission_policy_fingerprint(**common)

    assert admission_policy_fingerprint(
        **(common | {"sample_geometry": "geometry-v2"})
    ) != baseline
    assert admission_policy_fingerprint(
        **(common | {"excl_lo": -0.10})
    ) != baseline
    assert admission_policy_fingerprint(
        **(common | {"junk_support_min": 0.71})
    ) != baseline


def test_routed_policy_identity_binds_the_stage1_decision_context():
    policy = "a" * 64

    assert admission_route_fingerprint(
        policy,
        STAGE2_ELIGIBLE_PROSE_REASON,
    ) != admission_route_fingerprint(
        policy,
        "structured JSONL requires semantic review",
    )


def test_decision_cache_recomputes_for_changed_samples_of_identical_bytes(tmp_path, monkeypatch):
    from tests.admission._support import _AbstainingStudent

    path = tmp_path / 'record.md'
    path.write_text('An operator records the reason for each decision.\n' * 200, encoding='utf-8')
    source_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    samples = []

    class Scorer:
        def __init__(self, *_a, **_kw):
            pass

        def score_batch(self, texts):
            samples.extend(texts)
            return [ProtoScore(0.8, 0.1, 0.7, 'admit') for _ in texts]

    monkeypatch.setattr(cascade, 'ProtoScorer', Scorer)
    monkeypatch.setattr(cascade, 'stage1_classify', lambda candidate, _rules:
                        FileVerdict(candidate.rel_path, 'unsure', 'stage1', STAGE2_ELIGIBLE_PROSE_REASON))
    arguments = dict(student_model=_AbstainingStudent(), embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
                     embedder_fingerprint='test', decision_cache=AdmissionDecisionCache(tmp_path / 'cache.sqlite3'),
                     bands=RELEASE_BANDS)
    first = cascade.classify_workspace(tmp_path, **arguments)
    assert cascade.classify_workspace(tmp_path, **arguments).admitted == first.admitted
    assert len(samples) == 1
    # Hold source bytes and every policy field fixed while changing the exact
    # gate input. Source hashing alone must not replay the previous verdict.
    with monkeypatch.context() as patch:
        patch.setattr(snapshot, 'ADMISSION_SAMPLE_MAX_CHARS', 1024)
        changed = cascade.classify_workspace(tmp_path, **arguments)
        assert cascade.classify_workspace(tmp_path, **arguments).admitted == changed.admitted
    assert len(samples) == 2 and samples[0] != samples[1]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == source_digest
    assert first.discovery_inventory.candidates[0].sha256 == changed.discovery_inventory.candidates[0].sha256
    assert cascade.classify_workspace(tmp_path, **arguments).admitted == first.admitted
    assert len(samples) == 2, 'the original sample still reuses its own cached verdict'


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
        shortcut_logit_min = 0.5

        @staticmethod
        def may_shortcut_stage1_reason(_reason):
            return True

        def score(self, _text):
            return StudentScore(0.0, "abstain", "test-abstention")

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

    first = cascade.classify_workspace(tmp_path, **arguments, bands=RELEASE_BANDS)
    second = cascade.classify_workspace(tmp_path, **arguments, bands=RELEASE_BANDS)
    cold = cascade.classify_workspace(
        tmp_path,
        **arguments,
        reuse_decisions=False, bands=RELEASE_BANDS,
    )

    assert first.admitted[0].stage == "stage3"
    assert second.admitted == first.admitted
    assert second.rejected == first.rejected
    assert second.unsure == first.unsure
    assert cold.admitted[0].stage == "stage3"
    assert calls["scores"] == 2


def test_cascade_does_not_reuse_a_shortcut_across_stage1_routes(
    tmp_path,
    monkeypatch,
):
    document = tmp_path / "outside.md"
    document.write_text(
        "Operational note\n\nThe release decision is reviewed before rollout.\n",
        encoding="utf-8",
    )
    route = {"reason": STAGE2_ELIGIBLE_PROSE_REASON}
    calls = {"scores": 0}

    def classify(candidate, _ignore_rules):
        return FileVerdict(
            candidate.rel_path,
            "unsure",
            "stage1",
            route["reason"],
        )

    class Student:
        fingerprint = "student-test"
        shortcut_logit_min = 0.5

        @staticmethod
        def may_shortcut_stage1_reason(reason):
            return reason == STAGE2_ELIGIBLE_PROSE_REASON

        @staticmethod
        def score(_text):
            return StudentScore(1.0, "admit")

    class Scorer:
        def __init__(self, *args, **kwargs):
            pass

        @staticmethod
        def score_batch(texts):
            calls["scores"] += 1
            return [ProtoScore(0.8, 0.1, 0.7, "admit") for _ in texts]

    monkeypatch.setattr(cascade, "stage1_classify", classify)
    monkeypatch.setattr(cascade, "ProtoScorer", Scorer)
    cache = AdmissionDecisionCache(tmp_path / "decisions.sqlite3")
    arguments = {
        "student_model": Student(),
        "embed_fn": lambda texts: [[1.0, 0.0] for _ in texts],
        "embedder_fingerprint": "embedder-test",
        "decision_cache": cache,
    }

    first = cascade.classify_workspace(tmp_path, **arguments, bands=RELEASE_BANDS)
    route["reason"] = "structured JSONL requires semantic review"
    second = cascade.classify_workspace(tmp_path, **arguments, bands=RELEASE_BANDS)

    assert first.admitted[0].stage == "stage2"
    assert second.admitted[0].stage == "stage3"
    assert calls["scores"] == 1


def test_cascade_scores_identical_cold_files_once_and_fans_out_the_decision(
    tmp_path,
    monkeypatch,
):
    text = (
        "Operational decision\n\n"
        "The operator reviews the queue before approving a release.\n"
        "A rollback is required when the verification signal differs.\n"
        "Record the reason in the handover note for the next shift.\n"
    )
    (tmp_path / "outside-a.md").write_text(text, encoding="utf-8")
    (tmp_path / "outside-b.md").write_text(text, encoding="utf-8")
    calls = {"student_rows": 0, "stage3_rows": 0}

    class Student:
        fingerprint = "student-test"
        shortcut_logit_min = 0.5

        @staticmethod
        def may_shortcut_stage1_reason(_reason):
            return True

        @staticmethod
        def score(_text):
            calls["student_rows"] += 1
            return StudentScore(0.0, "abstain", "test-abstention")

    class Scorer:
        def __init__(self, *args, **kwargs):
            pass

        @staticmethod
        def score_batch(texts):
            calls["stage3_rows"] += len(texts)
            return [ProtoScore(0.5, 0.4, 0.1, "uncertain") for _ in texts]

    monkeypatch.setattr(cascade, "ProtoScorer", Scorer)

    report = cascade.classify_workspace(
        tmp_path,
        student_model=Student(),
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        embedder_fingerprint="embedder-test",
        decision_cache=AdmissionDecisionCache(tmp_path / "decisions.sqlite3"), bands=RELEASE_BANDS,
    )

    assert calls == {"student_rows": 1, "stage3_rows": 1}
    assert [verdict.rel_path for verdict in report.admitted] == [
        "outside-a.md",
        "outside-b.md",
    ]
    assert {verdict.stage for verdict in report.admitted} == {"stage3"}
    assert {verdict.reason for verdict in report.admitted} == {
        "uncertain: prototype margin 0.100; junk similarity 0.400; "
        "reject requires margin <= -0.20 and junk support >= 0.56 -> "
        "fail-open admit+flag"
    }
    assert report.unsure == report.admitted


def test_cold_deduplication_never_crosses_stage1_routes(tmp_path, monkeypatch):
    text = (
        "Operational decision\n\n"
        "The operator reviews the queue before approving a release.\n"
        "A rollback is required when the verification signal differs.\n"
    )
    (tmp_path / "outside-a.md").write_text(text, encoding="utf-8")
    (tmp_path / "outside-b.md").write_text(text, encoding="utf-8")

    def classify(candidate, _ignore_rules):
        reason = (
            STAGE2_ELIGIBLE_PROSE_REASON
            if candidate.rel_path == "outside-a.md"
            else "structured JSONL requires semantic review"
        )
        return FileVerdict(
            candidate.rel_path,
            "unsure",
            "stage1",
            reason,
        )

    class Student:
        fingerprint = "student-test"
        shortcut_logit_min = 0.5

        @staticmethod
        def may_shortcut_stage1_reason(reason):
            return reason == STAGE2_ELIGIBLE_PROSE_REASON

        @staticmethod
        def score(_text):
            return StudentScore(1.0, "admit")

    class Scorer:
        def __init__(self, *args, **kwargs):
            pass

        @staticmethod
        def score_batch(texts):
            return [ProtoScore(0.1, 0.8, -0.7, "exclude") for _ in texts]

    monkeypatch.setattr(cascade, "stage1_classify", classify)
    monkeypatch.setattr(cascade, "ProtoScorer", Scorer)

    report = cascade.classify_workspace(
        tmp_path,
        student_model=Student(),
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        embedder_fingerprint="embedder-test",
        reuse_decisions=False, bands=RELEASE_BANDS,
    )

    assert [(verdict.rel_path, verdict.stage) for verdict in report.admitted] == [
        ("outside-a.md", "stage2"),
    ]
    assert [(verdict.rel_path, verdict.stage) for verdict in report.rejected] == [
        ("outside-b.md", "stage3"),
    ]
